
import { tool } from "@langchain/core/tools";
import { ToolMessage } from "@langchain/core/messages";
import { z } from "zod";
import { ChatGroq } from "@langchain/groq";
import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import "dotenv/config";

// ==========================================
// 1. Initialize LLM
// ==========================================

const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
});

// ==========================================
// 2. Create Tools
// ==========================================

// Addition
const add = tool(
    async ({ a, b }) => String(a + b),
    {
        name: "add",
        description: "Add two numbers",
        schema: z.object({
            a: z.number(),
            b: z.number(),
        }),
    }
);

// Multiplication
const multiply = tool(
    async ({ a, b }) => String(a * b),
    {
        name: "multiply",
        description: "Multiply two numbers",
        schema: z.object({
            a: z.number(),
            b: z.number(),
        }),
    }
);

// Division
const divide = tool(
    async ({ a, b }) => {
        if (b === 0) {
            return "Error: Cannot divide by zero";
        }
        return String(a / b);
    },
    {
        name: "divide",
        description: "Divide first number by second number",
        schema: z.object({
            a: z.number(),
            b: z.number(),
        }),
    }
);

// ==========================================
// 3. Collect Tools
// ==========================================

const tools = [add, multiply, divide];

const toolsByName = Object.fromEntries(
    tools.map((t) => [t.name, t])
);

// Bind tools to LLM
const llmWithTools = llm.bindTools(tools);

// ==========================================
// 4. LLM Node
// ==========================================

async function llmCall(state) {

    const result = await llmWithTools.invoke([
        {
            role: "system",
            content:
                "You are a helpful assistant. Use the available arithmetic tools whenever calculations are required. Explain the result clearly.",
        },
        ...state.messages,
    ]);

    return {
        messages: [result],
    };
}

// ==========================================
// 5. Tool Node
// ==========================================

async function toolNode(state) {

    const results = [];

    const lastMessage = state.messages.at(-1);

    if (lastMessage?.tool_calls?.length) {

        for (const toolCall of lastMessage.tool_calls) {

            const selectedTool = toolsByName[toolCall.name];

            if (!selectedTool) {
                throw new Error(`Unknown tool: ${toolCall.name}`);
            }

            // Execute selected tool
            const observation = await selectedTool.invoke(
                toolCall.args
            );

            console.log("Tool:", toolCall.name);
            console.log("Result:", observation);

            // Send tool result back to LLM
            results.push(
                new ToolMessage({
                    content: String(observation),
                    tool_call_id: toolCall.id,
                })
            );
        }
    }

    return {
        messages: results,
    };
}

// ==========================================
// 6. Conditional Edge
// ==========================================

function shouldContinue(state) {

    const lastMessage = state.messages.at(-1);

    if (lastMessage?.tool_calls?.length) {
        return "Action";
    }

    return "__end__";
}

// ==========================================
// 7. Build LangGraph Workflow
// ==========================================

const agentBuilder = new StateGraph(MessagesAnnotation)

    .addNode("llmCall", llmCall)

    .addNode("tools", toolNode)

    .addEdge("__start__", "llmCall")

    .addConditionalEdges(
        "llmCall",
        shouldContinue,
        {
            Action: "tools",
            __end__: "__end__",
        }
    )

    .addEdge("tools", "llmCall")

    .compile();

// ==========================================
// 8. Invoke Agent
// ==========================================

const messages = [
    {
        role: "user",
        content: "Add 3 and 4.",
    },
    {
        role: "user",
        content: "multiply 3 and 4.",
    },
    {
        role: "user",
        content: "divide 4 and 4.",
    },
];

const result = await agentBuilder.invoke({
    messages,
});

// ==========================================
// 9. Print Final Answer
// ==========================================

console.log("\n========== FINAL RESPONSE ==========\n");

console.log(
    result.messages.at(-1).content
);
