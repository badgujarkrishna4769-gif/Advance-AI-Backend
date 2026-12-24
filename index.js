import express  from "express";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai"; 
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { ChatGroq } from "@langchain/groq"
import { Annotation, MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
dotenv.config();

const port = process.env.PORT
const app = express();
app.use(express.json());


const tool = new TavilySearch({
    maxResults: 5,
    topic: "general"
});

const tools = [tool];
const toolNode = new ToolNode(tools);

const checkPointer = new MemorySaver();

const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,
    maxTokens: 500,
    maxRetries: 2
}).bindTools(tools)


const callLLM = async(state)=> {
    // console.log("state: ", state);

    const response = await llm.invoke([
        {
            role: "system",
            content: "You are Jarvis AI assistant Use conversation memory first. Only use tools when the answer requires external real-time information like: weather, news, web search, stock prices etc. imple conversation, memory-based questions, greetings, or personal context"
        },
        ...state.messages 
    ])

    return {messages: [response]}
}

const shouldContinue = async(state)=> {
    const lastMessage = state.messages[state.messages.length - 1];
    if(lastMessage.tool_calls.length > 0) {
        return "tools"
    }

    return "__end__";

}

const graph = new StateGraph(MessagesAnnotation) 
.addNode("agent", callLLM)
.addNode("tools", toolNode)
.addEdge("__start__", "agent")
.addEdge("tools", "agent")
.addConditionalEdges("agent", shouldContinue)
.addEdge("agent", "__end__")
.compile({ checkpointer: checkPointer})


app.post("/ai", async(req, res)=> {
    const {prompt} = req.body;

    const response = await graph.invoke({messages: [ {role: "user", content: prompt} ]}, { configurable: { thread_id: "rohit123"}})

    return res.status(201).json({
        message: "Output generated",
        output: response.messages[response.messages.length - 1].content
    })
})

app.listen(port, (req, res)=> {
    console.log("server is running on PORT: ", port)
})