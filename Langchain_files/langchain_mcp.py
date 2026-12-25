# =============================================================================
# LangChain + MCP: how MCPAdapter turns MCP server tools into LangChain tools
# =============================================================================
# The problem:
#   An MCP server (here: Tavily) has tools, but a LangChain agent only
#   understands LangChain tools. MCPAdapter is the translator between them.
#
# PART A - build the tools (steps 1-3, happens ONCE)
#   1. adapter.list_tools() asks the MCP server for its tools (tools/list).
#      The server returns a list; each tool has:
#        - name         e.g. "tavily_search"
#        - description  what the tool does
#        - inputSchema  the arguments it takes (JSON Schema)
#   2. as_langchain_tool(tool, client) runs once per MCP tool and turns it
#      into a LangChain StructuredTool (list_tools() calls it for you).
#   3. The tools are passed to create_agent(model, tools) -> the agent sees
#      them like normal LangChain tools.
#
# What is as_langchain_tool?
#   The converter: 1 MCP tool in -> 1 LangChain StructuredTool out.
#   (like a plug adapter: same device, new plug)
#       MCP tool         ->  LangChain StructuredTool
#       name             ->  name
#       description      ->  description
#       inputSchema      ->  args_schema
#       (nothing)        ->  coroutine = call_tool  (a new async function)
#   KEY POINT: it does NOT call the server while converting. It only creates
#   call_tool, which calls the server LATER, each time the agent uses the tool.
#   The real function stays on the MCP server; the LangChain tool is just a
#   remote control for it.
#
# PART B - use a tool (steps 4-9, happens on EVERY tool call)
#   4. The LLM decides to use a tool -> emits tool_call {name, args}.
#   5. LangChain runs that tool's call_tool(**args).
#   6. call_tool sends client.call_tool(name, args) to the MCP server.
#   7. The server runs the real function and returns a CallToolResult.
#   8. The adapter converts the result to LangChain format
#      (text / image / file blocks; structuredContent -> artifact).
#   9. It goes back to the LLM as a ToolMessage -> the LLM answers
#      (or calls another tool).
#
# Remember:
#   - These tools are ASYNC ONLY -> use `await agent.ainvoke(...)`.
#     The sync .invoke() raises NotImplementedError.
#   - The tools keep working after the `async with` block ends,
#     because each tool holds its own client.
# =============================================================================

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()


async def main():
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    # A str target must be an http(s) URL -> connects over Streamable HTTP.
    # (A plain file path string like "server.py" raises ValueError;
    #  for a local server use Path("server.py") -> stdio.)
    async with MCPAdapter(f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}") as adapter:
        model = init_chat_model(
            model_provider="groq",
            model="openai/gpt-oss-120b"
        )
        # Steps 1-2: discover the MCP tools and convert each one with
        # as_langchain_tool -> list of LangChain StructuredTools.
        tools = await adapter.list_tools()
        print(tools)
        # Step 3: give the converted tools to the agent.
        agent = create_agent(model, tools,system_prompt="answer the user question precise and concisely use tavily mcp tool to get the answer answer directly")
        # Steps 4-9 happen inside ainvoke, every time the LLM calls a tool.
        # Must be ainvoke (async) because MCP tools are async only.
        return await agent.ainvoke(
            {"messages": [{"role": "user", "content": "hi there"}]}
        )


result = asyncio.run(main())
# The last message is the LLM's final answer (after any ToolMessages).
print(result["messages"][-1].content)
