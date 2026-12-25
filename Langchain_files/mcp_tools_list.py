from langchain.mcp import MCPAdapter
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()


async def main():
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    async with MCPAdapter(f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}") as adapter:
        tools = await adapter.list_tools()
        print(tools)
        for i, tool in enumerate(tools, 1):
            print(f"{i}. {tool.name}")


asyncio.run(main())