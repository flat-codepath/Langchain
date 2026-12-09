
import asyncio
import os
import sys
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Please set your GOOGLE_API_KEY first.")
        return

    # Find weather_server.py in the same folder
    server_file = Path(__file__).resolve().parent / "weather_server.py"

    # Connect to the MCP code using stdio
    client = MultiServerMCPClient(
        {
            "weather": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(server_file)],
            }
        }
    )

    # Discover MCP tools and convert them into LangChain tools
    tools = await client.get_tools()

    print("Available tools:", [tool.name for tool in tools])

    # Create the LLM and agent
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
    )

    # Ask a question
    question = input("\nYou: ")

    result = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        }
    )

    print("\nAI:", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
