from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain.agents import create_agent 
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from tavily import TavilyClient



load_dotenv()
tavily=TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over thre internet 
    Args:
        query: The query is search for
    Returns:
        The search result 

    """
    print(f"Searching for {query}")
    return tavily.search(query=query)

llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
tools = [search]
agent = create_agent(model=llm,tools = tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="search for 3 jobs postings for AI Engineer using langchain in Sydney on LinkedIn and post their details")})
    print(result)


if __name__ == "__main__":
    main()
