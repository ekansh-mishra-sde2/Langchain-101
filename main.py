from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq



@tool
def search(query: str)->str:
    """
        Tool that searches over internet
        Args:
            query: The query to search for
        Returns:
            The search result
    """
    print(f"Searching fpr {query}")
    return "Tokyo weather is sunny"



llm = ChatGroq(model="openai/gpt-oss-120b")
tools=[search]

agent = create_agent(
    model=llm,
    tools=tools,
    # Soft limit: tell the model to search once and answer from what it gets.
    system_prompt=(
        "Use the search tool at most once per question. "
        "Answer using only what the search returns; do not add details it did not give."
    ),
    # Hard limit: block any search calls beyond 2 in a single run.
    middleware=[ToolCallLimitMiddleware(tool_name="search", run_limit=2)],
)

def main():
    print("Hello from langchain-course")
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in Tokyo?")})
    print(result)


if __name__ =="__main__":
    main()