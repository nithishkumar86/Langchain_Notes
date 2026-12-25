from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()  # loads GROQ_API_KEY and the LangSmith settings


def model_provider():
    return init_chat_model(model_provider="groq", model="openai/gpt-oss-120b")


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def agent_creation():
    return create_agent(
        model=model_provider(),
        tools=[add],
        system_prompt="Answer the user question precisely and concisely.",
    )


if __name__ == "__main__":
    agent = agent_creation()
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What is 48123 + 9377?"}]}
    )
    print(response["messages"][-1].content)
