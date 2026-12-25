import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langsmith import traceable
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


model = init_chat_model(
    model_provider = "groq",
    model="openai/gpt-oss-120b"
)

@traceable(name="validate")
def validate(a: int, b: int) -> None:
    if a < 0 or b < 0:
        raise ValueError("Only positive numbers allowed")

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    validate(a, b)
    return a + b


agent = create_agent(
model=model,
tools = [add],
system_prompt = "Answer the user qestion when there mathetical operations are needed use the tools to answer the user question. If the user question is not related to mathetical operations answer the user question directly."
)


response = agent.invoke({"messages":[{"role":"user","content":"what is addition of 22 and 33?"}]})


print(response)