from typing import Annotated
from dotenv import load_dotenv
load_dotenv()

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition

# Define the graph state type
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Tool 1: Get stock price
@tool
def get_stock_price(symbol: str) -> float:
    """Return the current price of a stock given its symbol."""
    prices = {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6
    }
    return prices.get(symbol, 0.0)

# Tool 2: Get the inventor of a theory
@tool
def get_inventor(name: str) -> str:
    """Returns the person who invented or proposed the given theory."""
    inventors = {
        "theory of relativity": "Albert Einstein",
        "gravity": "Isaac Newton",
        "evolution": "Charles Darwin"
    }
    return inventors.get(name.lower(), "Unknown")

# Register tools
tools = [get_stock_price, get_inventor]

# Initialize LLM with tool support
llm = ChatGroq(model="llama3-8b-8192", temperature=0.0)
llm_with_tools = llm.bind_tools(tools)

# Define chatbot node
def chatbot(state: State) -> State:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# Build the graph
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))

builder.set_entry_point("chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.set_finish_point("chatbot")

# Compile graph
graph = builder.compile()

# Run example queries
queries = [
    "What is the stock price of AAPL right now?",
    "Who invented theory of relativity? Print person name only.",
    """I want to buy 20 AMZN stocks using current price. Then 15 MSFT. What will the total cost?"""
]

for q in queries:
    print(f"\n User: {q}")
    state = graph.invoke({"messages": [{"role": "user", "content": q}]})
    print(" Assistant:", state["messages"][-1].content)
