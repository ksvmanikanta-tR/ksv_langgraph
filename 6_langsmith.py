import os
import sqlite3
from dotenv import load_dotenv
from typing import TypedDict, List

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langsmith.run_helpers import traceable

load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Please set GROQ_API_KEY in your .env file")

@tool
def calculate_total_cost(stock_prices: dict, quantity: dict) -> float:
    """Calculate total cost based on stock prices and quantities."""
    total = 0.0
    for ticker, qty in quantity.items():
        total += stock_prices.get(ticker, 0.0) * qty
    return total

#llm_with_tools = ChatGroq(model="mixtral-8x7b-32768", temperature=0)


llm_with_tools = ChatGroq(model="mixtral-8x7b-32768", temperature=0)\
    .bind_tools([calculate_total_cost])

class GraphState(TypedDict):
    messages: List[dict]

def chatbot(state: GraphState) -> GraphState:
    print("Invoking chatbot with state:", state)
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(GraphState)
builder.add_node("chatbot", chatbot)
builder.set_entry_point("chatbot")
builder.set_finish_point("chatbot")

conn = sqlite3.connect(":memory:", check_same_thread=False)
memory = SqliteSaver(conn)

graph = builder.compile(checkpointer=memory)

@traceable(name="CallLangGraph")
def call_graph(query: str):
    config = {"configurable": {"thread_id": "thread-1"}}
    state = graph.invoke({"messages": [{"role": "user", "content": query}]}, config)
    print("Response:\n", state["messages"][0].content)

if __name__ == "__main__":
    call_graph("I want to buy 20 AMZN stocks using current price. Then 15 MSFT. What will be the total cost?")
