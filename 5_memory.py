from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage, AIMessage

from dotenv import load_dotenv
load_dotenv()

# 1. Memory setup
memory = MemorySaver()

# 2. Define the shared state structure
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 3. Define the tool
@tool
def get_stock_price(symbol: str) -> float:
    """Return the current price of a stock given its symbol."""
    prices = {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6
    }
    price = prices.get(symbol.upper(), 0.0)
    print(f"Tool Called: {symbol.upper()} → ₹{price}")
    return price

# 4. List of tools
tools = [get_stock_price]

# 5. LLM setup with tools
llm = ChatGroq(model="llama3-8b-8192", temperature=0.0)
llm_with_tools = llm.bind_tools(tools)

# 6. Chatbot node (limits history to avoid exceeding token limit)
def chatbot(state: State) -> State:
    MAX_HISTORY = 3
    trimmed = state["messages"][-MAX_HISTORY:]
    response = llm_with_tools.invoke(trimmed)
    return {"messages": state["messages"] + [response]}

# 7. Build LangGraph
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))

builder.set_entry_point("chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.set_finish_point("chatbot")

graph = builder.compile(checkpointer=memory)

# 8. Invoke graph with user message
msg = "I want to buy 20 AMZN stocks using current price. Then 15 MSFT. What will the total cost?"
config = {"configurable": {"thread_id": "1"}}
state = graph.invoke({"messages": [HumanMessage(content=msg)]}, config=config)

# 9. Print final response
print("\n Final AI Response:")
print(state["messages"][-1].content)
