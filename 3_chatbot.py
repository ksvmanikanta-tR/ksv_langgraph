from typing import Annotated
from dotenv import load_dotenv
load_dotenv()

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

# Initialize LLM (Groq LLaMA 3)
llm = ChatGroq(model="llama3-8b-8192", temperature=0.0, max_retries=2)

# Define the state with memory annotation
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# Chatbot function that appends LLM response to messages
def chatbot(state: ChatState) -> ChatState:
    response = llm.invoke(state["messages"])
    state["messages"].append(response)
    return state

# Build the graph
builder = StateGraph(ChatState)
builder.add_node("chatbot_node", chatbot)
builder.add_edge(START, "chatbot_node")
builder.add_edge("chatbot_node", END)

graph = builder.compile()

# Initial state and REPL loop
state = None

while True:
    in_message = input("You: ")
    if in_message.lower() in {"quit", "exit"}:
        break
    if state is None:
        state = {
            "messages": [HumanMessage(content=in_message)]
        }
    else:
        state["messages"].append(HumanMessage(content=in_message))

    state = graph.invoke(state)
    last_msg = state["messages"][-1]
    print("Bot:", last_msg.content if isinstance(last_msg, AIMessage) else last_msg)
