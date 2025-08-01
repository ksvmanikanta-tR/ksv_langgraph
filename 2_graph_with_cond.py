from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

# Define the shared state
class portStates(TypedDict):
    amount_used: float
    total_used: float
    target_currency: Literal["INR", "EUR"]
    total: float

# Function: Add 8% tax
def cal_total(state: portStates) -> portStates:
    state['total_used'] = state['amount_used'] * 1.08
    return state

# Function: Convert to INR
def convert_to_inr(state: portStates) -> portStates:
    state['total'] = state['total_used'] * 85
    return state

# Function: Convert to EUR
def convert_to_eur(state: portStates) -> portStates:
    state['total'] = state['total_used'] * 0.9
    return state

# Function: Decide which conversion to use
def choose_conversion(state: portStates) -> str:
    return state["target_currency"]

# Build the graph
builder = StateGraph(portStates)
builder.add_node("calc_total_node", cal_total)
builder.add_node("convert_to_inr_node", convert_to_inr)
builder.add_node("convert_to_eur_node", convert_to_eur)

# Add flow logic
builder.add_edge(START, "calc_total_node")
builder.add_conditional_edges(
    "calc_total_node",
    choose_conversion,
    {
        "INR": "convert_to_inr_node",
        "EUR": "convert_to_eur_node",
    }
)
builder.add_edge("convert_to_inr_node", END)
builder.add_edge("convert_to_eur_node", END)

# Compile the graph
graph = builder.compile()

# Invoke with a valid state
output = graph.invoke({
    "amount_used": 1000,
    "target_currency": "EUR",  # or "EUR"
    "total_used": 0,
    "total": 0
})

print(output)
