from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class portState(TypedDict):
    amount_used: float
    total_used: float
    total_inr: float

def cal_total(state: portState) -> portState:
    state['total_used'] = state['amount_used'] * 1.08
    return state

def convert_to_inr(state: portState) -> portState:
    state['total_inr'] = state['total_used'] * 85
    return state

builder = StateGraph(portState)
builder.add_node("cal_total", cal_total)
builder.add_node("convert_to_inr", convert_to_inr)
builder.add_edge(START, "cal_total")
builder.add_edge("cal_total", "convert_to_inr")
builder.add_edge("convert_to_inr", END)

graph = builder.compile()
 
output = graph.invoke({"amount_used": 100000})
print(output)
