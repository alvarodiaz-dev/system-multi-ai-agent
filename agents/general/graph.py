from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from agents.general.nodes import general_agent
from langgraph.graph import MessagesState

def build_general_graph():
    graph = StateGraph(MessagesState)

    graph.add_node("general_agent", general_agent)

    graph.add_edge(START, "general_agent")
    graph.add_edge("general_agent", END)

    return graph.compile()