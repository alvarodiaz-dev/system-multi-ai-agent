from langgraph.graph import StateGraph, END, START, MessagesState
from agents.web.nodes import web_node
from agents.web.analysis_node import analysis_node

def build_web_graph():
    graph = StateGraph(MessagesState)

    graph.add_node("web_agent", web_node, is_async=True)
    graph.add_node("analysis_node", analysis_node, is_async=True)

    graph.add_edge(START, "web_agent")
    graph.add_edge("web_agent", "analysis_node")
    graph.add_edge("analysis_node", END)

    return graph.compile()