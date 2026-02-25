from langgraph.graph import StateGraph, START, END
from agents.router.router import GlobalState
from agents.pdf_generator_agent.nodes import (
    extraction_node, 
    search_node, 
    report_node, 
    pdf_node
)

def build_pdf_graph():
    graph = StateGraph(GlobalState)

    graph.add_node("extraction_node", extraction_node)
    graph.add_node("search_node", search_node)
    graph.add_node("report_node", report_node)
    graph.add_node("pdf_node", pdf_node)
    
    graph.add_edge(START, "extraction_node")
    graph.add_edge("extraction_node", "search_node")
    graph.add_edge("search_node", "report_node")
    graph.add_edge("report_node", "pdf_node")
    graph.add_edge("pdf_node", END)

    return graph.compile()