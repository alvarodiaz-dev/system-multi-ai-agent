from langgraph.graph import StateGraph, START, END
from agents.router.router import GlobalState
from agents.pdf_generator_agent.nodes import preview_node, approval_router, email_node, pdf_node,report_node,search_node
from agents.pdf_generator_agent.tools.tools import send_email

def build_pdf_graph():

    graph = StateGraph(GlobalState)

    graph.add_node("search_node", search_node)
    graph.add_node("report_node", report_node)
    graph.add_node("pdf_node", pdf_node)
    graph.add_node("preview_node", preview_node)
    graph.add_node("email_node", email_node)

    graph.add_edge(START, "search_node")
    graph.add_edge("search_node", "report_node")
    graph.add_edge("report_node", "pdf_node")
    graph.add_edge("pdf_node", "preview_node")
    graph.add_conditional_edges(
        "preview_node",
        approval_router,
        {
            "send_email": "email_node",
            END: END
        }
    )

    graph.add_edge("email_node", END)

    return graph.compile(interrupt_before=["approval_router"])