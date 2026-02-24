from langgraph.graph import StateGraph, START, END, MessagesState
from agents.router.nodes import router_node
from agents.rag.graph import build_rag_graph
from agents.general.graph import build_general_graph
from agents.web.graph import build_web_graph
from agents.pdf_generator_agent.graph import _build_pdf_graph
from agents.router.router import GlobalState
from agents.fallback.fallback import fallback_node


def build_router_graph(memory):
    rag_graph = build_rag_graph()
    general_graph = build_general_graph()
    web_graph = build_web_graph()
    pdf_graph = _build_pdf_graph()

    builder = StateGraph(GlobalState)

    builder.add_node("router", router_node)
    builder.add_node("internal_docs", rag_graph)
    builder.add_node("general", general_graph)
    builder.add_node("web", web_graph)
    builder.add_node("pdf_generator", pdf_graph)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "router")

    builder.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "internal_docs": "internal_docs",
            "general": "general",
            "web": "web",
            "pdf_generator": "pdf_generator"
        },
    )

    builder.add_edge("general", END)
    builder.add_conditional_edges(
        "internal_docs",
        lambda state: "web" if state.get("error") == "docs_not_found" else END,
        {
            "web":"web",
            END: END
        }
    )
    builder.add_conditional_edges(
        "web",
        lambda state: "fallback" if state.get("error") else END,
        {
            "fallback":"fallback",
            END: END
        }
    )

    builder.add_conditional_edges(
        "fallback",
        lambda state:state["route"],
        {
            "general":"general"
        }
    )
    builder.add_edge("pdf_generator", END)

    return builder.compile(checkpointer=memory)