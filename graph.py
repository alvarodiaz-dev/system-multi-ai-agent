from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from agents.router.nodes import router_node
from agents.rag.graph import build_rag_graph
from agents.general.graph import build_general_graph
from agents.web.graph import build_web_graph
from langgraph.checkpoint.memory import InMemorySaver

def build_router_graph():

    rag_graph = build_rag_graph()
    general_graph = build_general_graph()
    web_graph = build_web_graph()

    builder = StateGraph(MessagesState)

    builder.add_node("router", router_node)
    builder.add_node("internal_docs", rag_graph)
    builder.add_node("general", general_graph)
    builder.add_node("web", web_graph)

    builder.add_edge(START, "router")

    builder.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "internal_docs": "internal_docs",
            "general": "general",
            "web": "web",
        },
    )

    builder.add_edge("internal_docs", END)
    builder.add_edge("general", END)
    builder.add_edge("web", END)

    memory = InMemorySaver()

    return builder.compile(checkpointer=memory)
