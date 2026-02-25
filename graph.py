from langgraph.graph import StateGraph, START, END
from agents.router.nodes import router_node
from agents.rag.graph import build_rag_graph
from agents.general.graph import build_general_graph
from agents.web.graph import build_web_graph
from agents.pdf_generator_agent.graph import build_pdf_graph
from agents.router.router import GlobalState
from agents.fallback.fallback import fallback_node
from agents.pdf_generator_agent.nodes import preview_node, email_node, approval_router

def human_input_node(state):
    print("--- ⏳ ESPERANDO INPUT DEL HUMANO ---")
    return {} 

def build_router_graph(memory):
    rag_graph = build_rag_graph()
    general_graph = build_general_graph()
    web_graph = build_web_graph()
    pdf_graph = build_pdf_graph() 

    builder = StateGraph(GlobalState)

    builder.add_node("router", router_node)
    builder.add_node("internal_docs", rag_graph)
    builder.add_node("general", general_graph)
    builder.add_node("web", web_graph)
    builder.add_node("pdf_generator", pdf_graph)
    builder.add_node("fallback", fallback_node)

    builder.add_node("preview_node", preview_node)
    builder.add_node("email_node", email_node)
    
    builder.add_node("human_input_node", human_input_node)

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
        {"web":"web", END: END}
    )
    
    builder.add_conditional_edges(
        "web",
        lambda state: "fallback" if state.get("error") else END,
        {"fallback":"fallback", END: END}
    )

    builder.add_conditional_edges(
        "fallback",
        lambda state:state["route"],
        {"general":"general"}
    )

    builder.add_edge("pdf_generator", "preview_node")
    
    builder.add_edge("preview_node", "human_input_node")
    
    builder.add_conditional_edges(
        "human_input_node",
        approval_router,
        {
            "send_email": "email_node",
            END: END
        }
    )
    
    builder.add_edge("email_node", END)

    return builder.compile(
        checkpointer=memory, 
        interrupt_before=["human_input_node"]
    )