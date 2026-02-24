from langgraph.graph import StateGraph, END, START, MessagesState
from agents.web.nodes import web_node
from agents.web.analysis_node import analysis_node
from agents.router.router import GlobalState

def build_web_graph():
    graph = StateGraph(GlobalState)

    graph.add_node("web_agent", web_node, is_async=True)
    graph.add_node("analysis_node", analysis_node, is_async=True)

    graph.add_edge(START, "web_agent")
    graph.add_conditional_edges(
        "web_agent",
        lambda state: "analysis_node" if not state.get("error") else END,
        {
            "analysis_node": "analysis_node",
            END: END
        }
    )

    return graph.compile()