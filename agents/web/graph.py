from langgraph.graph import StateGraph, END, START, MessagesState
from agents.web.nodes import web_node
from agents.web.analysis_node import analysis_node
from agents.web.critic_node import critic_node

THRESHOLD = 80
MAX_ITERS = 3

def build_web_graph():
    graph = StateGraph(MessagesState)

    graph.add_node("web_agent", web_node, is_async=True)
    graph.add_node("analysis_node", analysis_node, is_async=True)
    graph.add_node("critic_node", critic_node, is_async=True)

    graph.add_edge(START, "web_agent")
    graph.add_edge("web_agent", "analysis_node")
    graph.add_edge("analysis_node", "critic_node")

    def should_critic_again(state):
        score = state.get("critic_score", 100)
        iters = state.get("analysis_iters", 0)
        if score < THRESHOLD and iters < MAX_ITERS:
            return "analysis_node"
        return END

    graph.add_conditional_edges(
        "critic_node",
        should_critic_again,
        {"analysis_node": "analysis_node", END: END}
    )

    return graph.compile()