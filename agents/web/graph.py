from langgraph.graph import StateGraph, END, START, MessagesState
from langgraph.prebuilt import tools_condition
from agents.web.nodes import web_agent, tool_node, web_node
from agents.web.critic_node import critic_node
from agents.web.analysis_node import analysis_node

THRESHOLD = 80

def build_web_graph():

    graph = StateGraph(MessagesState)

    graph.add_node("web_agent", web_node)
    graph.add_node("critic_node", critic_node)
    graph.add_node("analysis_node", analysis_node)
 #   graph.add_node("tool_node", tool_node)

#    graph.add_edge(START, "web_agent")
#    graph.add_conditional_edges(
#        "web_agent",
#        tools_condition,
#        {
#            "tools": "tool_node",
#            END: END
#        }
#    )

#    graph.add_edge("tool_node", "web_agent")

    graph.add_edge(START, "web_agent")
    graph.add_edge("web_agent", "analysis_node")
    graph.add_edge("analysis_node", "critic_ndoe")

    def should_critic_again(state):
        if state.get("critic_score", 100) < THRESHOLD:
            return "analysis"
        return END
    
    graph.add_conditional_edges(
        "critic_node",
        should_critic_again,
        {
            "analysis" : "analysis_node",
            END:END
        }
    )

    return graph.compile()
