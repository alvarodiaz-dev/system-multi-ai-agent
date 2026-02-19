from langgraph.graph import StateGraph, END, START, MessagesState
from langgraph.prebuilt import tools_condition
from agents.web.nodes import web_agent, tool_node

def build_web_graph():

    graph = StateGraph(MessagesState)

    graph.add_node("web_agent", web_agent)
    graph.add_node("tool_node", tool_node)

    graph.add_edge(START, "web_agent")
    graph.add_conditional_edges(
        "web_agent",
        tools_condition,
        {
            "tools": "tool_node",
            END: END
        }
    )

    graph.add_edge("tool_node", "web_agent")

    return graph.compile()
