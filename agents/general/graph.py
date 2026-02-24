from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from agents.general.nodes import general_agent, general_serper_search
from agents.router.router import GlobalState
from langgraph.prebuilt import ToolNode, tools_condition

def build_general_graph():
    graph = StateGraph(GlobalState)

    graph.add_node("general_agent", general_agent)
    graph.add_node("tools", ToolNode([general_serper_search]))

    graph.add_edge(START, "general_agent")

    graph.add_conditional_edges(
        "general_agent",
        tools_condition,
        {
            "tools":"tools",
            END: END
        }
    )

    graph.add_edge("tools", "general_agent")

    return graph.compile()