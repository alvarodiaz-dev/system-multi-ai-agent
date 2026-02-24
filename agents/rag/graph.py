from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition
from langgraph.graph import MessagesState
from agents.router.router import GlobalState

from agents.rag.nodes import rag_agent, tool_node

def build_rag_graph():

    builder = StateGraph(GlobalState)

    builder.add_node("agent", rag_agent)
    builder.add_node("tools", tool_node)

    builder.set_entry_point("agent")

    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    builder.add_edge("tools", "agent")

    return builder.compile()
