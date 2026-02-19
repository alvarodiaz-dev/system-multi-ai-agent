from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition
from langgraph.graph import MessagesState

from agents.rag.nodes import rag_agent, tool_node

def build_rag_graph():

    builder = StateGraph(MessagesState)

    builder.add_node("agent", rag_agent)
    builder.add_node("tools", tool_node)

    builder.set_entry_point("agent")

    # Si el modelo quiere usar tool → ir a tools
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    # Después de ejecutar tool → volver al agente
    builder.add_edge("tools", "agent")

    return builder.compile()
