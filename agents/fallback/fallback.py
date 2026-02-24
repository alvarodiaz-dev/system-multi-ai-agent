from langchain.messages import AIMessage

def fallback_node(state):
    if state.get("fallback_attempted"):
        return{
            "messages": state["messages"] + 
            [AIMessage(content = "No fue posible obtener información confiable")]
        }
    return{
        "route": "general",
        "fallback_attempted": True
    }