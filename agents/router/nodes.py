from agents.router.router import GlobalState
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

def router_node(state):
    llm = init_chat_model(model="gpt-5-nano", temperature=0)

    question = state["messages"][-1].content

    prompt = f"""
        Clasifica la pregunta en alguna de estas categorias:
        -internal_docs
        -web
        -general

        pregunta: {question}
    """

    response = llm.invoke(prompt)

    route = response.content.strip().lower()

    if "internal_docs" in route:
        route = "internal_docs"
    elif "web" in route:
        route = "web"
    else:
        route = "general"

    return {
        "route": route                               
    }