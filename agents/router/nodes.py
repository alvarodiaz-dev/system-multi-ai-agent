from agents.router.router import GlobalState
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
import os

def router_node(state):
    llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )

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