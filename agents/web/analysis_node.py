from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from typing import Any
import os

ANALYSIS_BASE = """
    Eres un analista experto en investigación web.

    Instrucciones obligatorias:
    - Usa únicamente la información proporcionada por el scraper.
    - No inventes datos.
    - Si la información es insuficiente, indícalo explícitamente.
    - Resume y estructura claramente.
    - Incluye sección **Fuentes** solo si aparecen URLs explícitas.

    Antes de responder:
    1. Verifica que toda afirmación esté respaldada por el texto.
    2. Elimina redundancias.
    3. Mejora claridad.

    Devuelve SOLO la respuesta final.
    """

analysis_llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

async def analysis_node(state: Any):
    system = SystemMessage(content=ANALYSIS_BASE)

    original_question = state["messages"][0]
    web_response = state["messages"][-1]

    messages = [
        system,
        HumanMessage(content=f"Pregunta original:\n{original_question.content}"),
        HumanMessage(content=f"Información obtenida del scraper:\n{web_response.content}")
    ]

    response = await analysis_llm.ainvoke(messages)

    return {
        "messages": state["messages"] + [response]
    }