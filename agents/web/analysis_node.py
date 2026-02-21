from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import Any
import os

ANALYSIS_BASE = """
Eres un analista. Objetivo:
- Responder con precisión usando SOLO la información proporcionada por el scraper.
- Estructura con títulos y viñetas si ayuda.
- Devuelve solo la respuesta factual al usuario, SIN inventar datos.
- Incluye sección **Fuentes** si hay URLs disponibles.
"""

REFINE_INSTR = """
Has recibido comentarios del crítico. Mejora tu respuesta en base a este feedback (no lo incluyas literalmente):
{feedback}

Requisitos:
- Corrige deficiencias detectadas.
- Mantén precisión y claridad.
- Añade **Fuentes** si corresponde.
- Devuelve SOLO la respuesta final al usuario.
"""

analysis_llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

async def analysis_node(state: Any):
    messages = [SystemMessage(content=ANALYSIS_BASE)]

    feedback = state.get("critic_feedback")
    if feedback:
        messages.append(SystemMessage(content=REFINE_INSTR.format(feedback=feedback)))

    original_question: HumanMessage = state["messages"][0]
    web_response: AIMessage = state["messages"][-1]

    messages.append(original_question)
    messages.append(web_response)

    response: AIMessage = await analysis_llm.ainvoke(messages)

    iters = state.get("analysis_iters", 0) + 1

    return {
        "messages": [response],
        "analysis_iters": iters
    }