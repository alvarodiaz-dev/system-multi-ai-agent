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

    if state.get("pdf_path") and not state.get("approved"):
        return {"route": "pdf_generator"}

    question = state["messages"][-1].content

    prompt = prompt = f"""
    Eres un sistema de clasificación para un sistema multi-agente.

    Debes clasificar la pregunta en EXACTAMENTE una de estas categorías:

    - internal_docs
    - web
    - general

    REGLAS DE CLASIFICACIÓN:

    1) internal_docs:
    Usar cuando la pregunta trate sobre:
    - NTT DATA
    - Normas internas
    - Procedimientos internos
    - Plataformas internas
    - Documentación corporativa
    - Procesos internos
    - Información privada de la empresa
    - Políticas internas
    - Recursos internos
    - Manuales internos

    2) web:
    Usar cuando la pregunta requiera:
    - Información actual o reciente
    - Noticias
    - Datos en tiempo real
    - Búsqueda en internet
    - Información pública externa
    - Precios actuales
    - Información específica sobre empresas externas
    - Eventos recientes

    3) general:
    Usar cuando la pregunta sea:
    - Conocimiento general
    - Definiciones
    - Conceptos teóricos
    - Explicaciones generales
    - No requiera datos actuales
    - No esté relacionada con NTT DATA
    - charla común

    4) pdf_generator:
    Usar cuando la pregunta o indicación sea:
    -crear pdf
    -realizar reporte detallado

    IMPORTANTE:
    - Devuelve SOLO una palabra exacta.
    - No expliques.
    - No agregues texto adicional.
    - Responde únicamente con: internal_docs, web o general.

    Pregunta:
    {question}
    """

    response = llm.invoke(prompt)

    route = response.content.strip().lower()

    if "internal_docs" in route:
        route = "internal_docs"
    elif "web" in route:
        route = "web"
    elif "pdf_generator" in route:
        route = "pdf_generator"
    else:
        route = "general"

    return {
        "route": route                               
    }