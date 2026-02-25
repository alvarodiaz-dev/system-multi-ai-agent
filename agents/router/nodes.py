from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal
import os
from dotenv import load_dotenv

load_dotenv()

class RouteDecision(BaseModel):
    destination: Literal["internal_docs", "web", "general", "pdf_generator"] = Field(
        description="El agente al que se debe enviar la consulta."
    )

def router_node(state):
    print("--- ROUTER ANALIZANDO ---")
    
    question = state["messages"][-1].content

    llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )

    system_prompt = """Eres el clasificador de intenciones de NTT DATA.
    
    Analiza la pregunta y clasifícala siguiendo este ORDEN DE PRIORIDAD estricto:

    1: 'pdf_generator'
    - SOLO y exclusivamente si el usuario pide explícitamente en el mensaje ACTUAL: "crear reporte", "generar pdf", "hacer informe".

    2: 'internal_docs' (CRÍTICO)
    - SI LA PREGUNTA MENCIONA: "NTT DATA", "la empresa", "nosotros", "normas", "reglas", "seguridad", "infracciones", "sanciones", "código", "política".
    - Cualquier duda sobre cómo funciona la empresa o sus reglas internas VA AQUÍ.

    3: 'web'
    - Solo para información EXTERNA pública: Noticias mundiales (CNN, BBC), clima, precios, tecnologías generales, cosas que buscarías en Google, siempre y cuando no se pida información actualizada.

    4: 'general' (Último recurso)
    - Solo para: Saludos ("Hola", "Buenos días"), agradecimientos, o preguntas que NO tienen nada que ver con la empresa, tambien si se requiere buscar informacion en tiempo real en internet para obtener los ultimos resultados mas actualizados.

    REGLA DE ORO: Si preguntas por "noticia", "precio" o "actualidad" -> ES WEB.
    """

    structured_llm = llm.with_structured_output(RouteDecision)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    router = prompt | structured_llm

    try:
        decision = router.invoke({"question": question})
        
        if not decision or not decision.destination:
            print("Router dudoso, enviando a: GENERAL")
            return {"route": "general"}

        route = decision.destination
        print(f"Decisión del Router: {route.upper()}")
        
        return {"route": route}

    except Exception as e:
        print(f"Error Router: {e}. Fallback a GENERAL.")
        return {"route": "general"}