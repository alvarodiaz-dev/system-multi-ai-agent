from langchain_openai import ChatOpenAI
import os
from langchain_core.messages import SystemMessage

analysis_llm = ChatOpenAI(
    model = "",
    temperature= 0,
    open_ai_key = os.getenv("OPENROUTER_API_KEY"),
    openai_api_base = "https://openrouter.ai/api/v1"
)

async def analysis_node(state):
    last_message = state["messages"][-1].content

    system_prompt = SystemMessage(
        content="""
        Eres un agente de análisis de datos.

        Tu trabajo:
        - Limpiar texto ruidoso extraído
        - Extraer información clave
        - Eliminar contenido irrelevante
        - Estructurar la respuesta claramente
        - Mejorar la claridad y coherencia

        NO inventes información.
        Usa solo el contenido proporcionado.
        """
    )
    
    response = await analysis_llm.ainvoke([
        system_prompt,
        state["messages"][-1]
    ])

    return {
        "messages": state["messages"] + [response]
    }

