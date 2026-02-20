from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
import os
import json

critic_llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

async def critic_node(state):
    last_response = state["messages"][-1].content

    system_prompt = SystemMessage(
        content="""
        Eres un evaluador estricto de IA.

        Evalúa la respuesta anterior y devuelve JSON:

        {
        "score": número entre 0 y 100,
        "issues": ["lista de problemas detectados"],
        "improved_answer": "respuesta final corregida o mejorada"
        }

        Reglas de puntuación:
        - Restar puntos por alucinaciones
        - Restar por falta de fuentes
        - Restar por falta de claridad
        - Restar por afirmaciones sin fundamento

        Devuelve SOLO JSON válido.
        """
    )

    response = await critic_llm.ainvoke([
        system_prompt,
        state["messages"][-1]
    ])

    try:
        data = json.loads(response.content)
    except:
        data = {
            "score":50,
            "issues": ["Invalid JSON from critic"],
            "improved_answer": last_response
        }

    state["critic_score"] = data["score"]
    state["final_answer"] = data["improved_answer"]

    return state