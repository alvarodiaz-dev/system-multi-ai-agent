import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from typing import Any
import os

critic_llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

CRIT_PROMPT = """
Actúa como revisor. Evalúa SOLO la última respuesta factual del análisis y devuelve JSON:

{
  "score": number,              // 0-100
  "issues": ["texto", ...],
  "feedback": "texto"
}

Reglas:
- Penaliza alucinaciones, falta de fuentes si corresponde, poca claridad.
- Devuelve SOLO JSON.
"""

async def critic_node(state: Any):
    last_analysis = state["messages"][-1]
    sys = SystemMessage(content=CRIT_PROMPT)

    try:
        resp = await critic_llm.ainvoke([sys, last_analysis])
        data = json.loads(resp.content)
        score = int(data.get("score", 80))
        issues = data.get("issues", [])
        feedback = data.get("feedback") or "; ".join(issues) if issues else ""
    except Exception:
        score = 80
        feedback = ""

    return {
        "critic_score": score,
        "critic_feedback": feedback
    }