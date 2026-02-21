import requests
from bs4 import BeautifulSoup
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from typing import Union, List, Sequence
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages import SystemMessage
from langchain.chat_models import init_chat_model
from agents.web.mcp_agent import get_web_agent
from langchain_core.messages import AIMessage, HumanMessage
from agents.web.mcp_agent import get_web_agent
from langgraph.graph import MessagesState
from typing import Any, Sequence, Union, Dict
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agents.web.mcp_agent import get_web_agent

@tool
def web_scraping_tool(url: str) -> str:
    """
    Esta herramienta se utiliza para obtener información de páginas web.
    Es útil para responder preguntas que requieren datos actualizados o específicos de un sitio web.

    La función realiza una solicitud HTTP a la URL proporcionada, analiza el contenido HTML y devuelve
    el texto extraído de la página. Si la página no es accesible o no se puede analizar, devuelve un mensaje de error.
    """
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.content, "html.parser")

        for script in soup(["script", "style"]):
            script.extract()

        text = soup.get_text()

        return text[:8000]
    except Exception as e:
        return f"Error al acceder a la página: {str(e)}"
    
tools = [web_scraping_tool]

llm = init_chat_model("gpt-5-nano", temperature=0.7)

llm_with_tools = llm.bind_tools(tools)
    
def web_agent(state: MessagesState):

    system_prompt = SystemMessage(
        content="""
        Eres un asistente especializado en búsqueda web.
        SIEMPRE debes usar la herramienta web_scraper para cualquier consulta que requiera datos actuales.
        No inventes datos. Devuelve solo información basada en la web.
        """
    )

    messages = [system_prompt] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages" : [response]
    }

async def web_node(state):
    agent = await get_web_agent()

    user_question = state["messages"][0]

    result = await agent.ainvoke({"messages": [user_question]})
    print("MCP result:", result)

    final_text = ""

    if isinstance(result, dict):
        msgs = result.get("messages", [])
        for msg in reversed(msgs):
            if isinstance(msg, AIMessage) and msg.content.strip():
                final_text = msg.content
                break
            elif isinstance(msg, ToolMessage) and msg.content:
                try:
                    if isinstance(msg.content, list) and len(msg.content) > 0:
                        final_text = msg.content[0].get("text", "")
                        if final_text.strip():
                            break
                except Exception:
                    continue

    if not final_text:
        final_text = "No se obtuvo respuesta del agente web."

    return {"messages": [AIMessage(content=final_text)]}

#tool_node = ToolNode(tools)