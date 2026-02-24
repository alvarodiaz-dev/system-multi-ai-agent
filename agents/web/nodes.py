from langchain_core.messages import AIMessage
from agents.web.mcp_agent import get_web_agent

#@tool
#def web_scraping_tool(url: str) -> str:
#    """
#    Esta herramienta se utiliza para obtener información de páginas web.
#    Es útil para responder preguntas que requieren datos actualizados o específicos de un sitio web.
#
#    La función realiza una solicitud HTTP a la URL proporcionada, analiza el contenido HTML y devuelve
#    el texto extraído de la página. Si la página no es accesible o no se puede analizar, devuelve un mensaje de error.
#    """
#    try:
#        response = requests.get(url)
#        soup = BeautifulSoup(response.content, "html.parser")
#
#        for script in soup(["script", "style"]):
#            script.extract()
#
#        text = soup.get_text()
#
#        return text[:8000]
#    except Exception as e:
#        return f"Error al acceder a la página: {str(e)}"
#   
#tools = [web_scraping_tool]

#def web_agent(state: MessagesState):
#
#    system_prompt = SystemMessage(
#        content="""
#        Eres un asistente especializado en búsqueda web.
#        SIEMPRE debes usar la herramienta web_scraper para cualquier consulta que requiera datos actuales.
#        No inventes datos. Devuelve solo información basada en la web.
#        """
#    )

#    messages = [system_prompt] + state["messages"]
#
#    response = llm_with_tools.invoke(messages)
#
#    return {
#        "messages" : [response]
#    }

#llm = init_chat_model("gpt-5-nano", temperature=0.7)

#llm_with_tools = llm.bind_tools(tools)

async def web_node(state):

    try:
        agent = await get_web_agent()
        user_question = state["messages"][-1]

        result = await agent.ainvoke({"messages": [user_question]})

        if not result: 
            return{
                "error" : "empty_web_response",
                "messages": state["messages"],
                "confidence": 0.0
            }
        
        if isinstance(result, dict) and "messages" in result:
            if not result["messages"]:
                return{
                    "error": "empty_web_response",
                    "messages": state["messages"],
                    "confidende": 0.0
                }
            return{
            "messages": state["messages"] + result["messages"],
            "confidence": 0.7
            }
        
        if hasattr(result, "content"):
            return{
                "messages": state["messages"] + result,
                "confidence": 0.7
            }
        return{
            "error": "unexpected_web_format",
            "messages": state["messages"],
            "confidence": 0.0
        }
    
    except Exception:
        return {
            "error": "web_failure",
            "messages": state["messages"],
            "confidence": 0.0
        }

#tool_node = ToolNode(tools)