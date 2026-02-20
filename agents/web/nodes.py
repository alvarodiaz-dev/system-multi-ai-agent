import requests
from bs4 import BeautifulSoup
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage
from langchain.chat_models import init_chat_model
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
        Eres un asistente especializado en buscar información en internet.
        Si necesitas información externa, utiliza la herramienta web_scraper.
        Siempre responde de forma clara y estructurada.
        """
    )

    messages = [system_prompt] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages" : [response]
    }

async def web_node(state: MessagesState):
    agent = await get_web_agent()

    result = await agent.ainvoke({
        "messages": state["messages"]
    })

    print("\n==== DEBUG MCP ====")
    for msg in result["messages"]:
        print(type(msg), getattr(msg, "content", None))
    print("===================\n")

    return {
        "messages": result["messages"]
    }

tool_node = ToolNode(tools)