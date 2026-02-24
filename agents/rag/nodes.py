from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from agents.rag.rag import load_vectorstore
from agents.router.router import GlobalState
from langchain.tools import tool
from langgraph.graph import MessagesState
from langchain_mcp_adapters.client import MultiServerMCPClient

@tool
def nttdata_context(query: str) -> str:
    """
    OBLIGATORIO: Esta tool debe utilizarse SIEMPRE que la pregunta esté relacionada con:
    - Información interna de la empresa
    - Procesos, políticas o lineamientos corporativos
    - Proyectos internos
    - Documentación confidencial
    - Procedimientos operativos
    - Información específica de NTT Data

    No responder directamente con conocimiento general si la consulta
    está vinculada a temas internos o empresariales.

    La función busca y devuelve información relevante desde los
    documentos internos oficiales de NTT Data.
    """

    vectorstore = load_vectorstore()
    docs = vectorstore.similarity_search(query, k=3)

    if not docs:
        return "__NO_DOCS_FOUND__"

    return "\n\n".join([doc.page_content for doc in docs])

tools = [nttdata_context]

llm = init_chat_model(model="gpt-5-nano", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def rag_agent(state: GlobalState):

    try:
        response = llm_with_tools.invoke(state["messages"])

        if "__NO_DOCS_FOUND__" in response.content:
            return{
                "error":"docs_not_found",
                "messages": state["messages"],
                "confidence": 0.0
            }
        return {
            "messages": state["messages"] + [response],
            "confidence": 0.85
        }

    except Exception:
        return{
            "error":"rag_failure",
            "messages": state["messages"],
            "confidence": 0.0
        }

tool_node = ToolNode(tools)
