from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from agents.router.router import GlobalState
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode

load_dotenv()

search = GoogleSerperAPIWrapper()

@tool
def general_serper_search(query: str) -> str:
    """
    Utiliza esta herramienta cuando necesites información actual o reciente.
    Devuelve resultados actualizados desde internet.
    """
    return search.run(query)

llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )

llm_with_tools = llm.bind_tools([general_serper_search])

def general_agent(state: GlobalState):

    response = llm_with_tools.invoke(state["messages"])

    return {
        "messages": state["messages"] + [response],
        "confidence": 0.6
    }
