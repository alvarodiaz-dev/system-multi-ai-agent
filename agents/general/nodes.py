from typing import TypedDict

from langgraph.graph import MessagesState
from agents.router.router import GlobalState
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage

load_dotenv()

def general_agent(state: MessagesState):
    llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )

    response = llm.invoke(state["messages"])

    return {
        "messages": [AIMessage(content=response.content)]
    }