from typing import TypedDict

from langgraph.graph import MessagesState
from agents.router.router import GlobalState
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

def general_agent(state: MessagesState):
    llm = init_chat_model(model="gpt-5-nano", temperature=0)
    question = state["messages"][-1].content
    response = llm.invoke(question)
    return {
        "messages": state["messages"] + [HumanMessage(content=response.content)]
    }
