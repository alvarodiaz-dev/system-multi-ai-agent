import os
from typing import TypedDict
from langchain.chat_models import init_chat_model

class GlobalState(TypedDict, total=False):
    question: str
    route: str
    answer: str


