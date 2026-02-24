from typing import TypedDict, List
from langchain_core.messages import BaseMessage

class GlobalState(TypedDict, total=False):
    messages: List[BaseMessage]
    route: str
    error: str
    confidence: float
    fallback_attempet: bool
    retry_count: int


