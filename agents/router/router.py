from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class GlobalState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    route: str
    error: str
    confidence: float
    fallback_attempet: bool
    retry_count: int
    topic: str
    email: str
    report_text: str
    pdf_path: str
    approved: bool
    web_content: str


