from typing import TypedDict, List
from langchain_core.messages import BaseMessage

class GlobalState(TypedDict, total=False):
    messages: List[BaseMessage]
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


