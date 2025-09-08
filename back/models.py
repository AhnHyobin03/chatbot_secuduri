from pydantic import BaseModel
from typing import List, Dict

class ChatRequest(BaseModel):
    question: str
    reset: bool = False
    # conversation history: list of {role: "user"|"assistant", content: str}
    history: List[Dict[str, str]] = []

class ChatResponse(BaseModel):
    answer: str
    source: str