from pydantic import BaseModel
from typing import List

class QueryRequest(BaseModel):
    session_id: str
    question: str

class QueryResponse(BaseModel):
    answer: str
    source_pages: List[int]
    latency_seconds: float