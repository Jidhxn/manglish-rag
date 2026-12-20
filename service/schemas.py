from typing import Literal
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=5, ge=1, le=20)


class Passage(BaseModel):
    pid: int
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    script: Literal['roman', 'malayalam']
    normalized_query: str
    fix: Literal['none', 'lex', 'gemini']
    results: list[Passage]
    timings_ms: dict[str, float]


class AnswerResponse(SearchResponse):
    answer: str