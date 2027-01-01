from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["queued", "processing", "ready", "unqueryable", "failed"]


class DocumentResponse(BaseModel):
    id: str
    filename: str
    status: DocumentStatus
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class PageText(BaseModel):
    page_number: int
    text: str


class DocumentTextResponse(BaseModel):
    document_id: str
    pages: list[PageText]


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class SourceResponse(BaseModel):
    page_number: int
    chunk_index: int
    text: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
