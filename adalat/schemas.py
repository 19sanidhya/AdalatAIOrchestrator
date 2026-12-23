"""Public API representations. Keep storage keys, claim tokens and hashes private."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class Document(BaseModel):
    id: UUID
    filename: str
    size_bytes: int
    page_count: int
    status: str
    summary: str | None
    index_metadata: dict | None
    error: str | None
    has_ocr_text: bool
    ocr_text: str | None = None
    created_at: datetime
    updated_at: datetime


class SessionRequest(BaseModel):
    document_id: UUID


class Session(SessionRequest):
    id: UUID
    created_at: datetime


class Question(BaseModel):
    question: str = ""


class Message(BaseModel):
    id: UUID
    session_id: UUID
    role: Literal["user", "assistant"]
    content: str
    sequence_number: int
    created_at: datetime


class Page[T](BaseModel):
    items: list[T]
    next_cursor: str | None


# Parsing is manual to enforce the byte limit as file parts arrive.
UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}
