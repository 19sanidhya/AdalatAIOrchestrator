import base64
from uuid import UUID

from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class Cursor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    @classmethod
    def decode(cls, value: str):
        try:
            data = base64.b64decode(value, altchars=b"-_", validate=True)
            return cls.model_validate_json(data)
        except ValueError as exc:
            raise HTTPException(400, "Invalid cursor") from exc

    def encode(self) -> str:
        return base64.urlsafe_b64encode(self.model_dump_json().encode()).decode()


class DocumentCursor(Cursor):
    created_at: AwareDatetime
    id: UUID


class HistoryCursor(Cursor):
    sequence_number: int = Field(gt=0, le=2**63 - 1)


def page_size(raw: str, maximum: int) -> int:
    if not raw.isdecimal() or len(raw) > 4 or not 1 <= int(raw) <= maximum:
        raise HTTPException(400, "Invalid limit")
    return int(raw)
