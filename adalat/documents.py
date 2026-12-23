import asyncio
import logging
from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import HTTPException, Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection

from adalat.config import Settings
from adalat.db import Database, notify
from adalat.notifications import Notifications
from adalat.pagination import DocumentCursor
from adalat.queue import PostgreSQLJobQueue, cancel_pending
from adalat.storage import FileStorage, discard
from adalat.uploads import PDF

FIELDS = """id,filename,size_bytes,page_count,status,summary,index_metadata,error,
    ocr_text IS NOT NULL AS has_ocr_text,created_at,updated_at"""


@dataclass(frozen=True)
class Registration:
    id: UUID
    attempt_generation: int
    status: str
    created: bool


def failure(code: int, doc: UUID, error: str) -> HTTPException:
    return HTTPException(code, {"document_id": str(doc), "message": error})


class Documents:
    def __init__(
        self, db: Database, s: Settings, storage: FileStorage, events: Notifications
    ):
        self.db = db
        self.s = s
        self.storage = storage
        self.events = events
        self.queue = PostgreSQLJobQueue(db, s, storage)

    async def get(self, id: UUID, include_ocr: bool = False) -> dict:
        fields = FIELDS + (",ocr_text" if include_ocr else "")
        async with self.db.engine.connect() as c:
            row = (
                (
                    await c.execute(
                        text(
                            f"SELECT {fields} FROM documents WHERE id=:id AND NOT is_deleting"
                        ),
                        {"id": id},
                    )
                )
                .mappings()
                .first()
            )
        if not row:
            raise HTTPException(404, "Document not found")
        return dict(row)

    async def reserve(self, pdf: PDF) -> Registration:
        async def insert(c: AsyncConnection):
            while True:
                row = (
                    await c.execute(
                        text("""
                    INSERT INTO documents(filename,content_hash,size_bytes,page_count)
                    VALUES(:name,:digest,:size,:pages) ON CONFLICT DO NOTHING
                    RETURNING id,attempt_generation,status
                """),
                        {
                            "name": pdf.filename,
                            "digest": pdf.digest,
                            "size": len(pdf.data),
                            "pages": pdf.pages,
                        },
                    )
                ).first()
                if row:
                    return Registration(*row, True)
                row = (
                    await c.execute(
                        text("""SELECT id,attempt_generation,status FROM documents
                    WHERE content_hash=:digest AND NOT is_deleting AND status!='UPLOAD_FAILED' FOR UPDATE"""),
                        {"digest": pdf.digest},
                    )
                ).first()
                if row:
                    return Registration(*row, False)
                # The conflicting row was deleted or failed between statements.

        return await self.db.transaction(insert)

    async def register(self, pdf: PDF) -> Registration:
        entry = await self.reserve(pdf)
        if not entry.created and entry.status != "OCR_FAILED":
            return entry
        key = f"{uuid4()}.pdf"

        async def attach(c: AsyncConnection):
            locked = (
                await c.execute(
                    text("""SELECT id,attempt_generation,status FROM documents
                WHERE id=:id AND NOT is_deleting FOR UPDATE"""),
                    {"id": entry.id},
                )
            ).first()
            if not locked:
                raise HTTPException(404, "Document deleted")
            if (
                locked.status != entry.status
                or locked.attempt_generation != entry.attempt_generation
            ):
                return Registration(*locked, False)
            generation = entry.attempt_generation + int(not entry.created)
            await c.execute(
                text("""UPDATE documents SET storage_key=:key,status='UPLOADING',
                error=NULL,attempt_generation=:generation,updated_at=now() WHERE id=:id"""),
                {"key": key, "generation": generation, "id": entry.id},
            )
            await self.queue.enqueue(c, entry.id, "OCR")
            return Registration(entry.id, generation, "UPLOADING", True)

        async def mark_failed(c: AsyncConnection):
            current = await c.scalar(
                text("SELECT storage_key FROM documents WHERE id=:id FOR UPDATE"),
                {"id": entry.id},
            )
            if current == key:
                return True
            if entry.created:
                await c.execute(
                    text("""UPDATE documents SET status='UPLOAD_FAILED',error='PDF registration failed',
                    updated_at=now() WHERE id=:id AND status='UPLOADING' AND storage_key IS NULL
                    AND NOT is_deleting"""),
                    {"id": entry.id},
                )
                await notify(c, entry.id)
            return False

        try:
            await self.storage.save(key, pdf.data)
            registration = await self.db.transaction(attach)
        except HTTPException:
            await discard(self.storage, key)
            raise
        except (OSError, SQLAlchemyError) as exc:
            # A lost COMMIT response is ambiguous. Reconcile under the document lock.
            try:
                if await self.db.transaction(mark_failed):
                    return Registration(
                        entry.id,
                        entry.attempt_generation + int(not entry.created),
                        "UPLOADING",
                        True,
                    )
                await discard(self.storage, key)
            except SQLAlchemyError:
                logging.getLogger(__name__).exception(
                    "Registration uncertain, leaving PDF for recovery"
                )
            raise failure(500, entry.id, "PDF registration failed") from exc
        if not registration.created:
            await discard(self.storage, key)
        return registration

    async def wait(self, entry: Registration, request: Request) -> dict:
        end = asyncio.get_running_loop().time() + self.s.api_wait
        with self.events.subscribe(entry.id) as event:
            while True:
                event.clear()
                async with self.db.engine.connect() as c:
                    row = (
                        (
                            await c.execute(
                                text(f"""SELECT {FIELDS},attempt_generation FROM documents
                        WHERE id=:id AND NOT is_deleting"""),
                                {"id": entry.id},
                            )
                        )
                        .mappings()
                        .first()
                    )
                    if not row:
                        raise HTTPException(404, "Document deleted")
                    document = dict(row)
                    generation = document.pop("attempt_generation")
                    if generation != entry.attempt_generation:
                        # A newer restart can only follow a failed OCR attempt.
                        error = await c.scalar(
                            text("""SELECT last_error FROM jobs WHERE document_id=:id AND job_type='OCR'
                            ORDER BY created_at,id LIMIT 1 OFFSET :offset"""),
                            {"id": entry.id, "offset": entry.attempt_generation - 1},
                        )
                        document.update(
                            status="OCR_FAILED", error=error or "OCR failed"
                        )
                if document["status"] == "UPLOAD_FAILED":
                    raise failure(500, entry.id, document["error"])
                if document["status"] == "OCR_FAILED":
                    error = document["error"]
                    raise failure(
                        504 if "deadline" in error or "timed out" in error else 502,
                        entry.id,
                        error,
                    )
                if document["has_ocr_text"]:
                    return document
                remaining = end - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise failure(504, entry.id, "OCR wait timed out")
                if await request.is_disconnected():
                    raise HTTPException(499, "Client disconnected")
                try:
                    await asyncio.wait_for(
                        event.wait(), min(self.s.wait_poll, remaining)
                    )
                except TimeoutError:
                    pass

    async def list_page(self, limit: int, cursor: str | None):
        params = {"size": limit + 1}
        after = ""
        if cursor is not None:
            params.update(DocumentCursor.decode(cursor).model_dump())
            after = "AND (created_at,id)<(:created_at,:id)"
        async with self.db.engine.connect() as c:
            result = await c.execute(
                text(f"""SELECT {FIELDS} FROM documents WHERE NOT is_deleting {after}
                ORDER BY created_at DESC,id DESC LIMIT :size"""),
                params,
            )
            rows = result.mappings().all()
        next_cursor = None
        if len(rows) > limit:
            last = rows[limit - 1]
            next_cursor = DocumentCursor(
                id=last["id"], created_at=last["created_at"]
            ).encode()
        return {"items": [dict(r) for r in rows[:limit]], "next_cursor": next_cursor}

    async def delete(self, id: UUID):
        async def hide(c: AsyncConnection):
            if not await c.scalar(
                text("SELECT id FROM documents WHERE id=:id FOR UPDATE"), {"id": id}
            ):
                raise HTTPException(404, "Document not found")
            await c.execute(
                text(
                    "UPDATE documents SET is_deleting=true,updated_at=now() WHERE id=:id"
                ),
                {"id": id},
            )
            await cancel_pending(c, id)
            if not await c.scalar(
                text("""SELECT id FROM jobs WHERE document_id=:id
                AND job_type='DELETE_DOCUMENT' AND status IN ('PENDING','IN_PROGRESS') FOR UPDATE"""),
                {"id": id},
            ):
                await self.queue.enqueue(c, id, "DELETE_DOCUMENT")
            await notify(c, id)

        await self.db.transaction(hide)
