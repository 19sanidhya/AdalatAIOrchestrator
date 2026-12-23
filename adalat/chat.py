import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID, uuid4

import anyio
import httpx
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection

from adalat.config import Settings
from adalat.db import Database
from adalat.pagination import HistoryCursor


@dataclass(frozen=True)
class Turn:
    session: UUID
    document: UUID
    token: UUID
    sequence: int
    question: str
    history: list[dict[str, str]]


def ready(status: str | None):
    if status is None:
        raise HTTPException(404, "Document or session not found")
    if status != "COMPLETED":
        raise HTTPException(422, "Document is not ready for chat")


def event(name: str, **payload) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


class ChatClient:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http

    async def deltas(self, turn: Turn) -> AsyncIterator[str]:
        path = f"/documents/{turn.document}/chat"
        async with self.http.stream(
            "POST", path, json={"history": turn.history, "question": turn.question}
        ) as response:
            response.raise_for_status()
            name = ""
            data = []
            async for line in response.aiter_lines():
                if line:
                    field, _, value = line.partition(":")
                    if field == "event":
                        name = value.removeprefix(" ")
                    elif field == "data":
                        data.append(value.removeprefix(" "))
                    continue
                # Only a blank line commits an event. EOF can interrupt any field.
                if not name and not data:
                    continue
                payload = json.loads("\n".join(data))
                if not isinstance(payload, dict):
                    raise TypeError("Invalid event payload")
                if name == "done":
                    return
                if name != "chunk" or not isinstance(payload.get("delta"), str):
                    raise ValueError("Invalid upstream chunk")
                yield payload["delta"]
                name = ""
                data.clear()
            raise ValueError("Upstream closed before done")


class ChatService:
    def __init__(self, db: Database, s: Settings, client: ChatClient):
        self.db = db
        self.s = s
        self.client = client

    async def create(self, doc: UUID):
        async def insert(c: AsyncConnection):
            ready(
                await c.scalar(
                    text(
                        "SELECT status FROM documents WHERE id=:doc AND NOT is_deleting FOR UPDATE"
                    ),
                    {"doc": doc},
                )
            )
            row = (
                (
                    await c.execute(
                        text("""INSERT INTO sessions(document_id) VALUES(:doc)
                RETURNING id,document_id,created_at"""),
                        {"doc": doc},
                    )
                )
                .mappings()
                .one()
            )
            return dict(row)

        return await self.db.transaction(insert)

    async def lock(self, c: AsyncConnection, session: UUID):
        # Lock parent before child to serialize against cascades as well as other turns.
        parent = (
            await c.execute(
                text("""SELECT d.id,d.status FROM documents d JOIN sessions s ON s.document_id=d.id
            WHERE s.id=:id AND NOT d.is_deleting FOR UPDATE OF d"""),
                {"id": session},
            )
        ).first()
        ready(parent.status if parent else None)
        return (
            await c.execute(
                text("""SELECT document_id,active_turn_token,
            active_turn_expires_at>clock_timestamp() AS live FROM sessions WHERE id=:id FOR UPDATE"""),
                {"id": session},
            )
        ).one()

    async def begin(self, session: UUID, question: str) -> Turn:
        if (
            not question.strip()
            or len(question) > self.s.question_limit
            or "\x00" in question
        ):
            raise HTTPException(400, "Invalid question")
        token = uuid4()

        async def reserve(c: AsyncConnection):
            row = await self.lock(c, session)
            if row.active_turn_token and row.live:
                raise HTTPException(409, "Another turn is in progress")
            prior = (
                await c.execute(
                    text("""SELECT role,content,sequence_number FROM messages WHERE session_id=:id
                ORDER BY sequence_number DESC LIMIT :size"""),
                    {"id": session, "size": self.s.context_messages},
                )
            ).all()
            sequence = prior[0].sequence_number + 1 if prior else 1
            await c.execute(
                text("""UPDATE sessions SET active_turn_token=:token,
                active_turn_expires_at=clock_timestamp()+:ttl WHERE id=:id"""),
                {
                    "token": token,
                    "ttl": timedelta(seconds=self.s.turn_ttl),
                    "id": session,
                },
            )
            await c.execute(
                text("""INSERT INTO messages(session_id,role,content,sequence_number)
                VALUES(:id,'user',:question,:sequence)"""),
                {"id": session, "question": question, "sequence": sequence},
            )
            history = [{"role": m.role, "content": m.content} for m in reversed(prior)]
            return Turn(session, row.document_id, token, sequence, question, history)

        return await self.db.transaction(reserve)

    async def unlock(self, c: AsyncConnection, turn: Turn):
        await c.execute(
            text("""UPDATE sessions SET active_turn_token=NULL,active_turn_expires_at=NULL
            WHERE id=:id AND active_turn_token=:token"""),
            {"id": turn.session, "token": turn.token},
        )

    async def save(self, turn: Turn, answer: str) -> UUID:
        async def persist(c: AsyncConnection):
            row = await self.lock(c, turn.session)
            if row.active_turn_token != turn.token or not row.live:
                raise HTTPException(409, "Turn expired")
            message = await c.scalar(
                text("""INSERT INTO messages(session_id,role,content,sequence_number)
                VALUES(:id,'assistant',:answer,:sequence) RETURNING id"""),
                {"id": turn.session, "answer": answer, "sequence": turn.sequence + 1},
            )
            await self.unlock(c, turn)
            return message

        return await self.db.transaction(persist)

    async def stream(self, turn: Turn) -> AsyncIterator[str]:
        saved = False
        try:
            parts = []
            async with asyncio.timeout(self.s.turn_ttl * 0.95):
                async for delta in self.client.deltas(turn):
                    parts.append(delta)
                    yield event("chunk", delta=delta)
            answer = "".join(parts)
            if not answer.strip():
                raise ValueError("Empty answer")
            message = await self.save(turn, answer)
            saved = True
            yield event(
                "done", message_id=str(message), sequence_number=turn.sequence + 1
            )
        except HTTPException as exc:
            if exc.status_code == 404:
                yield event(
                    "error",
                    code="DOCUMENT_DELETED",
                    message="Document deleted during chat",
                )
            else:
                yield event("error", code="TURN_EXPIRED", message=exc.detail)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, TimeoutError):
            yield event("error", code="ML_STREAM_FAILED", message="Answer interrupted")
        except SQLAlchemyError as exc:
            logging.getLogger(__name__).exception("Assistant persistence failed")
            deleted = getattr(getattr(exc, "orig", None), "sqlstate", None) == "23503"
            yield event(
                "error",
                code="DOCUMENT_DELETED" if deleted else "SAVE_FAILED",
                message="Answer could not be saved",
            )
        finally:
            if not saved:
                # Starlette cancels the streaming task on disconnect. Finish token cleanup first.
                with anyio.CancelScope(shield=True):
                    await self.db.transaction(lambda c: self.unlock(c, turn))

    async def history(self, session: UUID, limit: int, cursor: str | None):
        start = (
            HistoryCursor.decode(cursor).sequence_number if cursor is not None else 0
        )

        async def load(c: AsyncConnection):
            if not await c.scalar(
                text("""SELECT s.id FROM sessions s JOIN documents d ON d.id=s.document_id
                WHERE s.id=:id AND NOT d.is_deleting FOR UPDATE OF s"""),
                {"id": session},
            ):
                raise HTTPException(404, "Session not found")
            rows = (
                (
                    await c.execute(
                        text("""SELECT id,session_id,role,content,sequence_number,created_at
                FROM messages WHERE session_id=:id AND sequence_number>:start
                ORDER BY sequence_number LIMIT :size"""),
                        {"id": session, "start": start, "size": limit + 1},
                    )
                )
                .mappings()
                .all()
            )
            next_cursor = None
            if len(rows) > limit:
                next_cursor = HistoryCursor(
                    sequence_number=rows[limit - 1]["sequence_number"]
                ).encode()
            return {
                "items": [dict(r) for r in rows[:limit]],
                "next_cursor": next_cursor,
            }

        return await self.db.transaction(load)
