"""Single-process mock. All state changes are protected by State.lock."""

import asyncio
import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict

type Stage = Literal["OCR", "INDEX", "SUMMARIZE", "DELETE_DOCUMENT", "CHAT"]
MAX_NON_CHAT = 10


class Fault(BaseModel):
    document_id: UUID | None = None
    stage: Stage
    status_code: int = Field(ge=400, le=599)
    count: PositiveInt = 1
    retry_after_seconds: int = Field(default=1, ge=0)
    drop_stream: bool = False


class Options(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="mock_")
    delays: dict[Stage, NonNegativeFloat] = {
        "OCR": 0.2,
        "INDEX": 0.3,
        "SUMMARIZE": 0.2,
        "CHAT": 0.15,
    }
    faults: list[Fault] = []


class State:
    def __init__(self):
        self.lock = asyncio.Lock()
        config = Options()
        self.delays = config.delays
        self.faults = config.faults
        self.active_non_chat = 0
        self.documents: dict[UUID, dict] = {}
        self.generations: dict[UUID, int] = {}
        self.tombstones: set[UUID] = set()
        self.index_locks: dict[tuple[UUID, int], asyncio.Lock] = defaultdict(
            asyncio.Lock
        )
        self.reset_stats()

    def reset_stats(self):
        self.peak = self.active_non_chat
        self.rejected = 0
        self.capacity_rejections = 0
        self.calls = Counter()
        self.events = deque(maxlen=2000)

    def record(self, doc: UUID, stage: Stage) -> Fault | None:
        self.calls[stage] += 1
        self.events.append(
            {"stage": stage, "document_id": str(doc), "at": time.monotonic()}
        )
        for fault in self.faults:
            if fault.stage == stage and fault.document_id in (None, doc):
                fault.count -= 1
                if not fault.count:
                    self.faults.remove(fault)
                return fault
        return None

    def check(self, doc: UUID, generation: int):
        if doc in self.tombstones:
            self.rejected += 1
            raise HTTPException(410, "Document deleted")
        if generation < self.generations.get(doc, 0):
            raise HTTPException(409, "Stale generation")

    async def execute(
        self, doc: UUID, stage: Stage, request: Request, generation: int | None = None
    ):
        async with self.lock:
            if stage != "DELETE_DOCUMENT":
                if generation is None:
                    raise HTTPException(400, "Missing generation")
                self.check(doc, generation)
            if self.active_non_chat >= MAX_NON_CHAT:
                self.capacity_rejections += 1
                raise HTTPException(
                    429, "ML capacity reached", headers={"Retry-After": "1"}
                )
            if generation is not None and generation > self.generations.get(doc, 0):
                self.generations[doc] = generation
                self.documents.pop(doc, None)
            fault = self.record(doc, stage)
            self.active_non_chat += 1
            self.peak = max(self.peak, self.active_non_chat)
        try:
            if fault and not (stage == "DELETE_DOCUMENT" and fault.status_code == 404):
                reject(fault)
            if stage == "INDEX":
                async with self.index_locks[doc, generation]:
                    async with self.lock:
                        self.check(doc, generation)
                        if existing := self.documents.get(doc, {}).get(stage):
                            return existing
                    return await self.compute(doc, stage, generation, request)
            if stage == "DELETE_DOCUMENT":
                await asyncio.sleep(self.delays.get(stage, 0))
                async with self.lock:
                    existed = self.documents.pop(doc, None)
                    self.tombstones.add(doc)
                    return Response(status_code=204 if existed and not fault else 404)
            return await self.compute(doc, stage, generation, request)
        finally:
            async with self.lock:
                self.active_non_chat -= 1

    async def compute(self, doc: UUID, stage: Stage, generation: int, request: Request):
        body = await request.body()
        await asyncio.sleep(self.delays.get(stage, 0))
        digest = hashlib.sha256(body).hexdigest()
        if stage == "OCR":
            result = {"ocr_text": f"Mock OCR for {len(body)} bytes (SHA-256 {digest})"}
        elif stage == "INDEX":
            result = {"index_metadata": {"index_id": str(doc), "digest": digest}}
        else:
            result = {"summary": f"Mock summary for document {doc}"}
        async with self.lock:
            self.check(doc, generation)
            self.documents.setdefault(doc, {})[stage] = result
            return result


def reject(fault: Fault):
    raise HTTPException(
        fault.status_code,
        "Injected ML fault",
        headers={"Retry-After": str(fault.retry_after_seconds)},
    )


class Chat(BaseModel):
    question: str
    history: list[dict[str, str]]


def create_app():
    app = FastAPI(title="Mock ML")
    state = State()

    @app.put("/documents/{doc}/{operation}")
    async def process(
        doc: UUID,
        operation: Literal["ocr", "index", "summary"],
        request: Request,
        x_attempt_generation: Annotated[int | None, Header(gt=0)] = None,
    ):
        stage: Stage = {"ocr": "OCR", "index": "INDEX", "summary": "SUMMARIZE"}[
            operation
        ]
        return await state.execute(doc, stage, request, x_attempt_generation)

    @app.delete("/documents/{doc}")
    async def delete(doc: UUID, request: Request):
        return await state.execute(doc, "DELETE_DOCUMENT", request)

    @app.post("/documents/{doc}/chat")
    async def chat(doc: UUID, body: Chat):
        async with state.lock:
            if doc in state.tombstones:
                raise HTTPException(410)
            fault = state.record(doc, "CHAT")
            if fault and not fault.drop_stream:
                reject(fault)

        async def stream():
            for delta in (
                "Mock answer ",
                f"({len(body.history)} prior messages) ",
                body.question,
            ):
                yield "event: chunk\ndata: " + json.dumps({"delta": delta}) + "\n\n"
                await asyncio.sleep(state.delays.get("CHAT", 0))
                if fault:
                    return
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/_test/faults")
    async def inject(fault: Fault):
        async with state.lock:
            state.faults.append(fault)
        return {"queued": True}

    @app.delete("/_test/faults")
    async def clear():
        async with state.lock:
            state.faults.clear()
        return Response(status_code=204)

    @app.put("/_test/delays")
    async def delays(values: dict[Stage, NonNegativeFloat]):
        async with state.lock:
            state.delays.update(values)
            return state.delays.copy()

    @app.delete("/_test/stats")
    async def reset():
        async with state.lock:
            state.reset_stats()
        return Response(status_code=204)

    @app.get("/_test/stats")
    async def stats():
        async with state.lock:
            return {
                "active_non_chat": state.active_non_chat,
                "peak_concurrent_non_chat": state.peak,
                "tombstoned_rejections": state.rejected,
                "capacity_rejections": state.capacity_rejections,
                "calls": dict(state.calls),
                "events": list(state.events),
                "documents": list(state.documents),
                "tombstones": list(state.tombstones),
            }

    return app


app = create_app()
