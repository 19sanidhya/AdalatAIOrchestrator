import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import UUID

import httpx
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import text

from adalat.chat import ChatClient, ChatService
from adalat.config import Settings
from adalat.db import Database
from adalat.documents import Documents
from adalat.notifications import Notifications
from adalat.pagination import page_size
from adalat.schemas import (
    UPLOAD_SCHEMA,
    Document,
    Message,
    Page,
    Question,
    Session,
    SessionRequest,
)
from adalat.storage import LocalFileStorage
from adalat.uploads import parse_upload


def create_app() -> FastAPI:
    settings = Settings()
    db = Database(settings)
    events = Notifications(settings.database_url)
    documents = Documents(db, settings, LocalFileStorage(settings.storage_dir), events)

    http = httpx.AsyncClient(base_url=settings.ml_url, timeout=settings.turn_ttl)
    chat = ChatService(db, settings, ChatClient(http))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        listener = asyncio.create_task(events.listen())
        try:
            yield
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
            await http.aclose()
            await db.engine.dispose()

    app = FastAPI(title="Adalat AI", lifespan=lifespan)
    routes = APIRouter(prefix="/api/v1")

    @app.get("/health")
    async def health():
        async with db.engine.connect() as connection:
            return {
                "slots": await connection.scalar(
                    text("SELECT count(*) FROM ml_permits")
                )
            }

    @routes.post(
        "/documents/ocr",
        status_code=201,
        openapi_extra=UPLOAD_SCHEMA,
        response_model=Document,
        response_model_exclude_unset=True,
        responses={
            200: {"model": Document, "description": "Duplicate PDF"},
            400: {"description": "Missing or invalid PDF"},
            413: {"description": "PDF exceeds 20 MiB"},
            422: {"description": "PDF exceeds 100 pages"},
            502: {"description": "OCR failed"},
            504: {"description": "OCR timed out"},
        },
    )
    async def upload(request: Request, response: Response):
        entry = await documents.register(await parse_upload(request))
        response.status_code = 201 if entry.created else 200
        return await documents.wait(entry, request)

    @routes.get(
        "/documents/{id}", response_model=Document, response_model_exclude_unset=True
    )
    async def get_document(id: UUID, include_ocr: bool = False):
        return await documents.get(id, include_ocr)

    @routes.get(
        "/documents", response_model=Page[Document], response_model_exclude_unset=True
    )
    async def list_documents(limit: str = "20", cursor: str | None = None):
        return await documents.list_page(page_size(limit, 100), cursor)

    @routes.delete("/documents/{id}", status_code=202)
    async def delete_document(id: UUID):
        await documents.delete(id)
        return {"id": id, "is_deleting": True}

    @routes.post("/sessions", status_code=201, response_model=Session)
    async def create_session(body: SessionRequest):
        return await chat.create(body.document_id)

    @routes.post(
        "/sessions/{id}/messages",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def ask(id: UUID, body: Question):
        turn = await chat.begin(id, body.question)
        return StreamingResponse(
            chat.stream(turn),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @routes.get("/sessions/{id}/messages", response_model=Page[Message])
    async def history(id: UUID, limit: str = "50", cursor: str | None = None):
        return await chat.history(id, page_size(limit, 200), cursor)

    app.include_router(routes)
    return app


app = create_app()
