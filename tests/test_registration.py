import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError

from adalat.storage import LocalFileStorage
from tests.test_pipeline import stats, upload


@pytest.mark.parametrize("commit_succeeded", [True, False])
async def test_registration_connection_loss(
    documents, case_pdf, db, sql, monkeypatch, commit_succeeded
):
    """Interrupt the attachment transaction immediately before or after commit."""
    transaction = db.transaction

    async def interrupt_once(operation):
        # The file appears between reservation and the attachment transaction.
        files = list(documents.s.storage_dir.glob("*.pdf"))
        if not files:
            return await transaction(operation)
        monkeypatch.setattr(db, "transaction", transaction)
        if commit_succeeded:
            await transaction(operation)
        raise SQLAlchemyError("Database connection lost")

    monkeypatch.setattr(db, "transaction", interrupt_once)
    if commit_succeeded:
        entry = await documents.register(case_pdf)
        duplicate = await documents.register(case_pdf)
        assert entry.created and not duplicate.created and entry.id == duplicate.id
        key = await sql.fetchval(
            "SELECT storage_key FROM documents WHERE id=$1", entry.id
        )
        assert await documents.storage.read(key) == case_pdf.data
        assert await sql.fetchval("SELECT count(*) FROM jobs WHERE job_type='OCR'") == 1
    else:
        with pytest.raises(HTTPException) as exc:
            await documents.register(case_pdf)
        assert exc.value.status_code == 500
        saved = await documents.get(exc.value.detail["document_id"])
        assert saved["status"] == "UPLOAD_FAILED" and saved["error"]
        assert not await sql.fetchval("SELECT 1 FROM jobs")
        assert not list(documents.s.storage_dir.glob("*.pdf"))


async def test_failed_replacement_write_then_success(
    documents, case_pdf, sql, settings
):
    first = await documents.register(case_pdf)
    queue = documents.queue
    job = await queue.claim("OCR")
    await queue.start(job)
    await queue.fail(job, "Original OCR error")
    unavailable = settings.storage_dir / "unavailable"
    unavailable.touch()
    storage = documents.storage
    documents.storage = LocalFileStorage(unavailable)
    with pytest.raises(HTTPException) as exc:
        await documents.register(case_pdf)
    assert exc.value.status_code == 500
    saved = await documents.get(first.id)
    assert saved["status"] == "OCR_FAILED" and saved["error"] == "Original OCR error"
    assert await sql.fetchval("SELECT attempt_generation FROM documents") == 1
    assert await sql.fetchval("SELECT count(*) FROM jobs") == 1
    documents.storage = storage
    replacement = await documents.register(case_pdf)
    assert replacement.id == first.id and replacement.attempt_generation == 2
    job = await queue.claim("OCR")
    assert await storage.read(job.storage_key) == case_pdf.data
    await queue.start(job)
    await queue.complete(job, {"ocr_text": "Recovered"})
    saved = await documents.get(first.id)
    assert saved["status"] == "OCR_COMPLETED" and saved["error"] is None


async def test_polling_recovers_without_listener(documents, case_pdf):
    # The fixture has no LISTEN connection. Wait until the initial read
    # has finished before completing OCR so only the polling path can wake it.
    entry = await documents.register(case_pdf)
    waiting = asyncio.Event()
    request = AsyncMock()

    async def connected():
        waiting.set()
        return False

    request.is_disconnected.side_effect = connected
    async with asyncio.timeout(3), asyncio.TaskGroup() as tasks:
        response = tasks.create_task(documents.wait(entry, request))
        await waiting.wait()
        job = await documents.queue.claim("OCR")
        await documents.queue.start(job)
        await documents.queue.complete(job, {"ocr_text": "Recovered"})
    assert response.result()["status"] == "OCR_COMPLETED"


async def test_worker_returns_after_ocr_deadline(clients, worker, sql):
    api, mock = clients
    async with asyncio.timeout(8), asyncio.TaskGroup() as tasks:
        pending = tasks.create_task(upload(api))
        while not await sql.fetchval("SELECT 1 FROM jobs WHERE status='PENDING'"):
            await asyncio.sleep(0.05)
        await sql.execute("UPDATE jobs SET deadline_at=now()-interval '1 second'")
        with worker("ocr"):
            response = await pending
            assert response.status_code == 504
            doc = response.json()["detail"]["document_id"]
            saved = (await api.get(f"documents/{doc}")).json()
            assert saved["status"] == "OCR_FAILED" and "deadline" in saved["error"]
            assert not (await stats(mock))["calls"]


async def test_equal_timestamps_and_insert_between_pages(clients, sql):
    api, _ = clients
    await sql.execute("""INSERT INTO documents(filename,size_bytes,page_count,content_hash,created_at)
        SELECT 'p.pdf',1,1,n::text,now()-interval '1 hour' FROM generate_series(1,5) n""")
    expected = [
        str(r["id"])
        for r in await sql.fetch("SELECT id FROM documents ORDER BY id DESC")
    ]
    page = (await api.get("documents?limit=2")).json()
    seen = [row["id"] for row in page["items"]]
    await sql.execute(
        "INSERT INTO documents(filename,size_bytes,page_count,content_hash) VALUES('new.pdf',1,1,'new')"
    )
    for _ in range(2):
        assert page["next_cursor"]
        page = (
            await api.get(
                "documents", params={"limit": 2, "cursor": page["next_cursor"]}
            )
        ).json()
        seen.extend(row["id"] for row in page["items"])
    assert seen == expected and page["next_cursor"] is None
