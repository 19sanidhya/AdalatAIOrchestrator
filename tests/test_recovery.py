import asyncio
from pathlib import Path

import httpx
import pytest

from adalat.config import Settings
from adalat.ml import HTTPMLClient
from adalat.queue import PostgreSQLJobQueue
from adalat.worker import Worker
from tests.test_pipeline import fault, stats, until, upload, wait_call


async def test_fresh_upload_survives_expired_backlog(clients, worker, sql):
    api, mock = clients
    # Seven workers sleeping half a second per expired job would spend 13s
    # clearing this queue, longer than the fresh upload's 10s test deadline.
    await sql.execute("""
        WITH old AS (
            INSERT INTO documents(filename,size_bytes,page_count,content_hash,created_at)
            SELECT 'old.pdf',1,1,n::text,now()-interval '1 hour'
            FROM generate_series(1,182) n RETURNING id
        )
        INSERT INTO jobs(document_id,job_type,max_retries,deadline_at,created_at)
        SELECT id,'OCR',3,now()-interval '1 minute',now()-interval '1 hour' FROM old
    """)
    with worker("ocr", POLL="0.5"):
        response = await upload(api)
        assert response.status_code == 201, response.text
        assert response.json()["status"] == "OCR_COMPLETED"
        assert (await stats(mock))["calls"] == {"OCR": 1}
        assert (
            await sql.fetchval("""
            SELECT count(*) FROM jobs j JOIN documents d ON j.document_id=d.id
            WHERE j.job_type='OCR' AND j.status='FAILED' AND d.status='OCR_FAILED'
        """)
            == 182
        )


async def test_expired_ocr_with_live_worker_and_blocked_read(
    db, documents, case_pdf, sql, settings, monkeypatch
):
    entry = await documents.register(case_pdf)
    settings.heartbeat = 0.1
    cancelled = asyncio.Event()

    async def stalled_read(key):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with httpx.AsyncClient() as http:
        worker = Worker(settings, db, HTTPMLClient(http))
        monkeypatch.setattr(worker.storage, "read", stalled_read)
        # Only the remaining stage budget is available to this worker.
        await sql.execute(
            "UPDATE jobs SET deadline_at=clock_timestamp()+interval '1 second'"
        )
        job = await worker.queue.claim("OCR")
        initial = await sql.fetchval(
            "SELECT last_heartbeat_at FROM jobs WHERE id=$1", job.id
        )
        await asyncio.wait_for(worker.execute(job), timeout=3)

    assert cancelled.is_set()
    saved = await documents.get(entry.id)
    assert saved["status"] == "OCR_FAILED" and "deadline" in saved["error"]
    state = await sql.fetchrow(
        """
        SELECT status, claim_token, retry_count, last_heartbeat_at, deadline_at
        FROM jobs WHERE id=$1
    """,
        job.id,
    )
    assert state["status"] == "FAILED" and state["claim_token"] is None
    assert state["retry_count"] == 0
    assert initial < state["last_heartbeat_at"] <= state["deadline_at"]
    assert not await sql.fetchval("SELECT 1 FROM jobs WHERE job_type!='OCR'")


@pytest.mark.parametrize(
    ("stage", "code", "failure"),
    [
        ("OCR", 409, "OCR_FAILED"),
        ("INDEX", 410, "INDEXING_FAILED"),
        ("SUMMARIZE", 409, "SUMMARY_FAILED"),
    ],
)
async def test_current_conflict_fails_stage(clients, worker, sql, stage, code, failure):
    api, mock = clients
    await fault(mock, stage, code)
    with worker():
        response = await upload(api)
        if stage == "OCR":
            assert response.status_code == 502
            doc = response.json()["detail"]["document_id"]
        else:
            assert response.status_code == 201
            doc = response.json()["id"]
        saved = await until(api, doc, failure)
        assert str(code) in saved["error"]
        job = await sql.fetchrow(
            "SELECT status,last_error FROM jobs WHERE job_type=$1", stage
        )
        assert tuple(job) == ("FAILED", saved["error"])
        assert not await sql.fetchval(
            "SELECT 1 FROM jobs WHERE status IN ('PENDING','IN_PROGRESS')"
        )
        assert (await stats(mock))["calls"][stage] == 1


@pytest.mark.parametrize("code", [409, 410])
async def test_delete_conflict_preserves_failure_until_retry(
    clients, worker, sql, services, code
):
    api, mock = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        key = await sql.fetchval("SELECT storage_key FROM documents")
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        reply = await api.post(
            f"sessions/{session}/messages", json={"question": "Hello"}
        )
        assert "event: done" in reply.text
        await fault(mock, "DELETE_DOCUMENT", code)
        path = f"documents/{doc}"
        assert (await api.delete(path)).status_code == 202
        async with asyncio.timeout(6):
            while not (
                job := await sql.fetchrow(
                    "SELECT status,last_error FROM jobs WHERE job_type='DELETE_DOCUMENT' AND status IN ('FAILED','COMPLETED')"
                )
            ):
                await asyncio.sleep(0.05)
        assert job["status"] == "FAILED" and str(code) in job["last_error"]
        assert (await api.get(path)).status_code == 404
        assert await sql.fetchval("SELECT count(*) FROM messages") == 2
        assert doc in (await stats(mock))["documents"]
        assert (await api.delete(path)).status_code == 202
        async with asyncio.timeout(6):
            while await sql.fetchval("SELECT 1 FROM documents"):
                await asyncio.sleep(0.05)
        assert not await sql.fetchval(
            "SELECT 1 FROM sessions UNION ALL SELECT 1 FROM messages UNION ALL SELECT 1 FROM jobs"
        )
        assert not (Path(services[2]["STORAGE_DIR"]) / key).exists()
        metrics = await stats(mock)
        assert doc in metrics["tombstones"] and doc not in metrics["documents"]


async def test_default_crash_recovery_budget(db, sql, monkeypatch):
    # Exercise the shipped timings, bypassing the fast test overrides.
    for key in Settings.model_fields:
        monkeypatch.delenv(key.upper(), raising=False)
    settings = Settings(_env_file=None)
    queue = PostgreSQLJobQueue(db, settings)
    doc = await sql.fetchval(
        "INSERT INTO documents(filename,size_bytes,page_count,content_hash) VALUES('a',1,1,'a') RETURNING id"
    )
    async with db.engine.begin() as c:
        await queue.enqueue(c, doc, "OCR")
    first = await queue.claim("OCR")
    await queue.start(first)
    # Simulate a dead worker and a replacement polling one interval after expiry.
    await sql.execute(
        """UPDATE jobs SET last_heartbeat_at=last_heartbeat_at-$1*interval '1 second',
                         deadline_at=deadline_at-$1*interval '1 second'""",
        settings.reclaim + settings.poll,
    )
    recovered = await queue.claim("OCR")
    assert recovered and recovered.claim_token != first.claim_token
    assert await queue.start(recovered) > settings.ocr_timeout
    await queue.complete(recovered, {"ocr_text": "Recovered"})
    assert await sql.fetchval("SELECT status FROM documents") == "OCR_COMPLETED"


def test_invalid_recovery_window():
    with pytest.raises(ValueError, match="OCR deadline"):
        Settings(heartbeat=1, reclaim=7, poll=0.1, ocr_timeout=3, ocr_deadline=10)


async def test_recover_after_killed_index_worker(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"INDEX": 1.2})
    with worker("ocr"):
        doc = (await upload(api)).json()["id"]
    with worker("background") as victim:
        await wait_call(mock, "INDEX")
        victim.kill()
        victim.wait(timeout=3)
    with worker("background"):
        saved = await until(api, doc)
        assert saved["index_metadata"]["index_id"] == doc
        assert (await stats(mock))["calls"] == {"OCR": 1, "INDEX": 2, "SUMMARIZE": 1}
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type='INDEX'")
            == 1
        )


async def test_rate_limited_ocr_and_transient_delete(clients, worker, sql):
    api, mock = clients
    await fault(mock, "OCR", 429, retry_after_seconds=1)
    await fault(mock, "DELETE_DOCUMENT", 503)
    with worker():
        result = await upload(api)
        assert result.status_code == 201
        doc = result.json()["id"]
        await until(api, doc)
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type='OCR'") == 0
        )
        times = [e["at"] for e in (await stats(mock))["events"] if e["stage"] == "OCR"]
        assert len(times) == 2 and times[1] - times[0] >= 1
        assert (await api.delete(f"documents/{doc}")).status_code == 202
        async with asyncio.timeout(6):
            while await sql.fetchval("SELECT 1 FROM documents"):
                await asyncio.sleep(0.05)
        metrics = await stats(mock)
        assert metrics["calls"]["DELETE_DOCUMENT"] == 2 and doc in metrics["tombstones"]
