import json

import httpx
import pytest

from adalat.ml import HTTPMLClient
from adalat.worker import Worker
from tests.test_pipeline import fault, stats, until, upload


async def test_stage_payloads_and_malformed_retry(
    db, sql, settings, documents, case_pdf
):
    """Check the actual content sent by the worker across all three stages."""
    doc = (await documents.register(case_pdf)).id
    metadata = {"index_id": str(doc), "pieces": 3}
    text = "A sample document"
    calls = []

    def respond(request):
        path = request.url.path
        calls.append(path)
        assert (
            request.method == "PUT" and request.headers["X-Attempt-Generation"] == "1"
        )
        assert "X-ML-Slot-Id" not in request.headers
        assert "X-ML-Slot-Epoch" not in request.headers
        if path == f"/documents/{doc}/ocr":
            assert request.content == case_pdf.data
            if len(calls) == 1:
                return httpx.Response(200, content=b'{"ocr_text":')
            return httpx.Response(200, json={"ocr_text": text})
        if path == f"/documents/{doc}/index":
            assert json.loads(request.content) == {"ocr_text": text}
            return httpx.Response(200, json={"index_metadata": metadata})
        assert path == f"/documents/{doc}/summary"
        assert json.loads(request.content) == {
            "ocr_text": text,
            "index_metadata": metadata,
        }
        return httpx.Response(200, json={"summary": "Sample"})

    async with httpx.AsyncClient(
        base_url="http://mock", transport=httpx.MockTransport(respond)
    ) as http:
        worker = Worker(settings, db, HTTPMLClient(http))
        await worker.execute(await worker.queue.claim("OCR"))
        job = await sql.fetchrow("SELECT status,retry_count,last_error FROM jobs")
        assert tuple(job) == ("PENDING", 1, "Invalid ML response")
        await sql.execute("UPDATE jobs SET available_at=now()")
        for pool in ("OCR", "background", "background"):
            await worker.execute(await worker.queue.claim(pool))
    state = await documents.get(doc, True)
    assert state["status"] == "COMPLETED" and state["ocr_text"] == text
    assert state["summary"] == "Sample" and state["index_metadata"] == metadata
    assert len(calls) == 4 and await sql.fetchval("SELECT count(*) FROM jobs") == 3


@pytest.mark.parametrize(
    ("stage", "body", "expected"),
    [
        ("OCR", b"{}", "OCR_FAILED"),
        ("OCR", rb'{"ocr_text":"bad\u0000text"}', "OCR_FAILED"),
        ("OCR", rb'{"ocr_text":"bad\ud800"}', "OCR_FAILED"),
        (
            "INDEX",
            rb'{"index_metadata":{"parts":["bad\u0000text"]}}',
            "INDEXING_FAILED",
        ),
        ("INDEX", rb'{"index_metadata":{"bad\u0000key":1}}', "INDEXING_FAILED"),
        ("INDEX", rb'{"index_metadata":{"value":1e400}}', "INDEXING_FAILED"),
        ("SUMMARIZE", rb'{"summary":"bad\u0000text"}', "SUMMARY_FAILED"),
    ],
)
async def test_unstorable_result_fails_stage(
    db, sql, settings, documents, case_pdf, stage, body, expected
):
    settings.retries = 0
    doc = (await documents.register(case_pdf)).id
    async with httpx.AsyncClient(
        base_url="http://mock",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=body)
        ),
    ) as http:
        worker = Worker(settings, db, HTTPMLClient(http))
        for current, result in [
            ("OCR", {"ocr_text": "sample"}),
            ("INDEX", {"index_metadata": {"pieces": 3}}),
            ("SUMMARIZE", None),
        ]:
            job = await worker.queue.claim("OCR" if current == "OCR" else "background")
            assert job.job_type == current
            if current == stage:
                await worker.execute(job)
                break
            await worker.queue.start(job)
            await worker.queue.complete(job, result)
    state = await documents.get(doc)
    assert state["status"] == expected and state["error"] == "Invalid ML response"
    assert not await sql.fetchval(
        "SELECT 1 FROM jobs WHERE status IN ('PENDING','IN_PROGRESS')"
    )


@pytest.mark.parametrize(
    ("stage", "expected"),
    [("INDEX", "INDEXING_FAILED"), ("SUMMARIZE", "SUMMARY_FAILED")],
)
async def test_exhausted_background_5xx_preserves_results(
    clients, worker, sql, settings, stage, expected
):
    api, mock = clients
    await fault(mock, stage, 503, count=settings.retries + 1)
    with worker():
        doc = (await upload(api)).json()["id"]
        saved = await until(api, doc, expected)
        assert "503" in saved["error"] and saved["has_ocr_text"]
        assert bool(saved["index_metadata"]) == (stage == "SUMMARIZE")
        assert saved["summary"] is None
        assert (
            await api.post("sessions", json={"document_id": doc})
        ).status_code == 422
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type=$1", stage)
            == settings.retries
        )
        calls = (await stats(mock))["calls"]
        assert calls[stage] == settings.retries + 1
        if stage == "INDEX":
            assert "SUMMARIZE" not in calls


async def test_pending_ml_delete_waits_for_confirmation(
    documents, case_pdf, settings, sql
):
    from adalat.ml import RetryPolicy

    doc = (await documents.register(case_pdf)).id
    await documents.delete(doc)
    queue = documents.queue
    policy = RetryPolicy(queue, settings)
    job = await queue.claim("background")
    await policy.resolve(job, httpx.Response(202))
    assert await sql.fetchval("SELECT is_deleting FROM documents WHERE id=$1", doc)
    assert (
        await sql.fetchval("SELECT status FROM jobs WHERE id=$1", job.id) == "PENDING"
    )
    await sql.execute("UPDATE jobs SET available_at=now()")
    await policy.resolve(await queue.claim("background"), httpx.Response(204))
    assert not await sql.fetchval("SELECT 1 FROM documents")


async def test_late_conflict_cannot_fail_new_generation(documents, case_pdf, settings):
    from adalat.ml import RetryPolicy

    first = await documents.register(case_pdf)
    queue = documents.queue
    old = await queue.claim("OCR")
    await queue.start(old)
    await queue.fail(old, "First attempt failed")
    second = await documents.register(case_pdf)
    assert (
        first.id == second.id and first.attempt_generation < second.attempt_generation
    )
    current = await queue.claim("OCR")
    await queue.start(current)
    await RetryPolicy(queue, settings).resolve(old, httpx.Response(409))
    await queue.complete(current, {"ocr_text": "Fresh"})
    saved = await documents.get(first.id, True)
    assert saved["ocr_text"] == "Fresh" and saved["error"] is None
