import asyncio
from io import BytesIO

from pypdf import PdfWriter


def pdf(seed=0, pages=1):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200 + seed, height=200)
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


async def upload(api, data=None):
    return await api.post(
        "documents/ocr",
        files={
            "file": ("case.pdf", pdf() if data is None else data, "application/pdf")
        },
    )


async def stats(mock):
    return (await mock.get("/_test/stats")).json()


async def wait_call(mock, stage, timeout=8):
    async with asyncio.timeout(timeout):
        while not (await stats(mock))["calls"].get(stage):
            await asyncio.sleep(0.025)


async def test_synchronous_handoff(clients, sql, worker):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 0.65})
    with (
        worker("ocr", OCR_WORKERS="1") as first,
        worker("ocr", OCR_WORKERS="1") as second,
    ):
        request = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        assert first.poll() is None and second.poll() is None and not request.done()
        assert (
            await sql.fetchval(
                "SELECT count(*) FROM jobs WHERE status='IN_PROGRESS' AND claim_token IS NOT NULL"
            )
            == 1
        )
        response = await request
        assert response.status_code == 201, response.text
        document = response.json()
        assert document["status"] == "OCR_COMPLETED"
        assert (await stats(mock))["calls"] == {"OCR": 1}
        rows = await sql.fetch("SELECT job_type,status FROM jobs ORDER BY job_type")
        assert [tuple(r) for r in rows] == [("INDEX", "PENDING"), ("OCR", "COMPLETED")]
        saved = (await api.get(f"documents/{document['id']}?include_ocr=true")).json()
        assert saved["ocr_text"] == await sql.fetchval("SELECT ocr_text FROM documents")
        assert saved["has_ocr_text"]


async def test_invalid_inputs_never_reach_ml(clients, sql):
    api, mock = clients
    assert (await api.post("documents/ocr")).status_code == 400
    encrypted = PdfWriter()
    encrypted.add_blank_page(100, 100)
    encrypted.encrypt("password")
    buffer = BytesIO()
    encrypted.write(buffer)
    for data, expected in [
        (buffer.getvalue(), 400),
        (b"text", 400),
        (b"%PDF-1.4 broken", 400),
        (pdf().ljust(20 * 1024**2 + 1, b" "), 413),
        (pdf(pages=101), 422),
    ]:
        assert (await upload(api, data)).status_code == expected
    assert not (await stats(mock))["calls"]
    assert not await sql.fetchval("SELECT count(*) FROM documents")


async def fault(mock, stage, status_code, **values):
    r = await mock.post(
        "/_test/faults", json=dict(stage=stage, status_code=status_code, **values)
    )
    r.raise_for_status()


async def until(api, id, status="COMPLETED", timeout=12):
    async with asyncio.timeout(timeout):
        while True:
            r = await api.get(f"documents/{id}")
            if r.status_code == 404 and status == "deleted":
                return
            r.raise_for_status()
            if r.json()["status"] == status:
                return r.json()
            await asyncio.sleep(0.05)


async def test_full_recovery(clients, sql, worker):
    api, mock = clients
    await fault(mock, "INDEX", 500)
    await fault(mock, "SUMMARIZE", 429, retry_after_seconds=1)
    with worker():
        doc = (await upload(api)).json()
        saved = await until(api, doc["id"], timeout=5)
        assert saved["summary"] and saved["index_metadata"]["index_id"] == doc["id"]
        assert dict(await sql.fetch("SELECT job_type,retry_count FROM jobs")) == {
            "OCR": 0,
            "INDEX": 1,
            "SUMMARIZE": 0,
        }
        metrics = await stats(mock)
        assert metrics["calls"] == {"OCR": 1, "INDEX": 2, "SUMMARIZE": 2}
        times = [e["at"] for e in metrics["events"] if e["stage"] == "SUMMARIZE"]
        assert times[1] - times[0] >= 1
        await answer(api, doc["id"])


async def test_deletion_during_index_and_pagination(clients, sql, worker, services):
    from pathlib import Path

    api, mock = clients
    await mock.put("/_test/delays", json={"INDEX": 1})
    with worker():
        first = (await upload(api)).json()["id"]
        await wait_call(mock, "INDEX")
        key = await sql.fetchval("SELECT storage_key FROM documents")
        second = (await upload(api, pdf(2))).json()["id"]
        page = await api.get("documents?limit=1")
        assert page.status_code == 200
        assert page.json()["items"][0]["id"] == second
        next_page = (
            await api.get("documents", params={"cursor": page.json()["next_cursor"]})
        ).json()
        assert next_page["items"][0]["id"] == first and next_page["next_cursor"] is None
        for query in ("limit=0", "limit=101", "limit=no", "cursor=bad"):
            assert (await api.get("documents?" + query)).status_code == 400
        path = f"documents/{first}"
        assert (await api.delete(path)).status_code == 202
        assert (await api.delete(path)).status_code == 202
        assert (await api.get(path)).status_code == 404
        assert len((await api.get("documents")).json()["items"]) == 1
        async with asyncio.timeout(5):
            while await sql.fetchval("SELECT 1 FROM documents WHERE id=$1", first):
                await asyncio.sleep(0.05)
        assert not (Path(services[2]["STORAGE_DIR"]) / key).exists()
        assert (
            await mock.put("/" + path + "/index", headers={"X-Attempt-Generation": "1"})
        ).status_code == 410
        metrics = await stats(mock)
        assert first in metrics["tombstones"] and first not in metrics["documents"]
        assert not any(
            e["document_id"] == first and e["stage"] == "SUMMARIZE"
            for e in metrics["events"]
        )
        assert (await api.delete(path)).status_code == 404


async def test_dedup_restart_after_exhaustion(clients, worker, sql):
    api, mock = clients
    await fault(mock, "OCR", 500, count=4)
    with worker():
        req = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        key = await sql.fetchval("SELECT storage_key FROM documents")
        response = await req
        assert response.status_code == 502
        id = response.json()["detail"]["document_id"]
        failed = await until(api, id, "OCR_FAILED")
        assert failed["error"] and not failed["has_ocr_text"]
        assert not await sql.fetchval("SELECT storage_key FROM documents")
        await mock.put("/_test/delays", json={"OCR": 0.4})
        responses = await asyncio.gather(upload(api), upload(api))
        assert sorted(r.status_code for r in responses) == [200, 201]
        assert all(r.json()["id"] == id for r in responses)
        await until(api, id)
        assert (await upload(api)).status_code == 200
        assert await sql.fetchval("SELECT attempt_generation FROM documents") == 2
        assert key and await sql.fetchval("SELECT storage_key FROM documents") != key
        assert (await stats(mock))["calls"]["OCR"] == 5
        assert [
            r[0]
            for r in await sql.fetch(
                "SELECT retry_count FROM jobs WHERE job_type='OCR' ORDER BY created_at"
            )
        ] == [3, 0]


async def test_multiple_replicas_and_background_progress(clients, worker):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 0.65, "INDEX": 0.2, "SUMMARIZE": 0.12})
    with worker(), worker():
        uploads = [asyncio.create_task(upload(api, pdf(i))) for i in range(15)]
        await wait_call(mock, "SUMMARIZE")
        assert any(not task.done() for task in uploads)
        responses = await asyncio.gather(*uploads)
        assert all(r.status_code == 201 for r in responses)
        ids = {r.json()["id"] for r in responses}
        assert len(ids) == 15
        await asyncio.gather(*(until(api, id) for id in ids))
        metrics = await stats(mock)
        assert 7 <= metrics["peak_concurrent_non_chat"] <= 10
        assert metrics["capacity_rejections"] == 0
        assert metrics["calls"] == {"OCR": 15, "INDEX": 15, "SUMMARIZE": 15}


async def answer(api, id):
    import json

    session = await api.post("sessions", json={"document_id": id})
    assert session.status_code == 201
    path = f"sessions/{session.json()['id']}/messages"
    assert (await api.get(path)).json() == {"items": [], "next_cursor": None}
    events = []
    async with api.stream("POST", path, json={"question": "What happened?"}) as stream:
        assert stream.headers["content-type"].startswith("text/event-stream")
        async for line in stream.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            if line.startswith("data: "):
                events.append((event, json.loads(line[6:])))
                if len(events) == 1:
                    history = (await api.get(path)).json()["items"]
                    assert (
                        len(history) == 1 and history[0]["content"] == "What happened?"
                    )
                    assert (
                        await api.post(path, json={"question": "Concurrent?"})
                    ).status_code == 409
    assert [e for e, _ in events] == ["chunk", "chunk", "chunk", "done"]
    page = (await api.get(path + "?limit=1")).json()
    final = (await api.get(path, params={"cursor": page["next_cursor"]})).json()
    assert final["next_cursor"] is None
    saved = final["items"][0]
    assert saved["role"] == "assistant" and saved["sequence_number"] == 2
    assert saved["id"] == events[-1][1]["message_id"]
    assert saved["content"] == "".join(data["delta"] for _, data in events[:-1])
    return path


async def test_chat_and_cascade(clients, sql, worker):
    api, mock = clients
    await mock.put("/_test/delays", json={"INDEX": 0.5})
    with worker():
        id = (await upload(api)).json()["id"]
        assert (await api.post("sessions", json={"document_id": id})).status_code == 422
        await until(api, id)
        path = await answer(api, id)
        other = await answer(api, id)
        assert path != other
        for question in (" ", "x" * 4001):
            assert (
                await api.post(path, json={"question": question})
            ).status_code == 400
        for query in ("limit=201", "cursor=???"):
            assert (await api.get(path + "?" + query)).status_code == 400
        await fault(mock, "CHAT", 500, drop_stream=True)
        result = await api.post(path, json={"question": "Next?"})
        assert "event: error" in result.text and "event: done" not in result.text
        assert len((await api.get(path)).json()["items"]) == 3
        assert len((await api.get(other)).json()["items"]) == 2
        async with api.stream("POST", other, json={"question": "Another?"}) as stream:
            lines = stream.aiter_lines()
            assert await anext(lines) == "event: chunk"
            assert (await api.delete("documents/" + id)).status_code == 202
            assert (await api.get(path)).status_code == 404
            assert (
                await api.post(other, json={"question": "Deleted?"})
            ).status_code == 404
            assert "DOCUMENT_DELETED" in "".join([line async for line in lines])
        async with asyncio.timeout(4):
            while await sql.fetchval("SELECT count(*) FROM messages"):
                await asyncio.sleep(0.05)
        assert not await sql.fetchval("SELECT count(*) FROM sessions")


async def test_killed_worker_reclaim_and_quarantine(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 1.6})
    with worker("ocr", OCR_WORKERS="1") as victim:
        waiting = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        slot = await sql.fetchval(
            "SELECT slot_id FROM ml_permits WHERE owner_token IS NOT NULL"
        )
        token = await sql.fetchval("SELECT claim_token FROM jobs")
        victim.kill()
        victim.wait(timeout=3)
    await mock.put("/_test/delays", json={"OCR": 0.1})
    with worker():
        response = await waiting
        assert response.status_code == 201
        await until(api, response.json()["id"])
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type='OCR'") == 1
        )
        assert await sql.fetchval(
            "SELECT owner_token IS NOT NULL FROM ml_permits WHERE slot_id=$1", slot
        )
        assert not await sql.fetchval("SELECT 1 FROM jobs WHERE claim_token=$1", token)
        async with asyncio.timeout(6):
            while not await sql.fetchval(
                "SELECT owner_token IS NULL AND cooldown_until>now() FROM ml_permits WHERE slot_id=$1",
                slot,
            ):
                await asyncio.sleep(0.05)
        assert (await stats(mock))["calls"]["OCR"] == 2


async def test_disconnect_keeps_only_question(clients, worker, sql):
    api, mock = clients
    with worker():
        id = (await upload(api)).json()["id"]
        await until(api, id)
        session = (await api.post("sessions", json={"document_id": id})).json()
        path = f"sessions/{session['id']}/messages"
        await mock.put("/_test/delays", json={"CHAT": 0.6})
        async with api.stream("POST", path, json={"question": "Hello?"}) as stream:
            assert await anext(stream.aiter_lines()) == "event: chunk"
        async with asyncio.timeout(1.5):
            while await sql.fetchval("SELECT active_turn_token FROM sessions"):
                await asyncio.sleep(0.05)
        assert [m["role"] for m in (await api.get(path)).json()["items"]] == ["user"]


async def test_deadline_then_delete_missing_ml_data(clients, worker, sql):
    api, mock = clients
    await fault(mock, "OCR", 429, retry_after_seconds=30)
    with worker():
        result = await upload(api)
        assert result.status_code == 504
        id = result.json()["detail"]["document_id"]
        assert (await until(api, id, "OCR_FAILED"))["error"]
        assert await sql.fetchval("SELECT retry_count FROM jobs") == 0
        assert (await api.delete("documents/" + id)).status_code == 202
        async with asyncio.timeout(4):
            while await sql.fetchval("SELECT 1 FROM documents"):
                await asyncio.sleep(0.05)
        assert id in (await stats(mock))["tombstones"]


async def test_heartbeat_loss_cancels_http_and_quarantines(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 2.6})
    with worker():
        waiting = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        await sql.execute("UPDATE jobs SET claim_token=gen_random_uuid()")
        async with asyncio.timeout(2):
            while not await sql.fetchval(
                "SELECT 1 FROM ml_permits WHERE cooldown_until>now()"
            ):
                await asyncio.sleep(0.05)
        assert (await stats(mock))["active_non_chat"] == 1
        assert not waiting.done()
        await mock.put("/_test/delays", json={"OCR": 0.1})
        assert (await waiting).status_code == 201
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type='OCR'") == 1
        )


async def test_exhausted_reclaim_skips_ml(clients, sql, worker):
    api, mock = clients
    with worker("ocr"):
        doc = (await upload(api)).json()
    await sql.execute("""UPDATE jobs SET status='IN_PROGRESS',retry_count=max_retries,
        claim_token=gen_random_uuid(),last_heartbeat_at=now()-interval '10 seconds' WHERE job_type='INDEX'""")
    with worker("background"):
        failed = await until(api, doc["id"], "INDEXING_FAILED")
        assert "budget" in failed["error"] and failed["has_ocr_text"]
        assert (await upload(api)).status_code == 200
        assert (await stats(mock))["calls"] == {"OCR": 1}


async def test_permanent_summary_failure_and_delete_retry(clients, sql, worker):
    api, mock = clients
    await fault(mock, "SUMMARIZE", 400)
    await fault(mock, "DELETE_DOCUMENT", 400)
    with worker():
        id = (await upload(api)).json()["id"]
        failed = await until(api, id, "SUMMARY_FAILED")
        assert failed["index_metadata"] and "400" in failed["error"]
        assert (await api.delete("documents/" + id)).status_code == 202
        async with asyncio.timeout(5):
            while not await sql.fetchval(
                "SELECT 1 FROM jobs WHERE job_type='DELETE_DOCUMENT' AND status='FAILED'"
            ):
                await asyncio.sleep(0.05)
        assert (await api.get("documents/" + id)).status_code == 404
        replacement = (await upload(api)).json()["id"]
        assert replacement != id
        assert (await api.delete("documents/" + id)).status_code == 202
        await until(api, replacement)
        async with asyncio.timeout(5):
            while await sql.fetchval("SELECT 1 FROM documents WHERE id=$1", id):
                await asyncio.sleep(0.05)
        assert (await stats(mock))["calls"]["DELETE_DOCUMENT"] == 2


async def test_delete_while_waiting_for_ocr(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 0.8})
    with worker():
        request = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        id = await sql.fetchval("SELECT id FROM documents")
        assert (await api.delete(f"documents/{id}")).status_code == 202
        assert (await request).status_code == 404
        async with asyncio.timeout(4):
            while await sql.fetchval("SELECT 1 FROM documents"):
                await asyncio.sleep(0.05)
        assert (await stats(mock))["calls"] == {"OCR": 1, "DELETE_DOCUMENT": 1}


async def test_job_heartbeat_keeps_index_lease_fixed(clients, worker, sql, settings):
    api, mock = clients
    await mock.put("/_test/delays", json={"INDEX": 3.6})
    with worker(), worker():
        doc = (await upload(api)).json()
        await wait_call(mock, "INDEX")
        # Observe a second job heartbeat while the original ML call is still active.
        query = """SELECT p.expires_at - p.acquired_at
            FROM ml_permits p JOIN jobs j ON j.job_type=p.job_type
            WHERE p.job_type='INDEX' AND j.status='IN_PROGRESS'
              AND j.last_heartbeat_at > p.acquired_at + interval '1.5 seconds'"""
        async with asyncio.timeout(3):
            while (lease := await sql.fetchval(query)) is None:
                await asyncio.sleep(0.05)
        assert lease.total_seconds() == settings.lease
        await until(api, doc["id"])
        assert (await stats(mock))["calls"] == {"OCR": 1, "INDEX": 1, "SUMMARIZE": 1}
        assert not await sql.fetchval("SELECT 1 FROM jobs WHERE retry_count!=0")


async def test_api_contract_includes_upload_and_sse(clients):
    api, _ = clients
    spec = (await api.get("../../openapi.json")).json()["paths"]
    upload = spec["/api/v1/documents/ocr"]["post"]
    assert "multipart/form-data" in upload["requestBody"]["content"]
    assert "200" in upload["responses"]
    assert (
        "text/event-stream"
        in spec["/api/v1/sessions/{id}/messages"]["post"]["responses"]["200"]["content"]
    )


async def test_exact_pdf_limits_and_duplicate_across_api_processes(
    clients, worker, sql, services
):
    import httpx

    from tests.conftest import server

    api, mock = clients
    data = pdf(pages=100)
    data = data.replace(
        b"startxref", b" " * (20 * 1024**2 - len(data) - 1) + b"\nstartxref"
    )
    assert len(data) == 20 * 1024**2
    await mock.put("/_test/delays", json={"OCR": 0.5})
    with worker(), server("adalat.api:app", "/health", services[2]) as replica:
        async with httpx.AsyncClient(base_url=replica, timeout=20) as other:
            first, second = await asyncio.gather(
                upload(api, data),
                other.post(
                    "/api/v1/documents/ocr", files={"file": ("renamed.pdf", data)}
                ),
            )
            assert sorted([first.status_code, second.status_code]) == [200, 201]
            assert first.json()["id"] == second.json()["id"]
            assert first.json()["page_count"] == 100
            await until(api, first.json()["id"])
            assert await sql.fetchval("SELECT count(*) FROM documents") == 1
            assert (await stats(mock))["calls"] == {
                "OCR": 1,
                "INDEX": 1,
                "SUMMARIZE": 1,
            }


async def test_sustained_demand_and_chat_bypass(clients, worker, sql):
    api, mock = clients
    with worker(), worker():
        ready = (await upload(api)).json()["id"]
        await until(api, ready)
        await mock.put(
            "/_test/delays",
            json={"OCR": 0.45, "INDEX": 0.1, "SUMMARIZE": 0.06, "CHAT": 0.06},
        )
        requests = []
        for batch in range(6):
            requests.extend(
                asyncio.create_task(upload(api, pdf(1 + batch * 5 + i)))
                for i in range(5)
            )
            await asyncio.sleep(0.12)
        # Fill the OCR pool continuously and verify an earlier document finishes.
        async with asyncio.timeout(5):
            while not await sql.fetchval(
                """SELECT count(*)>1 FROM documents WHERE status='COMPLETED'"""
            ):
                await asyncio.sleep(0.04)
        assert (
            await sql.fetchval(
                "SELECT count(*) FROM jobs WHERE job_type='OCR' AND status='PENDING'"
            )
            > 0
        )
        await answer(api, ready)
        assert not await sql.fetchval("SELECT 1 FROM ml_permits WHERE job_type='CHAT'")
        responses = await asyncio.gather(*requests)
        assert all(r.status_code == 201 for r in responses)
        async with asyncio.timeout(12):
            while (
                await sql.fetchval(
                    "SELECT count(*) FROM documents WHERE status='COMPLETED'"
                )
                != 31
            ):
                await asyncio.sleep(0.1)
        assert (await stats(mock))["capacity_rejections"] == 0


async def test_notification_wakes_waiter_before_fallback(clients, worker, services):
    import httpx

    from tests.conftest import server

    _, mock = clients
    env = dict(services[2], WAIT_POLL="12")
    with worker(), server("adalat.api:app", "/health", env) as replica:
        async with httpx.AsyncClient(base_url=replica + "/api/v1/", timeout=4) as api:
            await mock.put("/_test/delays", json={"OCR": 0.4})
            result = await upload(api)
            assert result.status_code == 201


async def test_deadline_at_completion_rejects_late_ocr(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 0.6})
    with worker():
        pending = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        await sql.execute("UPDATE jobs SET deadline_at=now()")
        assert (await pending).status_code == 504
        assert await sql.fetchval("SELECT status FROM documents") == "OCR_FAILED"
        assert await sql.fetchval("SELECT count(*) FROM jobs") == 1
        assert not await sql.fetchval("SELECT ocr_text FROM documents")


async def test_timed_out_ocr_recovers_on_another_slot(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 4})
    with worker():
        pending = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        await mock.put("/_test/delays", json={"OCR": 0.05})
        response = await pending
        assert response.status_code == 201
        assert await sql.fetchval("SELECT 1 FROM ml_permits WHERE cooldown_until>now()")
        await until(api, response.json()["id"])
        assert (
            await sql.fetchval("SELECT retry_count FROM jobs WHERE job_type='OCR'") == 1
        )
        assert (await stats(mock))["calls"]["OCR"] == 2


async def test_new_upload_after_permit_cooldown(clients, worker, sql):
    api, mock = clients
    await mock.put("/_test/delays", json={"OCR": 6})
    with worker("ocr", OCR_WORKERS="1", OCR_TIMEOUT="1"):
        first = asyncio.create_task(upload(api))
        await wait_call(mock, "OCR")
        await mock.put("/_test/delays", json={"OCR": 0.05})
        assert (await first).status_code == 201
        async with asyncio.timeout(4):
            while await sql.fetchval(
                "SELECT 1 FROM ml_permits WHERE cooldown_until > now()"
            ):
                await asyncio.sleep(0.05)
        # The first remote call outlives both the client timeout and cooldown.
        assert (await stats(mock))["active_non_chat"] == 1
        assert (await upload(api, pdf(2))).status_code == 201
        metrics = await stats(mock)
        assert metrics["calls"] == {"OCR": 3}
        assert metrics["capacity_rejections"] == 0
