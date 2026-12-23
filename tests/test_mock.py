import asyncio
from uuid import uuid4

import httpx
import pytest

from mock_ml.api import create_app
from tests.test_pipeline import stats


def headers(generation=1):
    return {"X-Attempt-Generation": str(generation)}


@pytest.fixture
async def mock():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://mock"
    ) as client:
        yield client


async def test_ten_shared_requests_reject_excess_but_allow_chat(mock):
    # Keep the requests open until the capacity checks finish, without relying on
    # the duration of simulated ML work.
    release = asyncio.Event()

    async def body():
        await release.wait()
        yield b"input"

    await mock.put(
        "/_test/delays", json={"OCR": 0, "INDEX": 0, "SUMMARIZE": 0, "CHAT": 0}
    )
    doc = f"/documents/{uuid4()}"
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        pending = [
            group.create_task(
                mock.put(
                    f"/documents/{uuid4()}/{stage}", headers=headers(), content=body()
                )
            )
            for stage in ["ocr", "index", "summary"] * 3 + ["ocr"]
        ]
        while (await stats(mock))["active_non_chat"] < 10:
            await asyncio.sleep(0.01)
        await mock.delete("/_test/stats")
        for response in (
            await mock.put(doc + "/ocr", headers=headers()),
            await mock.delete(doc),
        ):
            assert response.status_code == 429
            assert response.headers["Retry-After"] == "1"
        chat = await mock.post(
            doc + "/chat", json={"question": "Ready?", "history": []}
        )
        assert chat.status_code == 200 and "event: done" in chat.text
        metrics = await stats(mock)
        assert metrics["active_non_chat"] == metrics["peak_concurrent_non_chat"] == 10
        assert metrics["capacity_rejections"] == 2
        release.set()

    assert all(task.result().status_code == 200 for task in pending)
    assert (await stats(mock))["active_non_chat"] == 0
    assert (await mock.put(doc + "/ocr", headers=headers())).status_code == 200
    assert (await mock.delete(doc)).status_code == 204


async def test_failure_and_cancellation_release_capacity(mock):
    path = f"/documents/{uuid4()}/ocr"
    await mock.post("/_test/faults", json={"stage": "OCR", "status_code": 503})
    assert (await mock.put(path, headers=headers())).status_code == 503
    assert (await stats(mock))["active_non_chat"] == 0

    await mock.put("/_test/delays", json={"OCR": 30})
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        task = group.create_task(mock.put(path, headers=headers()))
        while (await stats(mock))["active_non_chat"] == 0:
            await asyncio.sleep(0.01)
        task.cancel()
    assert task.cancelled()
    assert (await stats(mock))["active_non_chat"] == 0


async def test_overlap_and_late_commit(mock):
    path = f"/documents/{uuid4()}"
    first = asyncio.create_task(
        mock.put(path + "/ocr", content=b"pdf", headers=headers())
    )
    await asyncio.sleep(0.02)
    assert (await mock.get("/_test/stats")).json()["active_non_chat"] == 1
    assert (await mock.delete(path)).status_code in (204, 404)
    assert (await first).status_code == 410
    assert (await mock.put(path + "/index", headers=headers())).status_code == 410


async def test_generation_checked_at_acceptance_and_commit(mock):
    path = f"/documents/{uuid4()}/ocr"
    old = asyncio.create_task(mock.put(path, content=b"old", headers=headers()))
    await asyncio.sleep(0.03)
    await mock.put("/_test/delays", json={"OCR": 0})
    assert (await mock.put(path, content=b"new", headers=headers(2))).status_code == 200
    assert (await old).status_code == 409
    assert (await mock.put(path, content=b"old", headers=headers())).status_code == 409
    assert (await mock.put(path, headers=headers(2))).status_code == 200


async def test_index_reuses_first_result(mock):
    path = f"/documents/{uuid4()}/index"
    first, second = await asyncio.gather(
        mock.put(path, content=b"first", headers=headers()),
        mock.put(path, content=b"second", headers=headers()),
    )
    assert first.status_code == second.status_code == 200, first.text
    assert first.json() == second.json()
    assert first.json()["index_metadata"]["index_id"] == path.split("/")[2]
