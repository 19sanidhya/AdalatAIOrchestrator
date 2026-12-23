import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from adalat.chat import ChatClient, ChatService
from tests.test_pipeline import fault, stats, until, upload


async def test_chat_history_after_ml_failure(clients, worker):
    api, mock = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        path = f"sessions/{session}/messages"
        assert "event: done" in (await api.post(path, json={"question": "first"})).text
        second = await api.post(path, json={"question": "second"})
        assert "2 prior messages" in second.text and "event: done" in second.text
        await fault(mock, "CHAT", 503)
        failed = await api.post(path, json={"question": "third"})
        assert "ML_STREAM_FAILED" in failed.text and "event: done" not in failed.text
        retry = await api.post(path, json={"question": "fourth"})
        assert "5 prior messages" in retry.text and "event: done" in retry.text
        items = (await api.get(path)).json()["items"]
        assert [m["sequence_number"] for m in items] == list(range(1, 8))
        assert [m["role"] for m in items] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "user",
            "assistant",
        ]


async def test_message_on_unready_document(clients, sql):
    api, mock = clients
    doc = await sql.fetchval(
        "INSERT INTO documents(filename,size_bytes,page_count,content_hash) VALUES('a',1,1,'a') RETURNING id"
    )
    session = await sql.fetchval(
        "INSERT INTO sessions(document_id) VALUES($1) RETURNING id", doc
    )
    for id, code in [(session, 422), (uuid4(), 404)]:
        assert (
            await api.post(f"sessions/{id}/messages", json={"question": "Ready?"})
        ).status_code == code
    assert not await sql.fetchval("SELECT 1 FROM messages")
    assert not (await stats(mock))["calls"]


@pytest.mark.parametrize(
    ("delta", "end"),
    [
        ("", "data: {}\n\n"),
        ("   ", "data: {}\n\n"),
        ("partial", "data:"),
        ("partial", "data: {}\n"),
        ("partial", "data: nope\n\n"),
        ("partial", "data: []\n\n"),
    ],
)
async def test_empty_or_truncated_answer(db, sql, settings, delta, end):
    doc = await sql.fetchval(
        "INSERT INTO documents(filename,size_bytes,page_count,content_hash,status) VALUES('a',1,1,'a','COMPLETED') RETURNING id"
    )
    body = (
        "event: chunk\ndata: "
        + json.dumps({"delta": delta})
        + "\n\nevent: done\n"
        + end
    )

    def respond(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=body
        )

    async with httpx.AsyncClient(
        base_url="http://mock", transport=httpx.MockTransport(respond)
    ) as http:
        chat = ChatService(db, settings, ChatClient(http))
        session = await chat.create(doc)
        turn = await chat.begin(session["id"], "Question")
        events = [e async for e in chat.stream(turn)]
        rows = (await chat.history(session["id"], 20, None))["items"]
        assert "event: error" in events[-1] and [r["role"] for r in rows] == ["user"], (
            events,
            [r["content"] for r in rows],
        )


async def test_chat_save_failure_allows_next_turn(clients, worker, sql):
    api, _ = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        path = f"sessions/{session}/messages"
        await sql.execute(
            "ALTER TABLE messages ADD CONSTRAINT review_fail_assistant CHECK (role <> 'assistant')"
        )
        try:
            failed = await api.post(path, json={"question": "first"})
            assert "SAVE_FAILED" in failed.text and "event: done" not in failed.text
            assert [m["role"] for m in (await api.get(path)).json()["items"]] == [
                "user"
            ]
        finally:
            await sql.execute(
                "ALTER TABLE messages DROP CONSTRAINT review_fail_assistant"
            )
        assert "event: done" in (await api.post(path, json={"question": "second"})).text


async def test_expired_turn_cannot_overwrite_replacement(clients, worker, sql):
    api, mock = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        path = f"sessions/{session}/messages"
        await mock.put("/_test/delays", json={"CHAT": 0.3})
        async with api.stream("POST", path, json={"question": "old"}) as first:
            lines = first.aiter_lines()
            assert await anext(lines) == "event: chunk"
            await sql.execute(
                "UPDATE sessions SET active_turn_expires_at=now()-interval '1 second'"
            )
            second = await api.post(path, json={"question": "new"})
            assert "event: done" in second.text
            remaining = "".join([line async for line in lines])
            assert "TURN_EXPIRED" in remaining and "event: done" not in remaining
        messages = (await api.get(path)).json()["items"]
        assert [m["role"] for m in messages] == ["user", "user", "assistant"]
        assert messages[-1]["content"].endswith("new")


async def test_concurrent_sessions_and_history_limit(clients, worker, sql, settings):
    api, mock = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        first, second = await asyncio.gather(
            *(api.post("sessions", json={"document_id": doc}) for _ in range(2))
        )
        one, two = [f"sessions/{r.json()['id']}/messages" for r in (first, second)]
        await sql.execute(
            """INSERT INTO messages(session_id, role, content, sequence_number)
            SELECT $1, CASE WHEN n%2=1 THEN 'user' ELSE 'assistant' END, 'past '||n, n
            FROM generate_series(1,$2::int) n""",
            first.json()["id"],
            settings.context_messages + 2,
        )
        await mock.put("/_test/delays", json={"CHAT": 0.3})
        async with api.stream("POST", one, json={"question": "first"}) as stream:
            lines = stream.aiter_lines()
            assert await anext(lines) == "event: chunk"
            async with api.stream("POST", two, json={"question": "second"}) as other:
                assert (
                    await sql.fetchval(
                        "SELECT count(*) FROM sessions WHERE active_turn_token IS NOT NULL"
                    )
                    == 2
                )
                assert "0 prior messages" in (await other.aread()).decode()
            assert f"{settings.context_messages} prior messages" in "".join(
                [line async for line in lines]
            )
        for path, question in [(one, "first"), (two, "second")]:
            items = (await api.get(path)).json()["items"]
            assert items[-2]["content"] == question and items[-1]["content"].endswith(
                question
            )


async def test_chat_timeout_releases_turn(clients, worker, sql):
    api, mock = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        path = f"sessions/{session}/messages"
        await mock.put("/_test/delays", json={"CHAT": 3})
        failed = await api.post(path, json={"question": "slow"})
        assert "event: chunk" in failed.text and "ML_STREAM_FAILED" in failed.text
        assert "event: done" not in failed.text
        assert await sql.fetchval("SELECT active_turn_token FROM sessions") is None
        assert [m["content"] for m in (await api.get(path)).json()["items"]] == ["slow"]
        await mock.put("/_test/delays", json={"CHAT": 0})
        assert "event: done" in (await api.post(path, json={"question": "retry"})).text


async def test_delete_between_history_pages(clients, worker):
    api, _ = clients
    with worker():
        doc = (await upload(api)).json()["id"]
        await until(api, doc)
        session = (await api.post("sessions", json={"document_id": doc})).json()["id"]
        path = f"sessions/{session}/messages"
        assert "event: done" in (await api.post(path, json={"question": "Hello"})).text
        cursor = (await api.get(path, params={"limit": 1})).json()["next_cursor"]
        assert cursor
        assert (await api.delete(f"documents/{doc}")).status_code == 202
        assert (await api.get(path, params={"cursor": cursor})).status_code == 404


async def test_multiline_sse_and_keepalives(db, sql, settings):
    doc = await sql.fetchval("""INSERT INTO documents(filename,size_bytes,page_count,content_hash,status)
        VALUES('a',1,1,'a','COMPLETED') RETURNING id""")
    body = (
        ': keepalive\r\n\r\nevent: chunk\r\ndata: {\r\ndata: "delta": "Hello "}\r\n\r\n'
        'event: chunk\ndata: {"delta":"world"}\n\nevent: done\ndata: {}\n\n'
    )
    async with httpx.AsyncClient(
        base_url="http://mock",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        ),
    ) as http:
        chat = ChatService(db, settings, ChatClient(http))
        session = await chat.create(doc)
        turn = await chat.begin(session["id"], "Question")
        events = [e async for e in chat.stream(turn)]
        assert events[-1].startswith("event: done")
        assert (await chat.history(session["id"], 20, None))["items"][-1][
            "content"
        ] == "Hello world"
