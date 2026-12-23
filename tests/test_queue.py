import asyncio

from adalat.permits import ConcurrencyLimiter


async def test_atomic_partition_and_token_fencing(db, settings):
    limiter = ConcurrencyLimiter(db, settings)
    leases = await asyncio.gather(*(limiter.acquire("OCR") for _ in range(15)))
    assert {p.slot_id for p in leases if p} == {0, 1, 5, 6, 7, 8, 9}
    assert sum(bool(p) for p in leases) == 7
    assert (await limiter.acquire("INDEX")).slot_id == 2
    first = next(p for p in leases if p and p.slot_id == 0)
    await limiter.release(first, clean=True)
    new = await limiter.acquire("OCR")
    assert new.slot_epoch > first.slot_epoch
    await limiter.release(first, clean=True)
    assert await limiter.acquire("OCR") is None
    await limiter.release(new, clean=False)
    assert await limiter.acquire("OCR") is None


async def test_one_claim_and_no_stale_completion(db, settings, sql):
    from adalat.queue import PostgreSQLJobQueue

    queue = PostgreSQLJobQueue(db, settings)
    doc = await sql.fetchval(
        "INSERT INTO documents(filename,size_bytes,page_count,content_hash) VALUES('a',1,1,'hash') RETURNING id"
    )
    async with db.engine.begin() as c:
        await queue.enqueue(c, doc, "OCR")
    claims = await asyncio.gather(queue.claim("OCR"), queue.claim("OCR"))
    assert sum(bool(j) for j in claims) == 1
    old = next(j for j in claims if j)
    await sql.execute("UPDATE jobs SET last_heartbeat_at=now()-interval '5 seconds'")
    new = await queue.claim("OCR")
    assert new.retry_count == 1 and new.claim_token != old.claim_token
    assert not await queue.heartbeat(old)
    await queue.start(new)
    await queue.complete(old, {"ocr_text": "stale"})
    assert await sql.fetchval("SELECT ocr_text FROM documents") is None
    await queue.complete(new, {"ocr_text": "fresh"})
    assert await sql.fetchval("SELECT ocr_text FROM documents") == "fresh"
    assert await sql.fetchval("SELECT count(*) FROM jobs WHERE job_type='INDEX'") == 1


async def test_orphans_and_stuck_uploads(db, sql, settings):
    import os
    from uuid import uuid4

    from adalat.recovery import sweep
    from adalat.storage import LocalFileStorage

    storage = LocalFileStorage(settings.storage_dir)
    old, fresh, retained = [f"{uuid4()}.pdf" for _ in range(3)]
    for key in (old, fresh, retained):
        await storage.save(key, b"data")
        if key != fresh:
            os.utime(settings.storage_dir / key, (1, 1))
    await sql.execute(
        """INSERT INTO documents(filename,size_bytes,page_count,content_hash,storage_key,updated_at)
        VALUES ('a',1,1,'a',NULL,now()-interval '10 seconds'),('b',1,1,'b',$1,now())""",
        retained,
    )
    await sweep(db, storage, settings)
    assert not (settings.storage_dir / old).exists()
    assert await storage.read(retained) == await storage.read(fresh) == b"data"
    assert (
        await sql.fetchval("SELECT status FROM documents WHERE filename='a'")
        == "UPLOAD_FAILED"
    )


async def test_storage_failure_leaves_queryable_error(db, settings, sql):
    import pytest
    from fastapi import HTTPException

    from adalat.documents import Documents
    from adalat.notifications import Notifications
    from adalat.storage import LocalFileStorage
    from adalat.uploads import validate
    from tests.test_pipeline import pdf

    invalid_root = settings.storage_dir / "file"
    invalid_root.touch()
    docs = Documents(
        db,
        settings,
        LocalFileStorage(invalid_root),
        Notifications(settings.database_url),
    )
    with pytest.raises(HTTPException) as exc:
        await docs.register(validate("case.pdf", pdf()))
    assert exc.value.status_code == 500
    saved = await docs.get(exc.value.detail["document_id"])
    assert saved["status"] == "UPLOAD_FAILED" and saved["error"]
    assert not await sql.fetchval("SELECT 1 FROM jobs")
