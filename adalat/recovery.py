from datetime import timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from adalat.config import Settings
from adalat.db import Database, notify
from adalat.storage import FileStorage, discard


async def sweep(db: Database, storage: FileStorage, s: Settings):
    async def stuck(c: AsyncConnection):
        ids = await c.scalars(
            text("""
            UPDATE documents d SET status='UPLOAD_FAILED',error='Upload registration interrupted',updated_at=now()
            WHERE status='UPLOADING' AND storage_key IS NULL AND NOT is_deleting
            AND updated_at<now()-CAST(:age AS interval)
            AND NOT EXISTS(SELECT 1 FROM jobs j WHERE j.document_id=d.id AND job_type='OCR')
            RETURNING id
        """),
            {"age": timedelta(seconds=s.stuck_after)},
        )
        for id in ids:
            await notify(c, id)

    await db.transaction(stuck)
    keys = await storage.old_keys(s.orphan_grace)
    if keys:
        async with db.engine.connect() as c:
            retained = set(
                await c.scalars(
                    text(
                        "SELECT storage_key FROM documents WHERE storage_key=ANY(CAST(:keys AS text[]))"
                    ),
                    {"keys": keys},
                )
            )
        for key in set(keys) - retained:
            await discard(storage, key)
