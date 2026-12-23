import asyncio
import json
import logging
import random
from collections.abc import Awaitable, Callable
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from adalat.config import Settings


def log(event: str, **fields: object) -> None:
    logging.getLogger("adalat").info(
        json.dumps({"event": event, **fields}, default=str)
    )


class Database:
    def __init__(self, settings: Settings):
        self.engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=10,
            hide_parameters=True,
        )

    async def transaction[T](
        self, operation: Callable[[AsyncConnection], Awaitable[T]]
    ) -> T:
        """Only replay aborted transactions. Operations must be free of non-DB side effects."""
        for attempt in range(4):
            try:
                async with self.engine.begin() as connection:
                    return await operation(connection)
            except DBAPIError as exc:
                if (
                    getattr(exc.orig, "sqlstate", None) not in {"40001", "40P01"}
                    or attempt == 3
                ):
                    raise
                await asyncio.sleep(random.uniform(0.01, 0.05 * 2**attempt))
        raise AssertionError("unreachable")


async def notify(connection: AsyncConnection, document_id: UUID) -> None:
    await connection.execute(
        text("SELECT pg_notify('ocr_status', :payload)"), {"payload": str(document_id)}
    )
