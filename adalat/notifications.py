import asyncio
import logging
from collections import defaultdict
from contextlib import contextmanager
from uuid import UUID

import asyncpg


class Notifications:
    """A single LISTEN connection per API process, shared by all waiting requests."""

    def __init__(self, url: str):
        self.dsn = url.replace("+asyncpg", "")
        self.waiters: dict[str, set[asyncio.Event]] = defaultdict(set)

    @contextmanager
    def subscribe(self, document_id: UUID):
        key = str(document_id)
        event = asyncio.Event()
        self.waiters[key].add(event)
        try:
            yield event
        finally:
            self.waiters[key].remove(event)
            if not self.waiters[key]:
                del self.waiters[key]

    def wake(self, connection, pid, channel, key):
        for event in self.waiters.get(key, ()):
            event.set()

    async def listen(self):
        while True:
            try:
                connection = await asyncpg.connect(self.dsn)
                try:
                    closed = asyncio.Event()
                    connection.add_termination_listener(
                        lambda _, closed=closed: closed.set()
                    )
                    await connection.add_listener("ocr_status", self.wake)
                    await closed.wait()
                finally:
                    await connection.close(timeout=2)
            except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
                logging.getLogger(__name__).exception(
                    "LISTEN unavailable, polling continues"
                )
            await asyncio.sleep(1)
