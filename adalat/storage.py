import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Protocol


class FileStorage(Protocol):
    async def save(self, key: str, data: bytes) -> None: ...
    async def read(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> None: ...
    async def old_keys(self, grace: float) -> list[str]: ...


class LocalFileStorage:
    def __init__(self, root: Path):
        self.root = root

    async def save(self, key: str, data: bytes):
        def write():
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / key).open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())

        await asyncio.to_thread(write)

    async def read(self, key: str) -> bytes:
        return await asyncio.to_thread((self.root / key).read_bytes)

    async def delete(self, key: str):
        await asyncio.to_thread((self.root / key).unlink, missing_ok=True)

    async def old_keys(self, grace: float) -> list[str]:
        def scan():
            cutoff = time.time() - grace
            keys = []
            for path in self.root.glob("????????-????-????-????-????????????.pdf"):
                try:
                    if path.stat().st_mtime < cutoff:
                        keys.append(path.name)
                except FileNotFoundError:
                    continue
            return keys

        return await asyncio.to_thread(scan)


async def discard(storage: FileStorage, key: str | None):
    if key:
        try:
            await storage.delete(key)
        except OSError:
            logging.getLogger(__name__).exception("Orphan sweep will retry PDF cleanup")
