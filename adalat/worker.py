import argparse
import asyncio
import json
import logging
import signal
from collections.abc import Awaitable, Callable

import httpx
from sqlalchemy import text

from adalat.config import Settings
from adalat.db import Database, log
from adalat.ml import HTTPMLClient, LimitedMLClient, RetryPolicy
from adalat.permits import ConcurrencyLimiter
from adalat.queue import Job, Pool, PostgreSQLJobQueue
from adalat.recovery import sweep
from adalat.storage import LocalFileStorage

type JobHandler = Callable[[Job, LimitedMLClient], Awaitable[httpx.Response | None]]


class Worker:
    def __init__(self, s: Settings, db: Database, client: HTTPMLClient):
        self.s = s
        self.db = db
        self.client = client
        self.storage = LocalFileStorage(s.storage_dir)
        self.queue = PostgreSQLJobQueue(db, s, self.storage)
        self.limiter = ConcurrencyLimiter(db, s)
        self.policy = RetryPolicy(self.queue, s)
        self.handlers: dict[str, JobHandler] = {
            "OCR": self.ocr,
            "INDEX": self.index,
            "SUMMARIZE": self.summarize,
            "DELETE_DOCUMENT": self.delete,
        }

    async def ocr(self, job: Job, ml: LimitedMLClient):
        if not job.storage_key:
            raise FileNotFoundError
        return await ml.call(job, await self.storage.read(job.storage_key))

    async def index(self, job: Job, ml: LimitedMLClient):
        return await self.process_text(job, ml, include_index=False)

    async def summarize(self, job: Job, ml: LimitedMLClient):
        return await self.process_text(job, ml, include_index=True)

    async def process_text(self, job: Job, ml: LimitedMLClient, *, include_index: bool):
        async with self.db.engine.connect() as c:
            row = (
                (
                    await c.execute(
                        text("""SELECT ocr_text,index_metadata FROM documents
                WHERE id=:doc AND NOT is_deleting AND attempt_generation=:gen"""),
                        {"doc": job.document_id, "gen": job.generation},
                    )
                )
                .mappings()
                .first()
            )
        if not row:
            await self.queue.fail(job, "Document unavailable for processing")
            return None
        payload = dict(row) if include_index else {"ocr_text": row["ocr_text"]}
        return await ml.call(job, json.dumps(payload).encode())

    async def delete(self, job: Job, ml: LimitedMLClient):
        if not await self.queue.cleanup_ready(job):
            await self.queue.release_no_retry(
                job, self.s.delete_wait, "Waiting for active jobs"
            )
            return None
        if job.storage_key:
            await self.storage.delete(job.storage_key)
        return await ml.call(job)

    async def watch(self, job: Job):
        while True:
            await asyncio.sleep(self.s.heartbeat)
            if not await self.queue.heartbeat(job):
                return

    async def execute(self, job: Job):
        log(
            "claimed",
            job=job.id,
            document=job.document_id,
            stage=job.job_type,
            retries=job.retry_count,
        )
        # Deletion has a per-attempt timeout but no overall stage deadline.
        budget = (
            asyncio.timeout_at(job.deadline)
            if job.deadline is not None
            else asyncio.timeout(self.s.delete_timeout)
        )
        try:
            async with budget:
                await self._run_attempt(job)
        except TimeoutError:
            if not budget.expired():
                raise
            if job.deadline is None:
                await self.policy.transient(job, "Deletion attempt timed out")
            else:
                await self.queue.fail(job, "Stage deadline expired")

    async def _run_attempt(self, job: Job):
        ml = LimitedMLClient(self.client, self.limiter, self.queue, self.s)
        work = asyncio.create_task(self.handlers[job.job_type](job, ml))
        heartbeat = asyncio.create_task(self.watch(job))
        try:
            done, _ = await asyncio.wait(
                (work, heartbeat), return_when=asyncio.FIRST_COMPLETED
            )
            if heartbeat in done:
                heartbeat.result()
                log("ownership_lost", job=job.id)
                return
            response = work.result()
        except (TimeoutError, httpx.TimeoutException):
            await self.policy.transient(job, "ML request timed out")
        except httpx.TransportError:
            await self.policy.transient(job, "ML connection interrupted")
        except OSError:
            await self.policy.transient(job, "PDF storage unavailable")
        else:
            if response is not None:
                await self.policy.resolve(job, response)
        finally:
            for task in (heartbeat, work):
                if not task.done():
                    task.cancel()
            await asyncio.gather(heartbeat, work, return_exceptions=True)

    async def poll(self, pool: Pool):
        while True:
            try:
                job = await self.queue.claim(pool)
                if job:
                    await self.execute(job)
                    continue
            except Exception:
                logging.getLogger(__name__).exception(
                    "Worker attempt interrupted, unacknowledged jobs remain reclaimable"
                )
            await asyncio.sleep(self.s.poll)

    async def recover_uploads(self):
        while True:
            try:
                await sweep(self.db, self.storage, self.s)
            except Exception:
                logging.getLogger(__name__).exception("Upload recovery failed")
            await asyncio.sleep(self.s.sweep_interval)

    async def maintain(self):
        while True:
            try:
                await self.limiter.expire()
            except Exception:
                logging.getLogger(__name__).exception("Permit sweep failed")
            await asyncio.sleep(min(self.s.heartbeat, self.s.poll))


async def run(pool: str):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = Settings()
    db = Database(s)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    async with httpx.AsyncClient(base_url=s.ml_url) as http:
        worker = Worker(s, db, HTTPMLClient(http))
        tasks = [
            asyncio.create_task(worker.maintain()),
            asyncio.create_task(worker.recover_uploads()),
        ]
        if pool != "background":
            tasks.extend(
                asyncio.create_task(worker.poll("OCR")) for _ in range(s.ocr_workers)
            )
        if pool != "ocr":
            tasks.extend(
                asyncio.create_task(worker.poll("background"))
                for _ in range(s.background_workers)
            )
        await stop.wait()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    await db.engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=("all", "ocr", "background"), default="all")
    asyncio.run(run(parser.parse_args().pool))
