import asyncio
import math
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
from pydantic import JsonValue

from adalat.config import Settings
from adalat.db import log
from adalat.permits import ConcurrencyLimiter
from adalat.queue import DELETE, STAGES, Job, PostgreSQLJobQueue


def retry_after(value: str | None, now: datetime) -> float:
    if not value:
        return 0
    try:
        if value.strip().isdigit():
            return int(value)
        return max(0, (parsedate_to_datetime(value) - now).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0


class HTTPMLClient:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http

    async def call(self, job: Job, body: bytes, timeout: float) -> httpx.Response:
        path = f"/documents/{job.document_id}"
        headers = {"X-Attempt-Generation": str(job.generation)}
        async with asyncio.timeout(timeout):
            if job.job_type == DELETE:
                return await self.http.delete(path, headers=headers, timeout=timeout)
            suffix = {"OCR": "ocr", "INDEX": "index", "SUMMARIZE": "summary"}[
                job.job_type
            ]
            headers["Content-Type"] = (
                "application/pdf" if suffix == "ocr" else "application/json"
            )
            return await self.http.put(
                f"{path}/{suffix}", content=body, headers=headers, timeout=timeout
            )


class LimitedMLClient:
    """Hold a fixed-duration permit for one ML request."""

    def __init__(
        self,
        client: HTTPMLClient,
        limiter: ConcurrencyLimiter,
        queue: PostgreSQLJobQueue,
        settings: Settings,
    ):
        self.client = client
        self.limiter = limiter
        self.queue = queue
        self.s = settings

    async def call(self, job: Job, body: bytes = b"") -> httpx.Response | None:
        delay = random.uniform(self.s.contention_min, self.s.contention_max)
        permit = await self.limiter.acquire(job.job_type)
        if not permit:
            await self.queue.release_no_retry(job, delay, "Waiting for ML capacity")
            return None
        clean = True
        try:
            remaining = await self.queue.start(job)
            if remaining is None:
                return None
            limit = {"OCR": self.s.ocr_timeout, DELETE: self.s.delete_timeout}.get(
                job.job_type, self.s.background_timeout
            )
            if not await self.limiter.ready(permit, limit):
                await self.queue.release_no_retry(
                    job, delay, "Insufficient lease margin"
                )
                return None
            clean = False
            response = await self.client.call(job, body, min(limit, remaining))
            clean = True
            return response
        finally:
            await self.limiter.release(permit, clean=clean)


def validate_storage(value: JsonValue) -> None:
    """Reject values PostgreSQL cannot store as UTF-8 text or JSONB."""
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("NUL in ML result")
        value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_storage(key)
            validate_storage(item)
    elif isinstance(value, list):
        for item in value:
            validate_storage(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite ML result")


class RetryPolicy:
    def __init__(self, queue: PostgreSQLJobQueue, s: Settings):
        self.queue = queue
        self.s = s

    async def transient(self, job: Job, error: str):
        cap = {"OCR": self.s.ocr_cap, DELETE: self.s.delete_cap}.get(
            job.job_type, self.s.background_cap
        )
        delay = random.uniform(
            self.s.retry_base,
            min(cap, self.s.retry_base * 2 ** min(job.retry_count + 1, 30)),
        )
        log("ml_retry", job=job.id, error=error, delay=delay)
        await self.queue.retry(job, delay, error)

    async def resolve(self, job: Job, response: httpx.Response):
        code = response.status_code
        error = f"{job.job_type} ML service returned HTTP {code}"
        if code == 429:
            local = random.uniform(
                0, min(self.s.rate_cap, self.s.rate_base * 2 ** min(job.rate_count, 30))
            )
            delay = max(
                local,
                retry_after(response.headers.get("Retry-After"), datetime.now(UTC)),
            )
            await self.queue.retry(job, delay, error, counted=False, rate=True)
        elif job.job_type == DELETE and code in (200, 204, 404):
            await self.queue.complete(job, {})
        elif code >= 500 or (job.job_type == DELETE and code == 202):
            await self.transient(job, error)
        elif job.job_type == DELETE or not response.is_success:
            # A conflict alone cannot prove obsolescence. The queue checks the
            # generation, owner and deletion flag before failing a current job.
            await self.queue.fail(job, error)
        else:
            try:
                result = response.json()
                value = result[STAGES[job.job_type].column]
                if (
                    not isinstance(value, dict if job.job_type == "INDEX" else str)
                    or not value
                ):
                    raise ValueError
                validate_storage(value)
            except (KeyError, TypeError, ValueError, RecursionError):
                await self.transient(job, "Invalid ML response")
                return
            await self.queue.complete(job, result)
