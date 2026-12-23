"""PostgreSQL queue. Each state change and its job acknowledgement share a commit."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from itertools import cycle
from typing import Literal
from uuid import UUID

from sqlalchemy import Row, text
from sqlalchemy.ext.asyncio import AsyncConnection

from adalat.config import Settings
from adalat.db import Database, notify
from adalat.storage import FileStorage, LocalFileStorage, discard

type Stage = Literal["OCR", "INDEX", "SUMMARIZE", "DELETE_DOCUMENT"]
type Pool = Literal["OCR", "background"]
type Result = dict[str, str | dict]
DELETE = "DELETE_DOCUMENT"


@dataclass(frozen=True)
class Transition:
    initial: str
    active: str
    success: str
    failure: str
    column: str
    following: Stage | None


STAGES = {
    "OCR": Transition(
        "UPLOADING",
        "OCR_IN_PROGRESS",
        "OCR_COMPLETED",
        "OCR_FAILED",
        "ocr_text",
        "INDEX",
    ),
    "INDEX": Transition(
        "OCR_COMPLETED",
        "INDEXING_IN_PROGRESS",
        "INDEXING_COMPLETED",
        "INDEXING_FAILED",
        "index_metadata",
        "SUMMARIZE",
    ),
    "SUMMARIZE": Transition(
        "INDEXING_COMPLETED",
        "SUMMARIZING",
        "COMPLETED",
        "SUMMARY_FAILED",
        "summary",
        None,
    ),
}


@dataclass(frozen=True)
class Job:
    id: UUID
    document_id: UUID
    job_type: Stage
    claim_token: UUID
    retry_count: int
    max_retries: int
    rate_count: int
    generation: int
    storage_key: str | None
    deadline: float | None  # Local event-loop time, derived from PostgreSQL at claim.


@dataclass(frozen=True)
class _Finalized:
    """A claim handled a terminal job. Clean up its file after commit."""

    storage_key: str | None = None


DUE = """((status='PENDING' AND (available_at<=clock_timestamp() OR deadline_at<=clock_timestamp()))
        OR (status='IN_PROGRESS' AND (deadline_at<=clock_timestamp()
            OR last_heartbeat_at<=clock_timestamp()-CAST(:reclaim AS interval))))"""


async def cancel_pending(c: AsyncConnection, doc: UUID):
    await c.execute(
        text("""UPDATE jobs SET status='CANCELLED', updated_at=now()
        WHERE document_id=:doc AND job_type!='DELETE_DOCUMENT' AND status='PENDING'"""),
        {"doc": doc},
    )


async def finish(c: AsyncConnection, id: UUID, status: str, error: str | None = None):
    await c.execute(
        text("""UPDATE jobs SET status=:status,claim_token=NULL,
        updated_at=now(), last_error=:error WHERE id=:id"""),
        {"id": id, "status": status, "error": error},
    )


async def fail_stage(
    c: AsyncConnection, row: Row, error: str, storage_key: str | None
) -> str | None:
    await finish(c, row.id, "FAILED", error)
    if row.job_type == DELETE:
        return None
    stage = STAGES[row.job_type]
    updated = await c.scalar(
        text("""
        UPDATE documents SET status=:failure,error=:error,updated_at=now(),
            storage_key=CASE WHEN :ocr THEN NULL ELSE storage_key END
        WHERE id=:doc AND NOT is_deleting AND status IN (:initial,:active)
        RETURNING id
    """),
        {
            "failure": stage.failure,
            "error": error,
            "ocr": row.job_type == "OCR",
            "doc": row.document_id,
            "initial": stage.initial,
            "active": stage.active,
        },
    )
    if not updated:
        raise RuntimeError("Invalid failure transition")
    if row.job_type == "OCR":
        await notify(c, row.document_id)
        return storage_key


class PostgreSQLJobQueue:
    def __init__(
        self, db: Database, settings: Settings, storage: FileStorage | None = None
    ):
        self.db = db
        self.s = settings
        self.storage = storage or LocalFileStorage(settings.storage_dir)
        self.rotation = cycle(
            (DELETE, "SUMMARIZE", DELETE, "INDEX", "SUMMARIZE", DELETE)
        )

    async def enqueue(self, c: AsyncConnection, doc: UUID, stage: Stage):
        ttl = self.s.ocr_deadline if stage == "OCR" else self.s.background_deadline
        await c.execute(
            text("""INSERT INTO jobs(document_id,job_type,max_retries,deadline_at)
            VALUES (:doc,:stage,:budget,clock_timestamp()+CAST(:ttl AS interval))"""),
            {
                "doc": doc,
                "stage": stage,
                "budget": self.s.delete_retries if stage == DELETE else self.s.retries,
                "ttl": None if stage == DELETE else timedelta(seconds=ttl),
            },
        )

    async def claim(self, pool: Pool) -> Job | None:
        params = {
            "ocr": pool == "OCR",
            "prefer": "OCR" if pool == "OCR" else next(self.rotation),
            "reclaim": timedelta(seconds=self.s.reclaim),
            "age": timedelta(seconds=self.s.age_boost),
        }

        async def take(c: AsyncConnection) -> Job | _Finalized | None:
            # Candidate join locks only the parent. Recheck the child under its own lock.
            candidate = (
                await c.execute(
                    text(f"""
                SELECT j.id,d.storage_key,d.attempt_generation,d.is_deleting
                FROM (SELECT * FROM jobs WHERE {DUE} AND (job_type='OCR')=:ocr) j
                JOIN documents d ON d.id=j.document_id
                ORDER BY (j.created_at<=now()-CAST(:age AS interval)) DESC,
                    CASE WHEN j.created_at<=now()-CAST(:age AS interval) THEN j.created_at END,
                    (j.job_type=:prefer) DESC,
                    CASE j.job_type WHEN 'DELETE_DOCUMENT' THEN 0 WHEN 'SUMMARIZE' THEN 1 ELSE 2 END,
                    j.created_at,j.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED
            """),
                    params,
                )
            ).first()
            if not candidate:
                return None
            row = (
                await c.execute(
                    text(f"""
                SELECT *, deadline_at-clock_timestamp() AS remaining
                FROM jobs WHERE id=:id AND {DUE} FOR UPDATE SKIP LOCKED
            """),
                    dict(params, id=candidate.id),
                )
            ).first()
            if not row:
                return None
            if candidate.is_deleting and row.job_type != DELETE:
                await finish(c, row.id, "CANCELLED")
                return _Finalized()
            reclaim = row.status == "IN_PROGRESS"
            expired = row.remaining is not None and row.remaining <= timedelta(0)
            if expired or (reclaim and row.retry_count >= row.max_retries):
                reason = (
                    "Stage deadline expired"
                    if expired
                    else "Worker recovery budget exhausted"
                )
                key = await fail_stage(c, row, reason, candidate.storage_key)
                return _Finalized(key)
            deadline = None
            if row.remaining is not None:
                deadline = (
                    asyncio.get_running_loop().time() + row.remaining.total_seconds()
                )
            count = row.retry_count + int(reclaim)
            token = await c.scalar(
                text("""
                UPDATE jobs SET claim_token=gen_random_uuid(),status='IN_PROGRESS',
                    last_heartbeat_at=clock_timestamp(),retry_count=:count,updated_at=now()
                WHERE id=:id RETURNING claim_token
            """),
                {"count": count, "id": row.id},
            )
            return Job(
                row.id,
                row.document_id,
                row.job_type,
                token,
                count,
                row.max_retries,
                row.rate_count,
                candidate.attempt_generation,
                candidate.storage_key,
                deadline,
            )

        # Commit each terminal transition before looking for more work. Only
        # return None to the poller when there is no claimable job.
        while True:
            result = await self.db.transaction(take)
            if not isinstance(result, _Finalized):
                return result
            await discard(self.storage, result.storage_key)

    async def heartbeat(self, job: Job) -> bool:
        async def beat(c: AsyncConnection):
            return bool(
                await c.scalar(
                    text("""UPDATE jobs SET last_heartbeat_at=clock_timestamp(),updated_at=now()
                WHERE id=:id AND status='IN_PROGRESS' AND claim_token=:token
                AND (deadline_at IS NULL OR deadline_at>clock_timestamp()) RETURNING true"""),
                    {"id": job.id, "token": job.claim_token},
                )
            )

        return await self.db.transaction(beat)

    async def _owned[T](
        self,
        job: Job,
        operation: Callable[
            [AsyncConnection, Row, Row], Awaitable[tuple[T, str | None]]
        ],
        delay: float = 0,
    ) -> T | None:
        """Run a fenced transition. The optional returned file key is discarded after commit."""

        async def apply(c: AsyncConnection):
            doc = (
                await c.execute(
                    text("""SELECT is_deleting,attempt_generation,status,storage_key
                FROM documents WHERE id=:id FOR UPDATE"""),
                    {"id": job.document_id},
                )
            ).first()
            if not doc or doc.attempt_generation != job.generation:
                return None, None
            row = (
                await c.execute(
                    text("""SELECT *,
                extract(epoch FROM deadline_at-clock_timestamp()) AS remaining
                FROM jobs WHERE id=:id AND document_id=:doc AND job_type=:stage
                AND claim_token=:token AND status='IN_PROGRESS' FOR UPDATE"""),
                    {
                        "id": job.id,
                        "token": job.claim_token,
                        "doc": job.document_id,
                        "stage": job.job_type,
                    },
                )
            ).first()
            if not row:
                return None, None
            if doc.is_deleting != (job.job_type == DELETE):
                await finish(c, job.id, "CANCELLED")
                return None, None
            if row.remaining is not None and row.remaining <= delay:
                return None, await fail_stage(
                    c, row, "Stage deadline expired", doc.storage_key
                )
            return await operation(c, doc, row)

        result, key = await self.db.transaction(apply)
        await discard(self.storage, key)
        return result

    async def start(self, job: Job) -> float | None:
        async def begin(c, doc, row):
            if job.job_type == DELETE:
                return self.s.delete_timeout, None
            stage = STAGES[job.job_type]
            if doc.status not in (stage.initial, stage.active):
                raise RuntimeError("Invalid start transition")
            await c.execute(
                text(
                    "UPDATE documents SET status=:active,updated_at=now() WHERE id=:id"
                ),
                {"active": stage.active, "id": job.document_id},
            )
            return float(row.remaining), None

        return await self._owned(job, begin)

    async def complete(self, job: Job, result: Result):
        async def save(c, doc, row):
            if job.job_type == DELETE:
                await c.execute(
                    text("DELETE FROM documents WHERE id=:id"), {"id": job.document_id}
                )
            else:
                stage = STAGES[job.job_type]
                if doc.status != stage.active:
                    raise RuntimeError("Invalid completion transition")
                value = result[stage.column]
                if job.job_type == "INDEX":
                    value = json.dumps(value)
                # Column is selected exclusively from the fixed STAGES mapping.
                await c.execute(
                    text(f"""UPDATE documents SET {stage.column}=:value,status=:status,
                    updated_at=now(),error=NULL WHERE id=:doc"""),
                    {"value": value, "status": stage.success, "doc": job.document_id},
                )
                await finish(c, job.id, "COMPLETED")
                if stage.following:
                    await self.enqueue(c, job.document_id, stage.following)
                if job.job_type == "OCR":
                    await notify(c, job.document_id)
            return None, None

        await self._owned(job, save)

    async def fail(self, job: Job, error: str):
        async def failed(c, doc, row):
            return None, await fail_stage(c, row, error, doc.storage_key)

        await self._owned(job, failed)

    async def retry(
        self,
        job: Job,
        delay: float,
        error: str,
        *,
        counted: bool = True,
        rate: bool = False,
    ):
        async def reschedule(c, doc, row):
            if counted and row.retry_count >= row.max_retries:
                return None, await fail_stage(c, row, error, doc.storage_key)
            await c.execute(
                text("""UPDATE jobs SET status='PENDING',claim_token=NULL,
                available_at=clock_timestamp()+:delay,retry_count=retry_count+:increment,
                rate_count=CASE WHEN :rate THEN rate_count+1 WHEN :counted THEN 0 ELSE rate_count END,
                last_error=:error,updated_at=now() WHERE id=:id"""),
                {
                    "id": job.id,
                    "delay": timedelta(seconds=delay),
                    "increment": int(counted),
                    "rate": rate,
                    "counted": counted,
                    "error": error,
                },
            )
            return None, None

        await self._owned(job, reschedule, delay)

    async def release_no_retry(self, job: Job, delay: float, reason: str):
        await self.retry(job, delay, reason, counted=False)

    async def cleanup_ready(self, job: Job) -> bool:
        async def inspect(c, doc, row):
            await cancel_pending(c, job.document_id)
            jobs = (
                await c.execute(
                    text("""SELECT id,last_heartbeat_at>clock_timestamp()-CAST(:age AS interval) AS live
                FROM jobs WHERE document_id=:doc AND job_type!='DELETE_DOCUMENT' AND status='IN_PROGRESS'
                FOR UPDATE"""),
                    {"doc": job.document_id, "age": timedelta(seconds=self.s.reclaim)},
                )
            ).all()
            for other in jobs:
                if not other.live:
                    await finish(c, other.id, "CANCELLED")
            return not any(other.live for other in jobs), None

        return bool(await self._owned(job, inspect))
