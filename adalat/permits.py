from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from adalat.config import Settings
from adalat.db import Database


@dataclass(frozen=True)
class Permit:
    slot_id: int
    slot_epoch: int
    owner_token: UUID


class ConcurrencyLimiter:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.ttl = timedelta(seconds=settings.lease)
        self.cooldown = timedelta(seconds=settings.cooldown)
        self.margin = settings.margin

    async def expire(self):
        # A dead process cannot quarantine its own slot.
        async def sweep(c: AsyncConnection):
            await c.execute(
                text("""
                UPDATE ml_permits SET owner_token=NULL,job_type=NULL,
                    cooldown_until=clock_timestamp()+:cooldown
                WHERE owner_token IS NOT NULL AND expires_at<=clock_timestamp()
            """),
                {"cooldown": self.cooldown},
            )

        await self.db.transaction(sweep)

    async def acquire(self, stage: str) -> Permit | None:
        async def take(c: AsyncConnection):
            result = await c.execute(
                text("""
            WITH candidate AS (
                SELECT slot_id FROM ml_permits WHERE owner_token IS NULL
                AND (cooldown_until IS NULL OR cooldown_until<=now())
                AND (slot_id>=5 OR slot_id BETWEEN :lo AND :hi)
                ORDER BY (slot_id>=5),slot_id LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            UPDATE ml_permits p SET slot_epoch=slot_epoch+1, owner_token=gen_random_uuid(),
                job_type=:stage, acquired_at=now(), expires_at=now()+:ttl, cooldown_until=NULL
            FROM candidate WHERE p.slot_id=candidate.slot_id
            RETURNING p.slot_id,p.slot_epoch,p.owner_token
            """),
                {
                    "lo": 0 if stage == "OCR" else 2,
                    "hi": 1 if stage == "OCR" else 4,
                    "stage": stage,
                    "ttl": self.ttl,
                },
            )
            row = result.first()
            return Permit(*row) if row else None

        return await self.db.transaction(take)

    async def ready(self, p: Permit, timeout: float) -> bool:
        async with self.db.engine.connect() as c:
            return bool(
                await c.scalar(
                    text("""
                SELECT expires_at>=clock_timestamp()+:needed FROM ml_permits
                WHERE slot_id=:slot AND owner_token=:token
            """),
                    {
                        "needed": timedelta(seconds=timeout + self.margin),
                        "slot": p.slot_id,
                        "token": p.owner_token,
                    },
                )
            )

    async def release(self, p: Permit, *, clean: bool):
        async def drop(c: AsyncConnection):
            await c.execute(
                text("""
                UPDATE ml_permits SET owner_token=NULL,job_type=NULL,expires_at=NULL,
                cooldown_until=CASE WHEN :clean AND expires_at>clock_timestamp()
                    THEN NULL ELSE clock_timestamp()+:cooldown END
                WHERE slot_id=:slot AND owner_token=:token
            """),
                {
                    "slot": p.slot_id,
                    "token": p.owner_token,
                    "clean": clean,
                    "cooldown": self.cooldown,
                },
            )

        await self.db.transaction(drop)
