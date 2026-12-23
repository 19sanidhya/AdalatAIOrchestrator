from pathlib import Path
from typing import Self

from pydantic import NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql+asyncpg://adalat:adalat@db/adalat"
    ml_url: str = "http://mock:8000"
    storage_dir: Path = Path("/pdfs")
    ocr_workers: PositiveInt = 7
    background_workers: PositiveInt = 8
    poll: PositiveFloat = 2
    wait_poll: PositiveFloat = 0.25
    heartbeat: PositiveFloat = 5
    lease: PositiveFloat = 90
    cooldown: PositiveFloat = 30
    margin: PositiveFloat = 5
    reclaim: PositiveFloat = 20
    retries: NonNegativeInt = 3
    delete_retries: NonNegativeInt = 10
    rate_base: PositiveFloat = 1
    rate_cap: PositiveFloat = 30
    retry_base: PositiveFloat = 1
    background_cap: PositiveFloat = 15
    ocr_cap: PositiveFloat = 5
    delete_cap: PositiveFloat = 300
    background_deadline: PositiveFloat = 600
    ocr_deadline: PositiveFloat = 50
    ocr_timeout: PositiveFloat = 15
    background_timeout: PositiveFloat = 60
    delete_timeout: PositiveFloat = 30
    api_wait: PositiveFloat = 60
    orphan_grace: PositiveFloat = 1800
    stuck_after: PositiveFloat = 300
    sweep_interval: PositiveFloat = 60
    turn_ttl: PositiveFloat = 120
    question_limit: PositiveInt = 4000
    context_messages: PositiveInt = 20
    delete_wait: PositiveFloat = 2
    contention_min: PositiveFloat = 0.25
    contention_max: PositiveFloat = 1
    age_boost: PositiveFloat = 30

    @model_validator(mode="after")
    def validate_timing(self) -> Self:
        if (
            max(self.ocr_timeout, self.background_timeout, self.delete_timeout)
            + self.margin
            >= self.lease
        ):
            raise ValueError("Lease must exceed HTTP timeout plus safety margin")
        if self.heartbeat >= self.reclaim or self.api_wait <= self.ocr_deadline:
            raise ValueError("Heartbeat or OCR wait budget is incompatible with expiry")
        if (
            self.retries
            and self.reclaim + self.poll + self.ocr_timeout >= self.ocr_deadline
        ):
            raise ValueError(
                "OCR deadline must allow reclaim, one poll and a full OCR attempt"
            )
        return self
