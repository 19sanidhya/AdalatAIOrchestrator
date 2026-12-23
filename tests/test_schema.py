import os

import asyncpg


async def test_migrated_database():
    connection = await asyncpg.connect(
        os.environ["DATABASE_URL"].replace("+asyncpg", "")
    )
    try:
        tables = await connection.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname='public'"
        )
        assert {r[0] for r in tables} >= {
            "documents",
            "jobs",
            "messages",
            "sessions",
            "ml_permits",
        }
        rows = await connection.fetch("SELECT slot_id FROM ml_permits ORDER BY slot_id")
        assert [r[0] for r in rows] == list(range(10))
    finally:
        await connection.close()
