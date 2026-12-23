import asyncio
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import asyncpg
import httpx
import pytest
from dotenv import load_dotenv

from adalat.config import Settings
from adalat.db import Database

load_dotenv(Path(__file__).with_name("timing.env"), override=True)


@pytest.fixture
def settings(tmp_path):
    return Settings(storage_dir=tmp_path)


@pytest.fixture
async def sql(settings):
    connection = await asyncpg.connect(settings.database_url.replace("+asyncpg", ""))
    try:
        if await connection.fetchval("SELECT current_database()") != "adalat_test":
            raise RuntimeError("Tests require a dedicated adalat_test database")
        await connection.execute(
            "TRUNCATE documents CASCADE; UPDATE ml_permits SET owner_token=NULL,expires_at=NULL,cooldown_until=NULL,job_type=NULL"
        )
        yield connection
    finally:
        await connection.close()


@pytest.fixture
async def db(settings, sql):
    database = Database(settings)
    yield database
    await database.engine.dispose()


@contextmanager
def process(*args, env):
    child = subprocess.Popen([sys.executable, "-m", *args], env=env)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


@contextmanager
def server(app, health, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with process(
        "uvicorn", app, "--port", str(port), "--log-level", "warning", env=env
    ) as child:
        with httpx.Client() as client:
            for _ in range(150):
                assert child.poll() is None
                try:
                    if client.get(url + health).is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            else:
                raise TimeoutError(app)
        yield url


@pytest.fixture(scope="session")
def services(tmp_path_factory):
    if "TEST_API_URL" in os.environ:
        yield os.environ["TEST_API_URL"], os.environ["ML_URL"], os.environ.copy()
        return
    env = dict(os.environ, STORAGE_DIR=str(tmp_path_factory.mktemp("pdfs")))
    with server("mock_ml.api:app", "/_test/stats", env) as ml:
        env["ML_URL"] = ml
        with server("adalat.api:app", "/health", env) as api:
            yield api, ml, env


@pytest.fixture
async def clients(services, sql):
    url, ml, _env = services
    async with (
        httpx.AsyncClient(base_url=url + "/api/v1/", timeout=25) as api,
        httpx.AsyncClient(base_url=ml) as mock,
    ):
        async with asyncio.timeout(10):
            while (await mock.get("/_test/stats")).json()["active_non_chat"]:
                await asyncio.sleep(0.05)
        await mock.delete("/_test/faults")
        await mock.delete("/_test/stats")
        await mock.put(
            "/_test/delays",
            json={
                "OCR": 0.08,
                "INDEX": 0.08,
                "SUMMARIZE": 0.05,
                "DELETE_DOCUMENT": 0,
                "CHAT": 0.12,
            },
        )
        yield api, mock


@pytest.fixture
def worker(services):
    def launch(pool="all", **overrides):
        return process(
            "adalat.worker", "--pool", pool, env=dict(services[2], **overrides)
        )

    return launch


@pytest.fixture
def case_pdf():
    from adalat.uploads import validate
    from tests.test_pipeline import pdf

    return validate("case.pdf", pdf())


@pytest.fixture
def documents(db, settings):
    from adalat.documents import Documents
    from adalat.notifications import Notifications
    from adalat.storage import LocalFileStorage

    return Documents(
        db,
        settings,
        LocalFileStorage(settings.storage_dir),
        Notifications(settings.database_url),
    )
