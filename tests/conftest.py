import os
import httpx
import pytest
from app.contracts import Identity
from scripts.lab import sandbox, start, stop, port


@pytest.fixture(scope="module")
def simulator():
    number = port()
    process = start("tests.provider:app", number, os.environ.copy())
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{number}") as c:
            yield c
    finally:
        stop(process)


@pytest.fixture(scope="module")
def lab(simulator):
    env = {
        "LLM_BASE_URL": str(simulator.base_url).rstrip("/") + "/v1",
        "LLM_MODEL": "contract-simulator",
        "LLM_API_KEY": "",
    }
    with sandbox(fault="lost_write_response_once", overrides=env) as instance:
        yield instance


@pytest.fixture
def alice():
    return Identity(user_id="alice", tenant_id="aurora", role="user")
