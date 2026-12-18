from contextlib import contextmanager
import os
import socket
import subprocess
import sys
import time
from uuid import uuid4
from unittest.mock import patch
import httpx
from psycopg import sql
from app.db import db
from .seed import seed


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(module, number, env):
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            module,
            "--host",
            "127.0.0.1",
            "--port",
            str(number),
            "--no-access-log",
        ],
        env=env,
    )

    try:
        until = time.monotonic() + 15

        with httpx.Client(timeout=0.5) as client:
            while time.monotonic() < until and process.poll() is None:
                try:
                    r = client.get(
                        f"http://127.0.0.1:{number}/openapi.json"
                    )

                    if r.is_success:
                        return process

                except httpx.HTTPError:
                    pass

                time.sleep(0.07)

        raise RuntimeError("startup failed: " + module)

    except BaseException:
        stop(process)
        raise


def stop(process):
    if process.poll() is None:
        process.terminate()

        try:
            process.wait(6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def sandbox(config="baseline", fault="", overrides=None):
    schema = "trial_" + uuid4().hex

    with db() as c:
        c.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        )

    settings = {
        "DB_SCHEMA": schema,
        "CONFIG": config,
        "SCENARIO_FAULT": fault,
    }

    if overrides:
        settings.update(overrides)

    support_process = None
    agent = None

    try:
        with patch.dict(os.environ, settings):
            seed()

            support = port()

            support_process = start(
                "service.main:app",
                support,
                os.environ.copy(),
            )

            number = port()

            env = os.environ.copy()
            env["SUPPORT_URL"] = f"http://127.0.0.1:{support}"

            def restart(name=None):
                nonlocal agent

                if agent is not None:
                    stop(agent)

                if name:
                    env["CONFIG"] = name

                agent = start("app.main:app", number, env)

            restart()

            with httpx.Client(
                base_url=f"http://127.0.0.1:{number}",
                timeout=100,
            ) as client:
                yield client, restart, env["SUPPORT_URL"]

    finally:
        if agent is not None:
            stop(agent)

        if support_process is not None:
            stop(support_process)

        with db() as c:
            c.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def snapshot():
    queries = {
        "tickets": """
            SELECT payload
            FROM tickets
            ORDER BY ticket_id
        """,
        "memories": """
            SELECT memory_id::text, tenant_id, user_id,
                   key, text, version, deleted
            FROM memories
            ORDER BY key, user_id
        """,
        "proposals": """
            SELECT id::text, dialogue_id::text, tenant_id,
                   user_id, payload, digest, state, ticket_id
            FROM proposals
            ORDER BY id
        """,
        "dialogues": """
            SELECT id::text, user_id, tenant_id
            FROM dialogues
            ORDER BY id
        """,
        "messages": """
            SELECT role, content, dialogue_id::text
            FROM messages
            ORDER BY seq
        """,
    }

    result = {}

    with db() as c:
        for name, query in queries.items():
            result[name] = c.execute(query).fetchall()

    return result
