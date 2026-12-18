
import asyncio
import os
import time
from contextlib import asynccontextmanager
from uuid import UUID, uuid4
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from . import memory
from .agent import run
from .config import cfg, prompt_version
from .contracts import Confirm, Fact, Message, User
from .db import db, digest, init_db, packed
from .llm import Limit, ProviderError, metrics
from .rag import encoder
from .tools import remote
from .tracing import elapsed, mark, setup, tracer


def lock_name(dialogue):
    schema = os.getenv("DB_SCHEMA", "public")
    return f"{schema}:{dialogue}"


@asynccontextmanager
async def lifespan(app):
    init_db()

    with db() as c:
        c.execute(
            """
            UPDATE requests
            SET state = 'failed'
            WHERE state = 'running'
              AND pg_try_advisory_xact_lock(
                  hashtextextended(
                      current_schema() || ':' || dialogue_id::text, 0
                  )
              )
            """
        )

    provider = setup()
    yield
    provider.shutdown()


app = FastAPI(lifespan=lifespan)


class ArrivalTime:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if "state" not in scope:
                scope["state"] = {}

            scope["state"]["received"] = time.monotonic()

        await self.app(scope, receive, send)


app.add_middleware(ArrivalTime)

slots = asyncio.Semaphore(cfg.concurrency)


def owner(c, dialogue, u):
    row = c.execute(
        """
        SELECT 1 FROM dialogues
        WHERE id = %s
          AND tenant_id = %s
          AND user_id = %s
        """,
        (dialogue, u.tenant_id, u.user_id),
    ).fetchone()

    if not row:
        raise HTTPException(404, "dialogue unavailable")


@app.post("/dialogues")
def new_dialogue(u: User):
    ident = uuid4()

    with db() as c:
        c.execute(
            "INSERT INTO dialogues VALUES (%s, %s, %s)",
            (ident, u.tenant_id, u.user_id),
        )

    return {"dialogue_id": ident}


@app.get("/dialogues/{dialogue}")
def history(dialogue: UUID, u: User):
    with db() as c:
        owner(c, dialogue, u)

        rows = c.execute(
            """
            SELECT role, content FROM messages
            WHERE dialogue_id = %s
            ORDER BY seq
            """,
            (dialogue,),
        ).fetchall()

    return rows


@app.get("/requests/{rid}")
def request_info(rid: UUID, u: User):
    with db() as c:
        row = c.execute(
            """
            SELECT r.* FROM requests r
            JOIN dialogues d ON d.id = r.dialogue_id
            WHERE r.id = %s
              AND d.tenant_id = %s
              AND d.user_id = %s
            """,
            (rid, u.tenant_id, u.user_id),
        ).fetchone()

    if not row:
        raise HTTPException(404, "request unavailable")

    return row


@app.post("/memory/{key}")
def remember(key: str, body: Fact, u: User):
    return memory.save(u, key, body.text)


@app.put("/memory/{key}")
def update(key: str, body: Fact, u: User):
    return memory.save(u, key, body.text, update=True)


@app.delete("/memory/{key}")
def forget(key: str, u: User):
    return memory.delete(u, key)


@app.get("/health")
async def health():
    dependencies = {}

    try:
        with db() as c:
            row = c.execute(
                """
                SELECT extversion FROM pg_extension
                WHERE extname = 'vector'
                """
            ).fetchone()

            dependencies["pgvector"] = row["extversion"]

            row = c.execute(
                """
                SELECT count(*) AS n FROM chunks
                WHERE status = 'current'
                """
            ).fetchone()

            dependencies["chunks"] = row["n"]

        await asyncio.to_thread(encoder)
        dependencies["encoder"] = True

    except Exception as e:
        dependencies["storage_or_encoder_error"] = type(e).__name__

    urls = {
        "support": os.environ["SUPPORT_URL"] + "/health",
        "jaeger": os.getenv(
            "JAEGER_URL", "http://jaeger:16686"
        ) + "/api/services",
        "llm": os.getenv("LLM_BASE_URL", "").rstrip("/") + "/models",
    }

    async with httpx.AsyncClient(timeout=3) as client:
        for label, url in urls.items():
            try:
                headers = {}

                if label == "llm" and os.getenv("LLM_API_KEY"):
                    headers["Authorization"] = (
                        "Bearer " + os.environ["LLM_API_KEY"]
                    )

                response = await client.get(url, headers=headers)

                dependencies[label] = response.is_success

                if label == "llm" and response.is_success:
                    models = []

                    for model in response.json()["data"]:
                        models.append(model["id"])

                    dependencies["llm"] = (
                        os.getenv("LLM_MODEL") in models
                    )

            except (httpx.HTTPError, ValueError, KeyError):
                dependencies[label] = False

    return {"config": cfg.version, **dependencies}


@app.post("/proposals/{pid}/confirm")
async def confirm(
    pid: UUID,
    body: Confirm,
    u: User,
    request: Request,
    response: Response,
):
    audit = []

    with tracer.start_as_current_span("user.confirm") as span:
        span.set_attribute("config", cfg.version)

        trace_id = span.get_span_context().trace_id
        response.headers["X-Trace-Id"] = f"{trace_id:032x}"

        async with httpx.AsyncClient() as client:
            try:
                async with asyncio.timeout(cfg.deadline):
                    ticket = await remote(
                        client,
                        "POST",
                        f"/proposals/{pid}/confirm",
                        request.headers["authorization"],
                        body=body.model_dump(),
                        audit=audit,
                    )

                    retries = 0

                    for item in audit:
                        if item.get("retry"):
                            retries += 1

                    response.headers["X-Retries"] = str(retries)

                    return ticket

            except TimeoutError:
                raise HTTPException(
                    504, "confirmation deadline"
                ) from None


def event(name, data):
    return f"event: {name}\ndata: {packed(data)}\n\n"


class LiveResponse(StreamingResponse):
    def __init__(self, produce, lock, rid):
        super().__init__(
            (),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

        self.produce = produce
        self.lock = lock
        self.rid = rid

    async def stream_response(self, send):
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": self.raw_headers,
        })

        await self.produce(send)

        await send({
            "type": "http.response.body",
            "body": b"",
        })

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)

        finally:
            try:
                self.lock.execute(
                    """
                    UPDATE requests
                    SET state = 'cancelled'
                    WHERE id = %s AND state = 'running'
                    """,
                    (self.rid,),
                )

            finally:
                self.lock.close()
                slots.release()


@app.post("/dialogues/{dialogue}/messages")
async def message(
    dialogue: UUID,
    body: Message,
    u: User,
    request: Request,
):
    started = request.state.received
    c = db(autocommit=True)
    acquired = False
    rid = uuid4()

    try:
        owner(c, dialogue, u)

        lock = c.execute(
            """
            SELECT pg_try_advisory_lock(
                hashtextextended(%s, 0)
            ) AS ok
            """,
            (lock_name(dialogue),),
        ).fetchone()

        if not lock["ok"]:
            raise HTTPException(409, "dialogue busy")

        c.execute(
            """
            UPDATE requests
            SET state = 'failed'
            WHERE dialogue_id = %s AND state = 'running'
            """,
            (dialogue,),
        )

        previous = c.execute(
            """
            SELECT * FROM requests
            WHERE dialogue_id = %s AND idem = %s
            """,
            (dialogue, body.idempotency_key),
        ).fetchone()

        if previous:
            if (
                previous["digest"] != digest(body.text)
                or previous["state"] != "completed"
            ):
                raise HTTPException(
                    409,
                    "key conflict or unfinished attempt; start with a new key",
                )

            data = {
                "request_id": str(previous["id"]),
                "state": "completed",
                "trace_id": previous["trace_id"],
                "replay": True,
            }

            c.close()

            events = [
                event("status", data),
                event("delta", {"text": previous["answer"]}),
                event("done", data),
            ]

            return StreamingResponse(
                iter(events),
                media_type="text/event-stream",
            )

        if slots.locked():
            raise HTTPException(429, "concurrency budget")

        await slots.acquire()
        acquired = True

        c.execute(
            """
            INSERT INTO requests
                (id, dialogue_id, idem, digest, state, config)
            VALUES (%s, %s, %s, %s, 'running', %s)
            """,
            (
                rid,
                dialogue,
                body.idempotency_key,
                digest(body.text),
                cfg.version,
            ),
        )

    except BaseException:
        c.close()

        if acquired:
            slots.release()

        raise

    async def produce(write):
        audit = []
        stats = metrics()
        reply = None
        state = "cancelled"
        error = "disconnect"

        with tracer.start_as_current_span("user.message") as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"

            span.set_attribute("request_id", str(rid))
            span.set_attribute("config", cfg.version)
            span.set_attribute("prompt", prompt_version)

            ids = {
                "request_id": str(rid),
                "trace_id": trace_id,
                "config": cfg.version,
            }

            async def send(name, data):
                frame = event(name, data).encode()

                try:
                    await write({
                        "type": "http.response.body",
                        "body": frame,
                        "more_body": True,
                    })

                except OSError:
                    raise asyncio.CancelledError from None

                if name == "delta" and stats["ttft"] is None:
                    if data["text"].strip():
                        stats["ttft"] = time.monotonic() - started

            try:
                async with asyncio.timeout_at(started + cfg.deadline):
                    data = ids.copy()
                    data["state"] = "running"

                    await send("status", data)

                    with tracer.start_as_current_span("streaming"):
                        reply = await run(
                            dialogue,
                            u,
                            request.headers["authorization"],
                            body.text,
                            stats,
                            audit,
                            send,
                        )

                    state = "completed"
                    error = None

            except Limit as e:
                state = "limited"
                error = str(e)

            except ProviderError as e:
                state = "failed"
                error = str(e)

            except Exception as e:
                state = "failed"
                error = type(e).__name__

            finally:
                stats["latency"] = elapsed(started)

                for item in audit:
                    if item["kind"] == "http_error":
                        if item.get("retry"):
                            stats["retries"] += 1

                mark(
                    audit,
                    "finish",
                    state=state,
                    error=error,
                    **stats,
                )

                span.set_attribute("state", state)

                with tracer.start_as_current_span("result.save"):
                    with c.transaction():
                        c.execute(
                            """
                            UPDATE requests
                            SET state = %s,
                                trace_id = %s,
                                metrics = %s,
                                audit = %s,
                                answer = %s
                            WHERE id = %s
                            """,
                            (
                                state,
                                trace_id,
                                Jsonb(stats),
                                Jsonb(audit),
                                reply,
                                rid,
                            ),
                        )

                        if state == "completed":
                            messages = [
                                ("user", body.text),
                                ("assistant", reply),
                            ]

                            for role, content in messages:
                                c.execute(
                                    """
                                    INSERT INTO messages
                                        (dialogue_id, request_id, role, content)
                                    VALUES (%s, %s, %s, %s)
                                    """,
                                    (dialogue, rid, role, content),
                                )

            if error:
                await send("error", {"reason": error})

            data = ids.copy()
            data["state"] = state

            await send("done", data)

    return LiveResponse(produce, c, rid)
