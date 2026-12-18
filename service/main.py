import os
from contextlib import asynccontextmanager
from uuid import UUID, uuid4
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from opentelemetry.propagate import extract
from psycopg.types.json import Jsonb
from app.contracts import Account, Confirm, Service, Status, Ticket, User
from app.db import db, init_db
from app.tracing import setup, tracer


@asynccontextmanager
async def lifespan(app):
    init_db()
    provider = setup("nimbus-support")
    yield
    provider.shutdown()


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def trace_call(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)

    with tracer.start_as_current_span(
        "support.request", context=extract(request.headers)
    ) as span:
        response = await call_next(request)
        span.set_attribute("http.status_code", response.status_code)
        return response


@app.get("/health")
def health():
    with db() as c:
        c.execute("SELECT 1")

    return {"ok": True}


@app.get("/account", response_model=Account)
def account(u: User):
    with db() as c:
        row = c.execute(
            "SELECT payload FROM accounts WHERE tenant_id = %s",
            (u.tenant_id,),
        ).fetchone()

    if not row:
        raise HTTPException(404, "account unavailable")

    return row["payload"]


@app.get("/status/{service_id}", response_model=Status)
def status(service_id: Service, u: User):
    region = account(u)["region"]

    with db() as c:
        row = c.execute(
            """
            SELECT payload FROM statuses
            WHERE service_id = %s AND region = %s
            """,
            (service_id, region),
        ).fetchone()

    if not row:
        raise HTTPException(404, "status unavailable")

    return row["payload"]


@app.get("/tickets/{ticket_id}", response_model=Ticket)
def ticket(ticket_id: str, u: User):
    with db() as c:
        row = c.execute(
            """
            SELECT payload FROM tickets
            WHERE ticket_id = %s
              AND tenant_id = %s
              AND (user_id = %s OR %s = 'operator')
            """,
            (ticket_id, u.tenant_id, u.user_id, u.role),
        ).fetchone()

    if not row:
        raise HTTPException(404, "ticket unavailable")

    return row["payload"]


@app.post("/proposals/{proposal_id}/confirm", response_model=Ticket)
def confirm(proposal_id: UUID, body: Confirm, u: User):
    with db() as c:
        row = c.execute(
            """
            SELECT * FROM proposals
            WHERE id = %s AND tenant_id = %s AND user_id = %s
            FOR UPDATE
            """,
            (proposal_id, u.tenant_id, u.user_id),
        ).fetchone()

        if not row:
            raise HTTPException(404, "proposal unavailable")

        if row["digest"] != body.digest or row["state"] == "superseded":
            raise HTTPException(409, "proposal changed")

        c.execute(
            """
            INSERT INTO confirmations
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            """,
            (
                u.tenant_id,
                u.user_id,
                body.idempotency_key,
                proposal_id,
                body.digest,
            ),
        )

        key = c.execute(
            """
            SELECT * FROM confirmations
            WHERE tenant_id = %s AND user_id = %s AND idem = %s
            """,
            (u.tenant_id, u.user_id, body.idempotency_key),
        ).fetchone()

        if key["proposal_id"] != proposal_id or key["digest"] != body.digest:
            raise HTTPException(409, "idempotency key conflict")

        if row["ticket_id"]:
            return c.execute(
                "SELECT payload FROM tickets WHERE ticket_id = %s",
                (row["ticket_id"],),
            ).fetchone()["payload"]

        result = row["payload"]
        result["ticket_id"] = "T" + uuid4().hex
        result["tenant_id"] = u.tenant_id
        result["user_id"] = u.user_id
        result["status"] = "open"

        c.execute(
            "INSERT INTO tickets VALUES (%s, %s, %s, %s)",
            (result["ticket_id"], u.tenant_id, u.user_id, Jsonb(result)),
        )

        c.execute(
            """
            UPDATE proposals
            SET state = 'confirmed', ticket_id = %s
            WHERE id = %s
            """,
            (result["ticket_id"], proposal_id),
        )

    if os.getenv("SCENARIO_FAULT") == "lost_write_response_once":
        def lost_body():
            raise ConnectionResetError("simulated loss after commit")
            yield b""

        return StreamingResponse(
            lost_body(),
            media_type="application/json",
        )

    return result
