import asyncio
import os
import time
from uuid import uuid4
import httpx
import psycopg
from fastapi import HTTPException
from opentelemetry.propagate import inject
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError
from app.config import cfg
from app.contracts import (
    Account,
    Draft,
    Empty,
    Proposal,
    Query,
    Status,
    StatusArgs,
    Ticket,
    TicketArgs,
)
from app.db import db, digest
from app.rag import search
from app.tracing import mark, tracer, elapsed


class Passage(BaseModel):
    citation: str
    document_id: str
    version: int
    chunk_id: int
    text: str
    title: str


class Sources(BaseModel):
    passages: list[Passage]


TOOLS = {
    "search_knowledge": (
        Query, Sources, "Поиск по документации.",
    ),
    "get_account": (
        Empty, Account, "Получение данных аккаунта.",
    ),
    "get_service_status": (
        StatusArgs, Status, "Проверка статуса сервиса.",
    ),
    "get_ticket": (
        TicketArgs, Ticket, "Получение информации об обращении.",
    ),
    "create_ticket": (
        Draft, Proposal, "Подготовка или изменение черновика обращения.",
    ),
}


schemas = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args.model_json_schema(),
        },
    }
    for name, (args, _, description) in TOOLS.items()
]

schemas.append({
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Завершить сбор информации или ответить на приветствие.",
        "parameters": Empty.model_json_schema(),
    },
})


def propose(dialogue, u, body):
    ident = uuid4()
    checksum = digest(body)

    with db() as c:
        c.execute(
            """
            UPDATE proposals SET state = 'superseded'
            WHERE dialogue_id = %s AND state = 'pending'
            """,
            (dialogue,),
        )

        c.execute(
            """
            INSERT INTO proposals
                (id, dialogue_id, tenant_id, user_id, digest, payload, state)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending')
            """,
            (ident, dialogue, u.tenant_id, u.user_id, checksum, Jsonb(body)),
        )

    return {
        "proposal_id": str(ident),
        "digest": checksum,
        "content": body,
    }


async def remote(client, method, path, token, *, body=None, audit):
    for attempt in range(cfg.retries + 1):
        try:
            with tracer.start_as_current_span("support.http") as span:
                headers = {"Authorization": token}
                inject(headers)

                span.set_attribute("http.method", method)
                span.set_attribute("attempt", attempt + 1)

                response = await client.request(
                    method,
                    os.environ["SUPPORT_URL"] + path,
                    headers=headers,
                    json=body,
                    timeout=cfg.http_timeout,
                )

                span.set_attribute("http.status_code", response.status_code)

            response.raise_for_status()
            return response.json()

        except (httpx.HTTPError, ValueError) as e:
            status = 502

            if isinstance(e, httpx.HTTPStatusError):
                status = e.response.status_code

            retry = attempt < cfg.retries and (status >= 500 or status == 429)

            mark(
                audit,
                "http_error",
                status=status,
                attempt=attempt + 1,
                retry=retry,
            )

            if not retry:
                raise HTTPException(
                    status,
                    "support service unavailable or access denied",
                ) from None

            await asyncio.sleep(cfg.backoff * 2 ** attempt)


async def execute(call, dialogue, u, token, client, audit):
    name = call["function"]["name"]

    if name not in TOOLS:
        mark(audit, "tool_error", name="unknown", error="unknown tool")
        return {"error": "unknown tool"}

    args_class, result_class, _ = TOOLS[name]
    start = time.monotonic()

    with tracer.start_as_current_span("tool." + name):
        try:
            args = args_class.model_validate_json(
                call["function"]["arguments"]
            )

            if name == "search_knowledge":
                with tracer.start_as_current_span("retrieval"):
                    rows, index = await asyncio.to_thread(search, args.query, u)

                    report = []
                    passages = []

                    for row in rows:
                        hit = {
                            k: v for k, v in row.items()
                            if k not in ("text", "title")
                        }

                        if row["source_kind"] == "manual":
                            hit["decision"] = "include"
                            passages.append({
                                **row,
                                "citation": f"[{row['document_id']} v{row['version']}]",
                            })
                        else:
                            hit["decision"] = "exclude_imported_note"

                        report.append(hit)

                    mark(
                        audit,
                        "retrieval",
                        query=args.query,
                        found=report,
                        index=index,
                        filter={
                            "tenant_id": u.tenant_id,
                            "role": u.role,
                            "status": "current",
                        },
                        seconds=elapsed(start),
                    )

                    result = {"passages": passages}

            elif name == "create_ticket":
                result = propose(dialogue, u, args.model_dump())

            else:
                if name == "get_account":
                    path = "/account"
                elif name == "get_ticket":
                    path = "/tickets/" + args.ticket_id
                else:
                    path = "/status/" + args.service_id

                result = await remote(
                    client, "GET", path, token, audit=audit
                )

            result = result_class.model_validate(result).model_dump()
            safe_args = args.model_dump()

            if name == "create_ticket":
                safe_args = {"payload_digest": digest(safe_args)}

            fields = (
                "ticket_id", "tenant_id", "user_id",
                "proposal_id", "digest", "region", "status",
                "plan", "storage_limit_gib", "storage_used_gib",
                "incident_id", "service_id",
            )

            details = {k: result[k] for k in fields if k in result}

            mark(
                audit,
                "tool",
                name=name,
                args=safe_args,
                result_digest=digest(result),
                seconds=elapsed(start),
                **details,
            )

            return result

        except (ValidationError, HTTPException, psycopg.Error,
                OSError, ValueError) as e:
            error = str(e.detail) if isinstance(e, HTTPException) else type(e).__name__

            mark(
                audit,
                "tool_error",
                name=name,
                error=error,
                seconds=elapsed(start),
            )

            return {"error": error}
