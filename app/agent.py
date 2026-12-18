import asyncio
from copy import deepcopy

import httpx

from . import memory
from .contracts import Empty
from .config import cfg, prompt
from .db import db, packed
from .llm import Limit, ProviderError, generate, input_bound
from .tools import execute, schemas
from .tracing import mark, tracer


def context(text, history, facts, tool_messages, stream, audit):
    history = history.copy()
    facts = facts.copy()
    tool_messages = deepcopy(tool_messages)

    tools = [] if stream else schemas
    instruction = prompt + "\nОтветь на вопрос." if stream else prompt

    while True:
        messages = [{"role": "system", "content": instruction}]
        messages.extend(history)

        if facts:
            messages.append({
                "role": "user",
                "content": "Память пользователя: " + packed(facts),
            })

        messages.append({"role": "user", "content": text})

        docs = []
        searches = []
        citations = set()

        for message in tool_messages:
            if message["role"] == "assistant":
                messages.append(message)
                continue

            result = message["content"]

            messages.append({
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "content": packed(result),
            })

            if result.get("passages"):
                searches.append(result["passages"])

                for doc in result["passages"]:
                    docs.append((
                        doc["document_id"],
                        doc["version"],
                        doc["chunk_id"],
                    ))
                    citations.add(
                        f"[{doc['document_id']} v{doc['version']}]"
                    )

        if stream and citations:
            messages.append({
                "role": "user",
                "content": "Укажи подтверждающие источники: "
                + ", ".join(sorted(citations))
                + ". Если данных недостаточно, скажи об этом.",
            })

        if input_bound(messages, tools) <= cfg.context_tokens:
            mark(
                audit,
                "context",
                docs=docs,
                memory=[(f["memory_id"], f["version"]) for f in facts],
                history_messages=len(history),
                question=text[:180],
                phase="answer" if stream else "plan",
            )
            return messages

        if history:
            del history[:2]
        elif facts:
            facts.pop()
        elif searches:
            removed = searches[-1].pop()
            mark(
                audit,
                "exclude",
                reason="context_budget",
                document_id=removed["document_id"],
                chunk_id=removed["chunk_id"],
            )
        else:
            raise Limit("context_budget")


def plan(calls, account_known, step, audit):
    names = []

    for call in calls:
        try:
            call_id = call["id"]
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
        except (KeyError, TypeError):
            raise ProviderError("malformed tool envelope") from None

        if not all(isinstance(x, str) for x in (call_id, name, arguments)):
            raise ProviderError("malformed tool envelope")

        names.append(name)

    if names == ["finish"]:
        Empty.model_validate_json(calls[0]["function"]["arguments"])
        return []

    if (
        "get_service_status" in names
        and "get_account" not in names
        and not account_known
    ):
        mark(
            audit,
            "dependency",
            tool="get_account",
            reason="resolve region for status",
        )

        return [{
            "id": f"region_{step}",
            "type": "function",
            "function": {
                "name": "get_account",
                "arguments": "{}",
            },
        }] + calls

    return calls


async def run(dialogue, user, token, text, stats, audit, send):
    with tracer.start_as_current_span("memory.search"):
        candidates = await asyncio.to_thread(memory.retrieve, user, text)

    with tracer.start_as_current_span("history.load"), db() as c:
        epoch = memory.epoch(c, user)

        history = c.execute(
            """
            SELECT m.role, m.content
            FROM messages m
            JOIN requests r ON r.id = m.request_id
            WHERE m.dialogue_id = %s
              AND r.metrics->>'memory_epoch' = %s
            ORDER BY m.seq DESC
            LIMIT 20
            """,
            (dialogue, epoch),
        ).fetchall()

        history.reverse()

    stats["memory_epoch"] = epoch

    repeats = {}
    tool_messages = []
    account_known = False

    def current_messages(stream):
        with db() as c:
            facts = memory.current(c, user, candidates)
            past = history if memory.epoch(c, user) == epoch else []

        return context(text, past, facts, tool_messages, stream, audit)

    async with httpx.AsyncClient() as client:
        for step in range(cfg.max_steps):
            messages = current_messages(False)
            calls = await generate(messages, client, stats, audit)
            calls = plan(calls, account_known, step, audit)

            if not calls:
                return await generate(
                    current_messages(True),
                    client, stats, audit, send=send,
                )

            tool_messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": calls,
            })

            for call in calls:
                name = call["function"]["name"]
                repeats[name] = repeats.get(name, 0) + 1

                if (
                    stats["tools"] >= cfg.max_tools
                    or repeats[name] > cfg.max_tool_repeats
                ):
                    raise Limit("tool_budget")

                stats["tools"] += 1

                await send("tool_start", {"name": name})

                result = await execute(
                    call, dialogue, user, token, client, audit,
                )

                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                })

                if name == "get_account" and "error" not in result:
                    account_known = True

                event = {
                    "name": name,
                    "ok": "error" not in result,
                }

                if "proposal_id" in result:
                    event["proposal"] = result

                await send("tool_end", event)

    raise Limit("step_budget")
