
import asyncio
import json
import os
import time
import httpx
from app.config import cfg, prompt_version
from app.db import packed
from app.tools import schemas
from app.tracing import elapsed, mark, tracer


class Limit(Exception):
    pass


class ProviderError(Exception):
    pass


def input_bound(messages, tools):
    text = packed([messages, tools])
    return len(text.encode()) + 64 + 12 * len(messages)


def prices():
    fields = (
        "PRICE_INPUT",
        "PRICE_OUTPUT",
        "PRICE_CURRENCY",
        "PRICE_DATE",
        "PRICE_SOURCE",
    )

    result = {}

    for field in fields:
        value = os.getenv(field)

        if not value:
            return None

        result[field] = value

    return result


def cost(i, o):
    p = prices()

    if p is None:
        return None

    input_cost = i * float(p["PRICE_INPUT"])
    output_cost = o * float(p["PRICE_OUTPUT"])

    return (input_cost + output_cost) / 1000000


def metrics():
    return {
        "calls": 0,
        "tools": 0,
        "retries": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reserved_input": 0,
        "reserved_output": 0,
        "usage_estimated": False,
        "ttft": None,
        "latency": None,
        "cost": None,
    }


async def generate(messages, client, stats, audit, send=None):
    stream = send is not None

    model = os.getenv("LLM_MODEL")
    base = os.getenv("LLM_BASE_URL", "").rstrip("/")

    if not base or not model:
        raise ProviderError("LLM is not configured")

    headers = {}

    if os.getenv("LLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLM_API_KEY"]

    payload = {
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "stream": stream,
    }

    if stream:
        payload["stream_options"] = {"include_usage": True}

    else:
        payload["tools"] = schemas
        payload["tool_choice"] = "required"

        for message in messages:
            if message["role"] == "tool":
                payload["tool_choice"] = "auto"
                break

    bound = input_bound(messages, payload.get("tools", []))

    for attempt in range(cfg.retries + 1):
        remaining = cfg.output_budget - stats["reserved_output"]
        room = min(cfg.max_output, remaining)

        if stats["calls"] >= cfg.max_calls:
            raise Limit("llm_budget")

        if room <= 0:
            raise Limit("llm_budget")

        if bound > cfg.context_tokens:
            raise Limit("llm_budget")

        if stats["reserved_input"] + bound > cfg.input_budget:
            raise Limit("llm_budget")

        payload["max_tokens"] = room

        stats["calls"] += 1
        stats["reserved_input"] += bound
        stats["reserved_output"] += room

        started = time.monotonic()

        observed = ""
        first = None
        usage = None
        finished = None
        calls = []
        status = "cancelled"

        if stream:
            span_name = "llm.stream"
        else:
            span_name = "llm.decide"

        with tracer.start_as_current_span(span_name) as span:
            try:
                async with client.stream(
                    "POST",
                    base + "/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=cfg.http_timeout,
                ) as response:
                    response.raise_for_status()

                    if stream:
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue

                            raw = line[5:].strip()

                            if raw == "[DONE]":
                                break

                            part = json.loads(raw)

                            if part.get("usage"):
                                usage = part["usage"]

                            for choice in part.get("choices", []):
                                delta = choice.get("delta", {}).get("content")

                                if delta:
                                    if first is None and delta.strip():
                                        first = elapsed(started)

                                    observed += delta

                                    await send("delta", {"text": delta})

                                reason = choice.get("finish_reason")

                                if reason:
                                    if reason not in ("stop", "length"):
                                        raise ProviderError(
                                            "unexpected stream finish"
                                        )

                                    finished = reason

                        if finished == "length":
                            raise Limit("provider_output_limit")

                        if not finished or not observed.strip():
                            raise ProviderError("incomplete provider stream")

                    else:
                        data = json.loads(await response.aread())
                        choice = data["choices"][0]
                        usage = data.get("usage")

                        if choice.get("finish_reason") == "length":
                            raise Limit("provider_output_limit")

                        message = choice["message"]
                        observed = packed(message)
                        calls = message.get("tool_calls") or []

                status = "ok"

                if stream:
                    return observed

                return calls

            except (
                httpx.HTTPError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                ProviderError,
            ) as e:
                code = None

                if isinstance(e, httpx.HTTPStatusError):
                    code = e.response.status_code

                status = str(code or type(e).__name__)

                retry = False

                if not observed and attempt < cfg.retries:
                    if code is None or code == 429 or code >= 500:
                        retry = True

                if not retry:
                    raise ProviderError("LLM: " + status) from None

                stats["retries"] += 1

            except Limit:
                status = "limit"
                raise

            finally:
                if not usage:
                    usage = {}

                input_tokens = usage.get("prompt_tokens")
                output_tokens = usage.get("completion_tokens")

                estimated = input_tokens is None or output_tokens is None

                if estimated:
                    input_tokens = bound
                    output_tokens = min(room, len(observed.encode()))
                    stats["usage_estimated"] = True

                else:
                    stats["reserved_input"] += input_tokens - bound
                    stats["reserved_output"] += output_tokens - room

                stats["input_tokens"] += input_tokens
                stats["output_tokens"] += output_tokens

                stats["cost"] = cost(
                    stats["input_tokens"],
                    stats["output_tokens"],
                )

                detail = {
                    "model": model,
                    "config": cfg.version,
                    "prompt": prompt_version,
                    "temperature": cfg.temperature,
                    "max_tokens": room,
                    "attempt": attempt + 1,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "estimated": estimated,
                    "ttft": first,
                    "seconds": elapsed(started),
                    "status": status,
                    "cost": cost(input_tokens, output_tokens),
                    "currency": os.getenv("PRICE_CURRENCY") or "unpriced",
                }

                mark(audit, "llm", **detail)

                for key, value in detail.items():
                    if value is not None:
                        span.set_attribute(key, value)

        await asyncio.sleep(cfg.backoff * 2 ** attempt)
