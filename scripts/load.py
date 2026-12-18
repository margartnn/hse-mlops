import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import mean
from uuid import uuid4
import httpx
from app.db import packed
from .client import headers
from .eval import manifest, preflight
from .lab import sandbox
from .score import percentile


MIX = [
    "Какой тариф у нашей организации?",
    "Что происходит с загрузкой в нашем регионе?",
    "Сколько версий файла сохраняет Team?",
    "Проверь статус T100.",
    "Привет!",
]


async def batch(url, concurrency, count):
    gate = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(
        base_url=url,
        headers=headers("alice"),
        timeout=100,
    ) as client:
        dialogs = []

        for _ in range(count):
            r = await client.post("/dialogues")
            r.raise_for_status()
            dialogs.append(r.json()["dialogue_id"])

        async def hit(i):
            async with gate:
                key = uuid4().hex

                row = {
                    "index": i,
                    "query": MIX[i % len(MIX)],
                    "request_id": key,
                    "idempotency_key": key,
                    "server_request_id": None,
                    "trace_id": None,
                    "status": "failed",
                    "http_status": None,
                    "concurrency": concurrency,
                    "ttft": None,
                    "latency": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "retries": None,
                    "cost": None,
                }

                start = time.monotonic()

                try:
                    async with client.stream(
                        "POST",
                        f"/dialogues/{dialogs[i]}/messages",
                        json={
                            "text": row["query"],
                            "idempotency_key": key,
                        },
                    ) as r:
                        row["http_status"] = r.status_code
                        r.raise_for_status()

                        name = None

                        async for line in r.aiter_lines():
                            if line.startswith("event: "):
                                name = line[7:]

                            if not line.startswith("data: "):
                                continue

                            data = json.loads(line[6:])

                            if name == "status":
                                row["server_request_id"] = data["request_id"]
                                row["trace_id"] = data["trace_id"]
                                row["config"] = data["config"]

                            elif name == "delta":
                                if data["text"].strip() and row["ttft"] is None:
                                    row["ttft"] = time.monotonic() - start

                            elif name == "error":
                                row["error"] = data["reason"]

                            elif name == "done":
                                row["status"] = data["state"]

                except (httpx.HTTPError, ValueError) as e:
                    row["error"] = type(e).__name__

                row["latency"] = time.monotonic() - start

                return row

        start = time.monotonic()

        rows = await asyncio.gather(
            *(hit(i) for i in range(count))
        )

        duration = time.monotonic() - start

        for row in rows:
            if row["server_request_id"]:
                r = await client.get(
                    "/requests/" + row["server_request_id"]
                )
                r.raise_for_status()

                record = r.json()
                metrics = record["metrics"] or {}

                for k in (
                    "input_tokens",
                    "output_tokens",
                    "retries",
                    "cost",
                    "usage_estimated",
                ):
                    row[k] = metrics.get(k)

                row["llm_statuses"] = []

                for event in record["audit"] or []:
                    if event["kind"] == "llm":
                        row["llm_statuses"].append(event["status"])

        return rows, duration


def stats(rows, duration):
    n = len(rows)
    ok = sum(r["status"] == "completed" for r in rows)

    out = {
        "n": n,
        "success": ok,
        "success_rate": ok / n,
        "error_rate": (n - ok) / n,
        "elapsed": duration,
        "throughput": n / duration,
        "retries": sum(r["retries"] or 0 for r in rows),
    }

    for k in ("ttft", "latency"):
        values = [r[k] for r in rows]

        out[k + "_p50"] = percentile(values, 0.5)
        out[k + "_p95"] = percentile(values, 0.95)

    for k in ("input_tokens", "output_tokens"):
        known = [r[k] for r in rows if r[k] is not None]
        out["mean_" + k] = mean(known) if known else None

    costs = [r["cost"] for r in rows]

    out["cost"] = None

    if all(c is not None for c in costs):
        out["cost"] = sum(costs)

    return out


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="baseline",
        choices=["baseline", "candidate"],
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        choices=[1, 4, 8],
        required=True,
    )

    args = parser.parse_args()

    preflight()

    path = Path("results/load") / (
        args.config
        + "-"
        + str(args.concurrency)
        + "-"
        + uuid4().hex[:8]
    )

    path.mkdir(parents=True)

    (path / "manifest.json").write_text(
        packed(manifest(args.config))
    )

    with sandbox(args.config) as (c, _, _):
        url = str(c.base_url)

        rows, _ = asyncio.run(
            batch(url, args.concurrency, len(MIX))
        )

        with (path / "warmup.jsonl").open("w") as f:
            for row in rows:
                f.write(packed(row) + "\n")

        rows, duration = asyncio.run(
            batch(url, args.concurrency, 30)
        )

        with (path / "measured.jsonl").open("w") as f:
            for row in rows:
                f.write(packed(row) + "\n")

        summary = stats(rows, duration)

        (path / "summary.json").write_text(
            packed(summary)
        )


if __name__ == "__main__":
    main()
