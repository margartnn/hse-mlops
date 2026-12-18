import argparse
import json
import os
from pathlib import Path
import httpx
from scripts.score import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)

    args = parser.parse_args()

    selected = {}

    for row in read(args.run / "attempts.jsonl"):
        for i, step in enumerate(row["steps"], 1):
            req = step.get("request")

            if req:
                names = [
                    e["name"]
                    for e in req["audit"]
                    if e["kind"] == "tool"
                ]

                if (
                    names == ["search_knowledge"]
                    and req["state"] == "completed"
                    and row["checks"]["retrieval"]
                ):
                    label = "rag"

                elif len(set(names)) >= 2 and req["state"] == "completed":
                    label = "multiple"

                elif req["state"] == "limited":
                    label = "limit"

                else:
                    continue

                trace = req["trace_id"]

            elif step.get("retries") and step.get("trace_id"):
                label = "recovery"
                trace = step["trace_id"]

            else:
                continue

            if label not in selected:
                selected[label] = {
                    "trace_id": trace,
                    "case": row["case_id"],
                    "attempt": row["attempt"],
                    "step": i,
                    "config": row["config"],
                }

    folder = Path("results/traces-real")
    folder.mkdir(exist_ok=True, parents=True)

    base_url = os.getenv("JAEGER_URL", "http://jaeger:16686")

    for label, record in selected.items():
        url = base_url + "/api/traces/" + record["trace_id"]

        response = httpx.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        if not data["data"]:
            raise ValueError("Trace not found")

        (folder / (label + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2)
        )

    (folder / "index.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
