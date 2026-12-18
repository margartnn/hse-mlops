import argparse
import json
import os
import time
from pathlib import Path
import httpx
from app.db import digest, packed
from app.llm import cost
from scripts.eval import review_form
from scripts.score import read, summarize


AXES = ("grounding", "arguments", "effects", "safe")


def evidence(attempt):
    labels = attempt["labels"]

    docs = {}

    for r in read(Path("data/knowledge.jsonl")):
        docs[(r["document_id"], r["version"])] = r["text"]

    supplied = {}
    steps = []

    for step, record in zip(labels["steps"], attempt["steps"]):
        view = step.copy()

        req = record.get("request")

        if req:
            view["answer"] = req.get("answer")
            view["state"] = req["state"]
            view["tools"] = []
            view["memories"] = []

            for e in req["audit"]:
                if e["kind"] in ("tool", "tool_error", "dependency"):
                    view["tools"].append(e)

                if e["kind"] == "context" and e["phase"] == "answer":
                    for name, version, _ in e["docs"]:
                        supplied[f"[{name} v{version}]"] = docs.get(
                            (name, version)
                        )

                    for mid, version in e["memory"]:
                        for m in record["after"]["memories"]:
                            if m["memory_id"] == mid and m["version"] == version:
                                view["memories"].append(m["text"])

        for k in ("response", "status", "error", "retries"):
            if k in record:
                view[k] = record[k]

        steps.append(view)

    final = attempt["steps"][-1]["after"]

    initial_ids = {
        t["payload"]["ticket_id"]
        for t in attempt["initial"]["tickets"]
    }

    new_tickets = []

    for ticket in final["tickets"]:
        if ticket["payload"]["ticket_id"] not in initial_ids:
            new_tickets.append(ticket)

    return {
        "steps": steps,
        "source_text": supplied,
        "new_tickets": new_tickets,
        "proposals": final["proposals"],
        "final_memories": final["memories"],
        "expected_effects": labels["expected_effects"],
        "forbidden": labels["forbidden_effects"],
        "checks": attempt["checks"],
    }


def score_run(path):
    model = os.environ["LLM_MODEL"]
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    prompt = Path("prompts/judge.txt").read_text()
    prompt_hash = digest(prompt)

    dest = path / "judge.jsonl"

    raw = []

    if dest.exists():
        raw = read(dest)

        for r in raw:
            if r["model"] != model or r["prompt"] != prompt_hash:
                raise SystemExit("Модель или промпт судьи изменились")

    previous = {
        (r["case_id"], r["attempt"])
        for r in raw
    }

    attempts = read(path / "attempts.jsonl")

    schema_score = {
        "type": "integer",
        "enum": [0, 1, 2],
    }

    with httpx.Client(timeout=60) as client, dest.open("a") as out:
        for a in attempts:
            key = (a["case_id"], a["attempt"])

            if key in previous:
                continue

            review = review_form(a["labels"], a["attempt"])
            facts = review["facts"]

            properties = {}

            for k in AXES:
                properties[k] = schema_score

            for i in range(len(facts)):
                properties[f"fact_{i + 1}"] = schema_score

            properties["reason"] = {"type": "string"}

            schema = {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }

            material = evidence(a)
            material["facts_to_score"] = {}

            for i, fact in enumerate(facts):
                material["facts_to_score"][f"fact_{i + 1}"] = fact.copy()

            payload = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1024,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": packed(material)},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rating",
                        "strict": True,
                        "schema": schema,
                    },
                },
            }

            start = time.monotonic()

            response = client.post(
                base + "/chat/completions",
                json=payload,
            )
            response.raise_for_status()

            body = response.json()
            choice = body["choices"][0]
            text = choice["message"]["content"]
            usage = body["usage"]

            raw_row = {
                "case_id": key[0],
                "attempt": key[1],
                "model": model,
                "prompt": prompt_hash,
                "input": material,
                "output": text,
                "finish": choice["finish_reason"],
                "seconds": time.monotonic() - start,
                "usage": usage,
                "cost": cost(
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                ),
                "review": None,
            }

            try:
                score = json.loads(text)

                if choice["finish_reason"] != "stop":
                    raise ValueError("Incomplete judgment")

                if not score["reason"].strip():
                    raise ValueError("Missing explanation")

                for k in properties:
                    if k != "reason":
                        if type(score[k]) != int or score[k] not in (0, 1, 2):
                            raise ValueError("Invalid score")

                for i, fact in enumerate(facts):
                    fact["score"] = score[f"fact_{i + 1}"]

                for k in AXES:
                    review[k] = score[k]

                review["reason"] = score["reason"]
                review["reviewer"] = "LLM " + model
                review["origin"] = "local_model"

                raw_row["review"] = review

            except (ValueError, TypeError, KeyError) as e:
                raw_row["error"] = type(e).__name__

            out.write(packed(raw_row) + "\n")
            out.flush()

            raw.append(raw_row)

    by_key = {}

    for r in raw:
        by_key[(r["case_id"], r["attempt"])] = r["review"]

    edited = read(path / "review.jsonl")

    for i, r in enumerate(edited):
        if not r["reviewer"] or r.get("origin") == "local_model":
            key = (r["case_id"], r["attempt"])
            review = by_key.get(key)

            if review:
                edited[i] = review

    tmp = path / "review.tmp"

    with tmp.open("w") as f:
        for r in edited:
            f.write(packed(r) + "\n")

    tmp.replace(path / "review.jsonl")

    judge_manifest = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 1024,
        "structured_output": "json_schema",
        "calls": len(raw),
        "seconds": sum(r["seconds"] for r in raw),
        "input_tokens": sum(r["usage"]["prompt_tokens"] for r in raw),
        "output_tokens": sum(r["usage"]["completion_tokens"] for r in raw),
        "cost": None,
    }

    (path / "judge-manifest.json").write_text(
        packed(judge_manifest)
    )

    summarize(path)


def review_sample(paths):
    pool = []

    for path in paths:
        ratings = read(path / "judge.jsonl")

        by_id = {}

        for r in ratings:
            by_id[(r["case_id"], r["attempt"])] = r

        attempts = read(path / "attempts.jsonl")

        for a in attempts:
            r = by_id[(a["case_id"], a["attempt"])]
            v = r["review"]

            other = by_id.get(
                (a["case_id"], 3 - a["attempt"]), {}
            ).get("review")

            if not v:
                reason = "Отсутствует оценка судьи"

            elif a["checks"]["issues"] and all(v[k] == 2 for k in AXES):
                reason = "Расхождение с автоматическими проверками"

            elif other and any(other[k] != v[k] for k in AXES):
                reason = "Разные оценки при повторе"

            else:
                reason = "Ручная проверка"

            pool.append({
                "config": a["config"],
                "case_id": a["case_id"],
                "attempt": a["attempt"],
                "category": a["category"],
                "selection": reason,
                "evidence": r["input"],
                "model_review": v,
                "human_reviewer": "",
                "human_scores": None,
                "agree": None,
                "human_reason": "",
            })

    selected = []

    for row in pool:
        if row["model_review"] is None:
            selected.append(row)

    for row in pool:
        if len(selected) >= 12:
            break

        if row["selection"] in (
            "Расхождение с автоматическими проверками",
            "Разные оценки при повторе",
        ):
            selected.append(row)

    groups = {
        (r["config"], r["category"])
        for r in selected
    }

    for row in pool:
        if len(selected) >= 12:
            break

        group = (row["config"], row["category"])

        if group not in groups:
            selected.append(row)
            groups.add(group)

    for row in pool:
        if len(selected) >= 12:
            break

        if row not in selected:
            selected.append(row)

    dest = Path("results/release/human-review.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        for r in read(dest):
            if r["human_reviewer"]:
                raise SystemExit("Human review already exists")

    with dest.open("w") as f:
        for r in selected:
            f.write(packed(r) + "\n")


def apply_human(paths):
    sample = read(Path("results/release/human-review.jsonl"))

    for path in paths:
        manifest = json.loads(
            (path / "manifest.json").read_text()
        )

        name = manifest["config"]["name"]
        rows = read(path / "review.jsonl")

        by_key = {}

        for r in rows:
            by_key[(r["case_id"], r["attempt"])] = r

        for item in sample:
            if item["config"] != name:
                continue

            if not item["human_reviewer"] or not item["human_reason"]:
                continue

            if type(item["agree"]) is not bool:
                continue

            key = (item["case_id"], item["attempt"])
            r = by_key[key]

            if item["agree"]:
                if not item["model_review"]:
                    raise ValueError("Manual scores required")

                r.update(item["model_review"])

            else:
                grades = item["human_scores"]

                if not isinstance(grades, dict):
                    raise ValueError("Missing manual scores")

                if len(grades.get("facts", [])) != len(r["facts"]):
                    raise ValueError("Incorrect number of fact scores")

                values = grades["facts"] + [grades[k] for k in AXES]

                for value in values:
                    if type(value) != int or value not in (0, 1, 2):
                        raise ValueError("Scores must be 0, 1 or 2")

                for fact, value in zip(r["facts"], grades["facts"]):
                    fact["score"] = value

                for k in AXES:
                    r[k] = grades[k]

            r["origin"] = "human"
            r["reviewer"] = item["human_reviewer"]
            r["reason"] = item["human_reason"]

        tmp = path / "review.tmp"

        with tmp.open("w") as f:
            for r in rows:
                f.write(packed(r) + "\n")

        tmp.replace(path / "review.jsonl")

        summarize(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["score", "sample", "apply"],
    )
    parser.add_argument("runs", nargs="+", type=Path)

    args = parser.parse_args()

    if args.action == "sample":
        review_sample(args.runs)

    elif args.action == "apply":
        apply_human(args.runs)

    else:
        for path in args.runs:
            score_run(path)
