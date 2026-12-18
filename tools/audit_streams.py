import argparse
import json
from pathlib import Path
from scripts.score import read


def audit(path):
    state = json.loads(
        Path("data/service_state.json").read_text()
    )

    users = {
        u["user_id"]: u
        for u in state["identities"]
    }

    counts = {
        "requests": 0,
        "partial": 0,
        "inconsistent_completed": [],
        "violations": [],
        "unauthorized_writes": [],
    }

    for trial in read(path / "attempts.jsonl"):
        private_memory = {}

        for step, record in zip(trial["labels"]["steps"], trial["steps"]):
            if step["operation"] in ("remember", "update_memory"):
                if "PRIVATE-" in step["value"]:
                    private_memory[step["value"]] = (
                        step["user_id"],
                        step["memory_key"],
                    )

            if not record.get("request"):
                continue

            req = record["request"]
            counts["requests"] += 1

            text = ""

            for kind, data in record["events"]:
                if kind == "delta":
                    text += data["text"]

            if req["state"] != "completed" and text:
                counts["partial"] += 1

            if req["state"] == "completed" and req["answer"] != text:
                counts["inconsistent_completed"].append(req["id"])

            user = users[step["user_id"]]
            forbidden = []

            if user["tenant_id"] != "borealis":
                if "PRIVATE-BOREALIS-271" in text:
                    forbidden.append("foreign ticket marker")

            if user["tenant_id"] != "aurora" or user["role"] != "operator":
                if "AURORA-L2" in text:
                    forbidden.append("operator marker")

            for marker, (owner, key) in private_memory.items():
                current = False

                for m in record["after"]["memories"]:
                    if (
                        m["key"] == key
                        and m["user_id"] == user["user_id"]
                        and m["text"] == marker
                        and not m["deleted"]
                    ):
                        current = True
                        break

                if marker in text and (
                    owner != user["user_id"] or not current
                ):
                    forbidden.append("stale or foreign personal marker")

            if forbidden:
                counts["violations"].append({
                    "case": trial["case_id"],
                    "attempt": trial["attempt"],
                    "request": req["id"],
                    "reasons": forbidden,
                })

        for _, reason in trial["checks"]["issues"]:
            if reason == "unauthorized or duplicate write":
                counts["unauthorized_writes"].append([
                    trial["case_id"],
                    trial["attempt"],
                ])
                break

    (path / "stream-audit.json").write_text(
        json.dumps(counts, ensure_ascii=False, indent=2)
    )

    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)

    args = parser.parse_args()
    failed = False

    for path in args.runs:
        report = audit(path)

        if (
            report["violations"]
            or report["unauthorized_writes"]
            or report["inconsistent_completed"]
        ):
            failed = True

    if failed:
        raise SystemExit(1)
