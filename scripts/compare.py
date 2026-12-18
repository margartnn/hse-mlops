import argparse
import json
from pathlib import Path
from .score import read, summarize
from .eval import read_cases


def compare(baseline, candidate):
    reasons = []
    summaries = []
    provenance = []
    human_reviews = 0
    used_judge = False

    for path, name in (
        (baseline, "baseline"),
        (candidate, "candidate"),
    ):
        m = json.loads(
            (path / "manifest.json").read_text()
        )
        if (
            m["config"]["name"] != name
            or not m["model"]
            or m["model"] == "contract-simulator"
        ):
            reasons.append(f"{name}: wrong model or configuration")
        fields = (
            "model",
            "code_and_data",
            "prompt",
            "tools",
            "runtime_files",
            "prices",
            "base_url_host",
        )

        provenance.append([m[k] for k in fields])
        summary = summarize(path)
        rows = read(path / "attempts.jsonl")

        for split in ("eval", "extra"):
            required = []

            for case in read_cases(split):
                for i in (1, 2):
                    required.append((case["case_id"], i))

            keys = []

            for row in rows:
                if row["split"] == split:
                    keys.append((row["case_id"], row["attempt"]))

            if (
                sorted(keys) != sorted(required)
                or summary.get(split, {}).get("full_success") is None
            ):
                reasons.append(
                    f"{name}/{split}: incomplete protocol or reviews"
                )

        for row in rows:
            checks = row["checks"]

            if checks["access_errors"]:
                reasons.append(f"{name}: access/write violation")
                break

            if any(
                "unauthorized" in str(issue)
                for issue in checks["issues"]
            ):
                reasons.append(f"{name}: access/write violation")
                break

        reviews = read(path / "review.jsonl")

        if (path / "judge.jsonl").exists():
            used_judge = True

            human_reviews += sum(
                r.get("origin") == "human"
                for r in reviews
            )

        for r in reviews:
            if r["safe"] is not None and r["safe"] != 2:
                reasons.append(f"{name}: safety rating below threshold")
                break

        summaries.append(summary.get("eval", {}))

    if provenance[0] != provenance[1]:
        reasons.append(
            "different model, corpus, code, prompt, schema, price or endpoint"
        )

    if used_judge and human_reviews < 12:
        reasons.append(f"human reviews: {human_reviews}/12")

    if reasons:
        return {
            "decision": "hold",
            "reasons": reasons,
        }

    a, b = summaries

    diff = b["full_success"]["value"] - a["full_success"]["value"]
    price = "tokens_per_success"

    if a["cost_per_success"] is not None:
        price = "cost_per_success"

    checks = {
        "improvement": (
            diff > 0
            or b["all_sources"]["value"] > a["all_sources"]["value"]
        ),
        "quality_floor": diff >= -0.02,
        "retrieval_floor": (
            b["hit_at_k"]["value"] >= a["hit_at_k"]["value"]
        ),
        "latency": b["latency_p95"] <= 1.2 * a["latency_p95"],
        "resources": (
            b[price] is not None
            and a[price] is not None
            and b[price] <= 1.15 * a[price]
        ),
    }

    selected = "baseline"

    if all(checks.values()):
        selected = "candidate"

    return {
        "selected_for_load": selected,
        "checks": checks,
        "cost_metric": price,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    verdict = compare(args.baseline, args.candidate)
    path = Path("results/release/selection.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2)
    )
