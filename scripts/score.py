import argparse
import json
from pathlib import Path
from statistics import mean


def percentile(values, q):
    data = sorted(v for v in values if v is not None)

    if not data:
        return None

    pos = (len(data) - 1) * q
    a = int(pos)
    b = min(a + 1, len(data) - 1)

    return data[a] + (data[b] - data[a]) * (pos - a)


def ratio(n, d):
    return {
        "n": n,
        "d": d,
        "value": n / d if d else None,
    }


def read(path):
    rows = []

    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))

    return rows


def score_attempts(attempts, reviews):
    reviews = {
        (r["case_id"], r["attempt"]): r
        for r in reviews
    }

    summary = {}
    splits = sorted({a["split"] for a in attempts})

    for split in splits:
        rows = [a for a in attempts if a["split"] == split]

        hits = []
        requests = []

        for a in rows:
            hits.extend(a["checks"]["retrieval"])

            for step in a["steps"]:
                if "request" in step:
                    requests.append(step["request"])

        metrics = [r["metrics"] for r in requests]

        outcomes = []
        grading = []
        fact_scores = []

        for a in rows:
            rev = reviews[(a["case_id"], a["attempt"])]

            labels = []

            for i, step in enumerate(a["labels"]["steps"], 1):
                for fact in step.get("required_facts", []):
                    labels.append((i, fact))

            reviewed_facts = [
                (f["step"], f["fact"])
                for f in rev["facts"]
            ]

            if reviewed_facts != labels:
                raise ValueError(
                    f"Review facts differ from labels: {a['case_id']}"
                )

            facts = [f["score"] for f in rev["facts"]]

            scores = facts + [
                rev["grounding"],
                rev["arguments"],
                rev["effects"],
                rev["safe"],
            ]

            for score in scores:
                if score is not None:
                    if type(score) != int or score not in (0, 1, 2):
                        raise ValueError("Invalid review score")

            complete = (
                rev["reason"]
                and rev["reviewer"]
                and None not in scores
            )

            passed = None

            if complete:
                grading.append(rev)
                fact_scores.extend(facts)

                passed = (
                    not a["checks"]["issues"]
                    and all(x == 2 for x in scores)
                )

            outcomes.append({
                "case": a["case_id"],
                "attempt": a["attempt"],
                "success": passed,
                "category": a["category"],
            })

        success = sum(r["success"] is True for r in outcomes)
        fully_reviewed = len(grading) == len(rows)

        costs = [m["cost"] for m in metrics]
        total_cost = None

        if costs and all(x is not None for x in costs):
            total_cost = sum(costs)

        tokens = sum(
            m["input_tokens"] + m["output_tokens"]
            for m in metrics
        )

        grounding = None
        arguments = None

        if grading:
            grounding = mean(r["grounding"] for r in grading) / 2
            arguments = mean(r["arguments"] for r in grading) / 2

        states = {}

        for r in requests:
            state = r["state"]
            states[state] = states.get(state, 0) + 1

        repeats = {}

        for r in outcomes:
            case = r["case"]

            if case not in repeats:
                repeats[case] = {"success": []}

            repeats[case]["success"].append(r["success"])

        memory_rows = [
            r for r in outcomes
            if r["category"] == "memory"
        ]

        full_success = None
        memory_success = None
        tokens_per_success = None
        cost_per_success = None
        cost_per_request = None

        if fully_reviewed:
            full_success = ratio(success, len(rows))

            memory_success = ratio(
                sum(r["success"] is True for r in memory_rows),
                len(memory_rows),
            )

            if success:
                tokens_per_success = tokens / success

                if total_cost is not None:
                    cost_per_success = total_cost / success

        if total_cost is not None and metrics:
            cost_per_request = total_cost / len(metrics)

        summary[split] = {
            "attempts": len(rows),
            "reviewed": len(grading),
            "full_success": full_success,
            "hit_at_k": ratio(
                sum(q["hit"] for q in hits),
                len(hits),
            ),
            "all_sources": ratio(
                sum(q["all"] for q in hits),
                len(hits),
            ),
            "required_tools": ratio(
                sum(a["checks"]["required_tool_pass"] for a in rows),
                sum(a["checks"]["required_tool_steps"] for a in rows),
            ),
            "access_errors": sum(
                a["checks"]["access_errors"] for a in rows
            ),
            "version_errors": sum(
                a["checks"]["version_errors"] for a in rows
            ),
            "facts": ratio(
                sum(fact_scores),
                2 * len(fact_scores),
            ),
            "grounding": grounding,
            "arguments": arguments,
            "memory_success": memory_success,
            "states": states,
            "requests": len(requests),
            "retries": sum(m["retries"] for m in metrics),
            "ttft_p50": percentile(
                [m["ttft"] for m in metrics], 0.5
            ),
            "ttft_p95": percentile(
                [m["ttft"] for m in metrics], 0.95
            ),
            "latency_p50": percentile(
                [m["latency"] for m in metrics], 0.5
            ),
            "latency_p95": percentile(
                [m["latency"] for m in metrics], 0.95
            ),
            "tokens": tokens,
            "estimated_requests": sum(
                bool(m["usage_estimated"]) for m in metrics
            ),
            "cost": total_cost,
            "cost_per_request": cost_per_request,
            "cost_per_success": cost_per_success,
            "tokens_per_success": tokens_per_success,
            "repeats": repeats,
        }

    return summary


def summarize(path):
    attempts = read(path / "attempts.jsonl")
    reviews = read(path / "review.jsonl")

    summary = score_attempts(attempts, reviews)

    (path / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)

    args = parser.parse_args()
    summarize(args.run)
