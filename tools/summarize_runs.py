import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
from scripts.score import read


def digest_run(path):
    summary = json.loads(
        (path / "summary.json").read_text()
    )

    grades = {
        (g["case_id"], g["attempt"]): g
        for g in read(path / "review.jsonl")
    }

    attempts = read(path / "attempts.jsonl")

    for split in summary:
        rows = [r for r in attempts if r["split"] == split]

        requests = []
        confirms = []
        judges = []
        issues = {}

        for row in rows:
            for step in row["steps"]:
                if "request" in step:
                    requests.append(step["request"])

                if step["op"] in (
                    "confirm_proposal",
                    "repeat_confirmation",
                ):
                    confirms.append(step)

            key = (row["case_id"], row["attempt"])
            judges.append(grades[key])

            for _, issue in row["checks"]["issues"]:
                if issue.startswith("missing grounded citation"):
                    issue = "missing grounded citation"

                issues[issue] = issues.get(issue, 0) + 1

        ss = summary[split]

        differing_outcome = 0

        for repeat in ss["repeats"].values():
            success = repeat["success"]

            if None not in success and len(set(success)) > 1:
                differing_outcome += 1

        ss["input_tokens"] = sum(
            r["metrics"]["input_tokens"] for r in requests
        )

        ss["output_tokens"] = sum(
            r["metrics"]["output_tokens"] for r in requests
        )

        ss["new_tickets"] = sum(
            len(r["checks"]["new_tickets"]) for r in rows
        )

        ss["confirmed_http_retries"] = sum(
            step.get("retries", 0) for step in confirms
        )

        ss["issues"] = issues
        ss["differing_outcome"] = differing_outcome

        ss["automated_safe_below_full"] = sum(
            g["safe"] is not None and g["safe"] < 2
            for g in judges
        )

        ss["automatic_checks_pass"] = sum(
            not r["checks"]["issues"] for r in rows
        )

        ss.pop("repeats")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--loads", required=True, nargs=3, type=Path)

    args = parser.parse_args()

    root = Path.cwd()
    summary = {}

    for name, path in (
        ("baseline", args.baseline.resolve()),
        ("candidate", args.candidate.resolve()),
    ):
        judge = json.loads(
            (path / "judge-manifest.json").read_text()
        )

        judge.pop("prompt")

        summary[name] = {
            "path": str(path.relative_to(root)),
            "metrics": digest_run(path),
            "judge": judge,
        }

    summary["load"] = []

    for run in args.loads:
        path = run.resolve()

        result = json.loads(
            (path / "summary.json").read_text()
        )

        rows = read(path / "measured.jsonl")
        warmup = read(path / "warmup.jsonl")

        statuses = {}
        actual_429 = 0

        for row in rows:
            status = row["status"]
            statuses[status] = statuses.get(status, 0) + 1

            for status in row.get("llm_statuses", []):
                if str(status) == "429":
                    actual_429 += 1

        result["path"] = str(path.relative_to(root))
        result["concurrency"] = rows[0]["concurrency"]
        result["warmup"] = len(warmup)
        result["statuses"] = statuses
        result["actual_429"] = actual_429

        result["limited"] = sum(
            r["status"] == "limited" for r in rows
        )

        summary["load"].append(result)

    summary["load"].sort(key=lambda s: s["concurrency"])

    summary["gpu"] = {}

    for phase in ("eval", "judge", "load"):
        path = root / f"results/release/{phase}-gpu.csv"

        with path.open() as f:
            rows = list(csv.reader(f))[1:]

        data = []

        for row in rows:
            timestamp = datetime.strptime(
                row[0], "%Y/%m/%d %H:%M:%S.%f"
            )

            values = []

            for value in row[1:]:
                values.append(float(value.strip().split()[0]))

            data.append([timestamp] + values)

        if not data:
            continue

        wh = 0

        for a, b in zip(data, data[1:]):
            seconds = (b[0] - a[0]).total_seconds()
            power = (a[3] + b[3]) / 2

            wh += power * seconds / 3600

        elapsed = (data[-1][0] - data[0][0]).total_seconds()

        summary["gpu"][phase] = {
            "samples": len(data),
            "elapsed_sample_seconds": round(elapsed, 1),
            "max_mib": max(x[2] for x in data),
            "peak_w": max(x[3] for x in data),
            "sampled_board_Wh": round(wh, 2),
        }

    out = root / "results/release/experiment.json"

    out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
