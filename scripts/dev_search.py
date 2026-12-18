import json
from pathlib import Path
from app.contracts import Identity
from app.rag import search
from app.config import cfg
from app.db import packed


def main():
    state = json.loads(Path("data/service_state.json").read_text())

    identities = {}

    for user in state["identities"]:
        identities[user["user_id"]] = Identity(**user)

    rows = []

    lines = Path("data/cases_dev.jsonl").read_text().splitlines()

    for line in lines:
        case = json.loads(line)

        for i, step in enumerate(case["steps"]):
            if step["operation"] != "message":
                continue

            expected = step.get("expected_sources")

            if not expected and i == 0:
                expected = case.get("required_retrieved_documents")

            if not expected:
                continue

            for mode in ("vector", "hybrid"):
                hits, index = search(
                    step["text"],
                    identities[step["user_id"]],
                    mode,
                )

                found = [r["document_id"] for r in hits]

                hit = bool(set(found) & set(expected))
                all_sources = set(expected) <= set(found)

                rows.append({
                    "case": case["case_id"],
                    "query": step["text"],
                    "mode": mode,
                    "top": found,
                    "expected": expected,
                    "hit": hit,
                    "all_sources": all_sources,
                    "index": index,
                    "k": cfg.k,
                })

    dest = Path("results/dev/retrieval.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)

    with dest.open("w") as f:
        for row in rows:
            f.write(packed(row) + "\n")

    for mode in ("vector", "hybrid"):
        items = [r for r in rows if r["mode"] == mode]

        hits = sum(r["hit"] for r in items)
        all_sources = sum(r["all_sources"] for r in items)

        print(mode, len(items), hits, all_sources)


if __name__ == "__main__":
    main()
