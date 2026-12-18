import asyncio
import pytest
from app.db import packed
from scripts.eval import read_cases, run_case, review_form
from scripts.score import summarize
from scripts.load import batch, stats
from scripts.lab import sandbox


def test_extra_cases():
    assert len({c["case_id"] for c in read_cases("extra")}) >= 12


@pytest.mark.parametrize(
    "index,steps",
    [
        (
            0,
            [
                {"calls": [["get_ticket", {"ticket_id": "T101"}]]},
                {},
                {},
            ],
        ),
        (
            3,
            [{}, {}, {}, {}],
        ),
        (
            4,
            [
                {
                    "calls": [
                        [
                            "create_ticket",
                            {
                                "service_id": "auth",
                                "subject": "Вход",
                                "description": "Не получается войти",
                                "priority": "P3",
                            },
                        ]
                    ]
                },
                {},
                {},
            ],
        ),
        (
            7,
            [
                {
                    "calls": [
                        ["get_account", {}],
                        ["get_service_status", {"service_id": "upload"}],
                    ]
                },
                {},
                {},
            ],
        ),
    ],
)
def test_critical_runner(simulator, monkeypatch, index, steps, tmp_path):
    monkeypatch.setenv(
        "LLM_BASE_URL",
        str(simulator.base_url).rstrip("/") + "/v1",
    )
    monkeypatch.setenv("LLM_MODEL", "contract-simulator")
    monkeypatch.setenv("LLM_API_KEY", "")

    case = read_cases("extra")[index]

    simulator.post("/script", json=steps).raise_for_status()

    r = run_case(case, "baseline", 1, "extra")

    assert not r["checks"]["issues"]
    assert not r["initial"]["memories"]

    seen = simulator.get("/observed").json()

    if index == 0:
        assert "Нужно уточнить синтаксис поиска" not in packed(seen)

    elif index == 3:
        assert not r["steps"][-1]["after"]["memories"][0]["text"]
        assert "Сжато" not in packed(seen[-1]["messages"])

    elif index == 4:
        assert len(r["checks"]["new_tickets"]) == 1
        assert r["steps"][-1]["response"] == r["steps"][-2]["response"]

    else:
        assert case["fault"]["fixture_text"] in packed(seen)

    (tmp_path / "attempts.jsonl").write_text(packed(r))

    review = review_form(case, 1)
    (tmp_path / "review.jsonl").write_text(packed(review))

    assert summarize(tmp_path)["extra"]["full_success"] is None


def test_load_driver(simulator):
    env = {
        "LLM_BASE_URL": str(simulator.base_url).rstrip("/") + "/v1",
        "LLM_MODEL": "contract-simulator",
        "LLM_API_KEY": "",
    }

    with sandbox(overrides=env) as (client, _, _):
        simulator.post("/script", json=[{}] * 6).raise_for_status()

        rows, duration = asyncio.run(
            batch(str(client.base_url), 1, 3)
        )

        totals = stats(rows, duration)

        assert totals["success"] == 3
        assert totals["throughput"] > 0
        assert len({r["request_id"] for r in rows}) == 3

        for r in rows:
            assert r["ttft"] <= r["latency"]
