import json
from pathlib import Path
from psycopg.types.json import Jsonb
from app.db import db, init_db
from app.rag import index_document


def seed():
    state = json.loads(Path("data/service_state.json").read_text())

    init_db()

    with db() as c:
        for account in state["accounts"]:
            c.execute(
                "INSERT INTO accounts VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (account["tenant_id"], Jsonb(account)),
            )

        for status in state["service_statuses"]:
            c.execute(
                "INSERT INTO statuses VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (status["service_id"], status["region"], Jsonb(status)),
            )

        for ticket in state["tickets"]:
            c.execute(
                "INSERT INTO tickets VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (
                    ticket["ticket_id"],
                    ticket["tenant_id"],
                    ticket["user_id"],
                    Jsonb(ticket),
                ),
            )

        for line in Path("data/knowledge.jsonl").read_text().splitlines():
            index_document(c, json.loads(line))


if __name__ == "__main__":
    seed()
