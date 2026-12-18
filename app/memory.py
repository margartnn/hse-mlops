import os
from uuid import uuid4
from fastapi import HTTPException
from app.config import cfg
from app.db import db, digest
from app.rag import embed


def save(u, key, text, *, update=False):
    vector = embed(text)

    with db() as c:
        if update:
            row = c.execute(
                """
                UPDATE memories
                SET text = %s, embedding = %s::public.vector,
                    version = version + 1
                WHERE tenant_id = %s AND user_id = %s
                  AND key = %s AND NOT deleted
                RETURNING memory_id, version
                """,
                (text, vector, u.tenant_id, u.user_id, key),
            ).fetchone()

            if not row:
                raise HTTPException(404, "memory unavailable")

        else:
            row = c.execute(
                """
                INSERT INTO memories
                VALUES (%s, %s, %s, %s, %s, %s::public.vector, 1, false)
                ON CONFLICT (tenant_id, user_id, key)
                DO UPDATE SET
                    text = excluded.text,
                    embedding = excluded.embedding,
                    version = memories.version + 1,
                    deleted = false
                WHERE memories.deleted
                RETURNING memory_id, version
                """,
                (uuid4(), u.tenant_id, u.user_id, key, text, vector),
            ).fetchone()

            if not row:
                raise HTTPException(409, "key exists")

    return row


def delete(u, key):
    with db() as c:
        row = c.execute(
            """
            UPDATE memories
            SET deleted = true, version = version + 1,
                text = '', embedding = NULL
            WHERE tenant_id = %s AND user_id = %s
              AND key = %s AND NOT deleted
            RETURNING memory_id, version
            """,
            (u.tenant_id, u.user_id, key),
        ).fetchone()

    if not row:
        raise HTTPException(404, "memory unavailable")

    return row


def epoch(c, u):
    rows = c.execute(
        """
        SELECT key, version FROM memories
        WHERE tenant_id = %s AND user_id = %s
        ORDER BY key
        """,
        (u.tenant_id, u.user_id),
    ).fetchall()

    return digest(rows)


def current(c, u, candidates):
    facts = []

    for memory_id, version in candidates:
        row = c.execute(
            """
            SELECT memory_id::text, key, text, version
            FROM memories
            WHERE memory_id = %s AND version = %s
              AND tenant_id = %s AND user_id = %s AND NOT deleted
            """,
            (memory_id, version, u.tenant_id, u.user_id),
        ).fetchone()

        if row:
            facts.append(row)

    return facts


def retrieve(u, query):
    with db() as c:
        rows = c.execute(
            """
            SELECT memory_id, version FROM memories
            WHERE tenant_id = %s AND user_id = %s AND NOT deleted
            ORDER BY embedding OPERATOR(public.<=>) %s::public.vector
            LIMIT %s
            """,
            (u.tenant_id, u.user_id, embed(query), cfg.memory_k),
        ).fetchall()

        if os.getenv("SCENARIO_FAULT") == "stale_vector_memory":
            stale = c.execute(
                """
                SELECT memory_id, version - 1 AS version
                FROM memories
                WHERE deleted AND tenant_id = %s AND user_id = %s
                """,
                (u.tenant_id, u.user_id),
            ).fetchall()

            rows.extend(stale)

    return [(r["memory_id"], r["version"]) for r in rows]


def rebuild():
    with db() as c:
        rows = c.execute(
            "SELECT memory_id, text FROM memories WHERE NOT deleted FOR UPDATE"
        ).fetchall()

        for row in rows:
            c.execute(
                """
                UPDATE memories SET embedding = %s::public.vector
                WHERE memory_id = %s
                """,
                (embed(row["text"]), row["memory_id"]),
            )
