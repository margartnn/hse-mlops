
import hashlib
import json
import os
import re
from pathlib import Path
import psycopg
from psycopg.rows import dict_row


def db(*, autocommit=False):
    schema = os.getenv("DB_SCHEMA", "public")

    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema):
        raise ValueError("invalid DB_SCHEMA")

    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row,
        autocommit=autocommit,
        connect_timeout=3,
        options=f"-c search_path={schema} -c statement_timeout=6000 -c lock_timeout=4000",
    )


def init_db():
    with db() as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext(current_schema()))")
        c.execute(Path("app/schema.sql").read_text())


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()
