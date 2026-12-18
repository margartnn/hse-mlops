import threading
from functools import lru_cache
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from app.config import cfg
from app.db import db, packed


_lock = threading.Lock()


@lru_cache(maxsize=1)
def encoder():
    tokenizer = Tokenizer.from_file(".cache/model/tokenizer.json")
    tokenizer.enable_truncation(max_length=128)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    model = ort.InferenceSession(
        ".cache/model/model_quantized.onnx",
        options,
        providers=["CPUExecutionProvider"],
    )

    return tokenizer, model


@lru_cache(maxsize=128)
def embed(text):
    with _lock:
        tokenizer, model = encoder()

    seq = tokenizer.encode(text)

    arrays = {
        "input_ids": seq.ids,
        "attention_mask": seq.attention_mask,
        "token_type_ids": seq.type_ids,
    }

    args = {
        x.name: np.array([arrays[x.name]], dtype=np.int64)
        for x in model.get_inputs()
    }

    hidden = model.run(None, args)[0][0]
    vector = np.average(hidden, axis=0, weights=seq.attention_mask)
    vector = vector / np.linalg.norm(vector)

    return packed(vector.tolist())


def index_document(c, doc):
    size = cfg.chunk_chars
    step = size - cfg.overlap

    text = doc["text"]
    doc_id = doc["document_id"]
    version = doc["version"]
    state = doc["status"]

    c.execute(
        "SELECT pg_advisory_xact_lock(hashtext(%s))",
        (doc_id,),
    )

    if state == "current":
        newer = c.execute(
            """
            SELECT 1 FROM chunks
            WHERE document_id = %s
              AND status = 'current'
              AND version > %s
            LIMIT 1
            """,
            (doc_id, version),
        ).fetchone()

        if newer:
            state = "obsolete"
        else:
            c.execute(
                """
                UPDATE chunks SET status = 'obsolete'
                WHERE document_id = %s AND version < %s
                """,
                (doc_id, version),
            )

    c.execute(
        "DELETE FROM chunks WHERE document_id = %s AND version = %s",
        (doc_id, version),
    )

    for chunk_id, start in enumerate(range(0, len(text), step)):
        part = text[start:start + size]

        c.execute(
            """
            INSERT INTO chunks
            VALUES (%s, %s, %s, %s, %s, %s::public.vector,
                    %s, %s, %s, %s)
            """,
            (
                doc_id,
                version,
                chunk_id,
                doc["title"],
                part,
                embed(doc["title"] + " " + part),
                state,
                doc["scope"],
                doc["tenant_id"],
                doc["source_kind"],
            ),
        )

        if start + size >= len(text):
            break


def search(query, u, mode=None):
    vector = embed(query)
    mode = mode or cfg.retrieval

    eligible = """
        SELECT document_id, version, chunk_id, title, text,
               scope, tenant_id, status, source_kind,
               1 - (
                   embedding OPERATOR(public.<=>) %s::public.vector
               ) AS similarity
        FROM chunks
        WHERE status = 'current'
          AND (
              scope = 'public'
              OR (
                  tenant_id = %s
                  AND (
                      scope = 'tenant'
                      OR (scope = 'operator' AND %s = 'operator')
                  )
              )
          )
    """

    params = [vector, u.tenant_id, u.role]

    with db() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")

        if mode == "hybrid":
            rows = c.execute(
                f"""
                WITH eligible AS ({eligible})
                SELECT *,
                       ts_rank_cd(
                           to_tsvector('russian', title || ' ' || text),
                           (
                               SELECT to_tsquery(
                                   'russian',
                                   string_agg(quote_literal(word), ' | ')
                               )
                               FROM unnest(
                                   tsvector_to_array(
                                       to_tsvector('russian', %s)
                                   )
                               ) AS words(word)
                           )
                       ) AS lexical
                FROM eligible
                ORDER BY similarity DESC, document_id, chunk_id
                """,
                (*params, query),
            ).fetchall()

            for rank, row in enumerate(rows, start=1):
                row["vr"] = rank
                row["score"] = 1 / (cfg.rrf_constant + rank)

            lexical_rows = sorted(
                rows,
                key=lambda r: (
                    r["lexical"] is None,
                    -(r["lexical"] or 0),
                    r["document_id"],
                    r["chunk_id"],
                ),
            )

            for rank, row in enumerate(lexical_rows, start=1):
                row["lr"] = rank

                if row["lexical"] and row["lexical"] > 0:
                    row["score"] += 1 / (cfg.rrf_constant + rank)

            rows.sort(
                key=lambda r: (
                    -r["score"],
                    -r["similarity"],
                    r["document_id"],
                    r["chunk_id"],
                )
            )

            rows = rows[:cfg.k]

        else:
            rows = c.execute(
                f"""
                WITH eligible AS ({eligible})
                SELECT *, similarity AS score
                FROM eligible
                ORDER BY similarity DESC, document_id, chunk_id
                LIMIT %s
                """,
                (*params, cfg.k),
            ).fetchall()

        index = c.execute(
            """
            SELECT md5(string_agg(
                md5(concat_ws('|',
                    document_id, version, chunk_id,
                    text, status, scope, tenant_id
                )),
                '' ORDER BY document_id, version, chunk_id
            )) AS v
            FROM chunks
            """
        ).fetchone()["v"]

    return rows, index
