from app.db import db, packed


def main():
    with db() as c:
        rows = c.execute(
            """
            SELECT
                config,
                count(*) AS requests,
                avg((state = 'failed')::int)::float8 AS error_rate,
                avg((state = 'cancelled')::int)::float8 AS cancellation_rate,
                avg((state = 'limited')::int)::float8 AS limit_rate,
                avg(((metrics->>'retries')::int > 0)::int)::float8 AS retried_rate,
                sum((metrics->>'calls')::int) AS calls,
                sum((metrics->>'input_tokens')::int) AS input_tokens,
                sum((metrics->>'output_tokens')::int) AS output_tokens,
                percentile_cont(0.5) WITHIN GROUP (
                    ORDER BY (metrics->>'ttft')::float8
                ) AS ttft_p50,
                percentile_cont(0.95) WITHIN GROUP (
                    ORDER BY (metrics->>'latency')::float8
                ) AS latency_p95
            FROM requests
            GROUP BY config
            ORDER BY config
            """
        ).fetchall()

        print(packed(rows))


if __name__ == "__main__":
    main()
