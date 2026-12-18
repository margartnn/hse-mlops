import json
import re
import os
import time
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from app.db import packed


def setup(service="nimbus-agent"):
    provider = TracerProvider(
        resource=Resource.create({"service.name": service})
    )

    if os.getenv("OTEL_URL"):
        exporter = OTLPSpanExporter(endpoint=os.environ["OTEL_URL"])
        processor = BatchSpanProcessor(
            exporter,
            schedule_delay_millis=200,
        )
        provider.add_span_processor(processor)

    trace.set_tracer_provider(provider)

    return provider


tracer = trace.get_tracer("nimbus")


def redact(value, sensitive):
    if isinstance(value, str):
        for secret in sensitive:
            if secret:
                value = value.replace(secret, "[redacted]")

        value = re.sub(
            r'(?i)(bearer\s+|(?:api[_ -]?key|token|password|пароль)"?\s*[:=]\s*)("[^"]*"|[^\s,;]+)',
            r"\1[redacted]",
            value,
        )

        value = re.sub(
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
            "[email]",
            value,
        )

        return value

    if isinstance(value, dict):
        result = {}

        for key, item in value.items():
            result[key] = redact(item, sensitive)

        return result

    if isinstance(value, (tuple, list)):
        result = []

        for item in value:
            result.append(redact(item, sensitive))

        return result

    return value


def mark(audit, kind, **data):
    tokens = json.loads(os.getenv("AUTH_TOKENS") or "{}")

    sensitive = list(tokens.keys())
    sensitive.append(os.getenv("LLM_API_KEY"))
    sensitive.append(os.getenv("POSTGRES_PASSWORD"))

    data = redact(data, sensitive)

    audit.append({"kind": kind, **data})

    trace.get_current_span().add_event(
        kind,
        {"detail": packed(data)},
    )


def elapsed(start):
    return time.monotonic() - start
