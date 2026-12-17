import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from time import monotonic

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

current_usage = ContextVar("current_usage", default=None)


@lru_cache(maxsize=1)
def tracer():
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        return trace.get_tracer("nimbusdesk")
    provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=3)))
    return provider.get_tracer("nimbusdesk")


def elapsed(start):
    return round((monotonic() - start) * 1000)


@contextmanager
def span(name, **attrs):
    with tracer().start_as_current_span(name, record_exception=False, set_status_on_exception=False) as trace_span:
        for key, value in attrs.items():
            if value is not None:
                trace_span.set_attribute(key, value)
        try:
            yield trace_span
        except BaseException as error:
            trace_span.set_attribute("error.type", type(error).__name__)
            trace_span.set_status(Status(StatusCode.ERROR))
            raise


def model_metrics(trace_span, payload):
    usage = current_usage.get()
    for field, source in (("input_tokens", "prompt_eval_count"), ("output_tokens", "eval_count")):
        count = payload.get(source)
        if isinstance(count, int):
            trace_span.set_attribute(f"llm.{field}", count)
            if usage is not None:
                usage[field] = usage.get(field, 0) + count
    for key in ("load_duration", "prompt_eval_duration", "eval_duration"):
        if isinstance(payload.get(key), int):
            trace_span.set_attribute(f"llm.{key}_ns", payload[key])


@contextmanager
def model_span(name, payload, *, version):
    usage = current_usage.get()
    if usage is not None:
        usage["llm_calls"] = usage.get("llm_calls", 0) + 1
    with span(
        f"llm.{name}", model=payload["model"], prompt_version=version,
        max_output_tokens=payload["options"]["num_predict"],
        temperature=payload["options"]["temperature"],
        cost_status="local_compute",
    ) as trace_span:
        yield trace_span
