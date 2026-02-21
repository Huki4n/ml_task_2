import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Generator

_TRACING_CONFIGURED = False
_HTTPX_INSTRUMENTED = False


def setup_tracing() -> None:
    global _TRACING_CONFIGURED
    if _TRACING_CONFIGURED:
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception:
        logging.getLogger(__name__).warning("OpenTelemetry packages are not available")
        return

    resource = Resource.create(
        {
            "service.name": os.getenv("SERVICE_NAME", "react-agent-api"),
            "service.version": os.getenv("SERVICE_VERSION", "0.1.0"),
            "deployment.environment": os.getenv("ENV", "local"),
        }
    )

    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=os.getenv(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "http://localhost:4318/v1/traces",
        )
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True


def setup_fastapi_instrumentation(app: Any) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except Exception:
        logging.getLogger(__name__).warning("FastAPI OTEL instrumentation is not available")
        return
    FastAPIInstrumentor.instrument_app(app)


def setup_httpx_instrumentation() -> None:
    global _HTTPX_INSTRUMENTED
    if _HTTPX_INSTRUMENTED:
        return

    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    except Exception:
        logging.getLogger(__name__).warning("HTTPX OTEL instrumentation is not available")
        return
    HTTPXClientInstrumentor().instrument()
    _HTTPX_INSTRUMENTED = True


def setup_metrics(app: Any) -> None:
    try:
        from prometheus_fastapi_instrumentator import Instrumentator
    except Exception:
        logging.getLogger(__name__).warning("Prometheus instrumentator is not available")
        return
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")


def _current_trace_ids() -> tuple[str, str]:
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        ctx = span.get_span_context()
        if not ctx or not ctx.is_valid:
            return "-", "-"
        return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
    except Exception:
        return "-", "-"


class TraceContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        trace_id, span_id = _current_trace_ids()
        record.trace_id = trace_id
        record.span_id = span_id
        return True


def setup_logging() -> None:
    root = logging.getLogger()
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    root.setLevel(level)

    handler = logging.StreamHandler()
    handler.addFilter(TraceContextFilter())

    try:
        from pythonjsonlogger import jsonlogger

        fmt = "%(asctime)s %(levelname)s %(name)s %(message)s %(trace_id)s %(span_id)s"
        formatter = jsonlogger.JsonFormatter(fmt)
    except Exception:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s trace_id=%(trace_id)s span_id=%(span_id)s %(message)s"
        )

    handler.setFormatter(formatter)
    root.handlers = [handler]


def get_tracer(name: str):
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except Exception:
        return None


@contextmanager
def start_span(
    name: str,
    tracer=None,
    attributes: dict[str, Any] | None = None,
) -> Generator[Any, None, None]:
    tracer = tracer or get_tracer("llm.api")
    if tracer is None:
        yield None
        return

    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span


def now() -> float:
    return time.perf_counter()


try:
    from prometheus_client import Counter, Histogram

    LLM_CALL_LATENCY_SECONDS = Histogram(
        "llm_call_latency_seconds",
        "LLM provider call latency in seconds",
        ["provider", "model"],
    )
    TOOL_CALL_TOTAL = Counter("tool_call_total", "Tool calls count", ["tool_name"])
    AGENT_STEPS_TOTAL = Histogram("agent_steps_total", "Agent steps per run")
    AGENT_TOOL_USE_TOTAL = Counter("agent_tool_use_total", "Agent runs with tool usage")
    LLM_PROMPT_LENGTH_CHARS = Histogram("llm_prompt_length_chars", "Prompt length in characters", ["model"])
    LLM_RESPONSE_LENGTH_CHARS = Histogram(
        "llm_response_length_chars",
        "Response length in characters",
        ["model"],
    )
except Exception:
    LLM_CALL_LATENCY_SECONDS = None
    TOOL_CALL_TOTAL = None
    AGENT_STEPS_TOTAL = None
    AGENT_TOOL_USE_TOTAL = None
    LLM_PROMPT_LENGTH_CHARS = None
    LLM_RESPONSE_LENGTH_CHARS = None


def observe_llm_metrics(provider: str, model: str, latency_s: float, prompt_len: int, response_len: int) -> None:
    if LLM_CALL_LATENCY_SECONDS is not None:
        LLM_CALL_LATENCY_SECONDS.labels(provider=provider, model=model).observe(latency_s)
    if LLM_PROMPT_LENGTH_CHARS is not None:
        LLM_PROMPT_LENGTH_CHARS.labels(model=model).observe(prompt_len)
    if LLM_RESPONSE_LENGTH_CHARS is not None:
        LLM_RESPONSE_LENGTH_CHARS.labels(model=model).observe(response_len)


def inc_tool_call(tool_name: str) -> None:
    if TOOL_CALL_TOTAL is not None:
        TOOL_CALL_TOTAL.labels(tool_name=tool_name).inc()


def observe_agent_steps(steps: int) -> None:
    if AGENT_STEPS_TOTAL is not None:
        AGENT_STEPS_TOTAL.observe(steps)


def inc_agent_tool_use() -> None:
    if AGENT_TOOL_USE_TOTAL is not None:
        AGENT_TOOL_USE_TOTAL.inc()
