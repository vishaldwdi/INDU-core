"""
Vendor-neutral OpenTelemetry and OpenInference telemetry instrumentation.

Enforces privacy-by-default (scrubbing raw payloads unless explicitly opted in)
and exports traces to local Arize Phoenix OSS or remote collectors (e.g., Langfuse Cloud).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

# Graceful optional SDK imports for pure API or offline environments
try:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    HAS_SDK = True
except ImportError:
    Resource = None
    TracerProvider = None
    BatchSpanProcessor = None
    SimpleSpanProcessor = None
    HAS_SDK = False

try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
except ImportError:
    OTLPSpanExporter = None


TRACER_NAME = "indu_eval.harness"
_INITIALIZED = False


def setup_telemetry(
    endpoint: str = "http://127.0.0.1:6006/v1/traces",
    service_name: str = "indu-core-eval",
    use_simple_processor: bool = False,
) -> trace.Tracer:
    """Initialize OpenTelemetry tracer provider with OTLP HTTP exporter."""
    global _INITIALIZED

    if HAS_SDK and TracerProvider is not None:
        try:
            provider = TracerProvider(
                resource=Resource.create({"service.name": service_name, "service.version": "0.1.0"})
            )
            if OTLPSpanExporter is not None and endpoint:
                exporter = OTLPSpanExporter(endpoint=endpoint)
                processor = SimpleSpanProcessor(exporter) if use_simple_processor else BatchSpanProcessor(exporter)
                provider.add_span_processor(processor)
            trace.set_tracer_provider(provider)
        except Exception:
            pass  # Fallback gracefully if endpoint unreachable

    _INITIALIZED = True
    return trace.get_tracer(TRACER_NAME)


def get_tracer() -> trace.Tracer:
    """Get active tracer instance."""
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def eval_span(
    name: str,
    span_kind: str = "CHAIN",
    attributes: Optional[Dict[str, Any]] = None,
    record_payloads: bool = False,
    tracer: Optional[trace.Tracer] = None,
) -> Generator[Span, None, None]:
    """Context manager for structured evaluation spans adhering to OpenInference conventions.

    Parameters:
        name: Name of the operation (e.g. 'archival_retrieval', 'socratic_guardrail')
        span_kind: OpenInference kind ('RETRIEVER', 'LLM', 'GUARDRAIL', 'EVALUATOR', 'CHAIN')
        attributes: Metadata attributes to record on the span
        record_payloads: If False (default), scrubs sensitive raw text / document content
        tracer: Optional custom tracer
    """
    active_tracer = tracer or get_tracer()
    attrs = dict(attributes or {})

    # Set OpenInference span kind convention
    attrs["openinference.span.kind"] = span_kind

    # Privacy filter: strip raw prompt/response/chunk content if privacy enabled
    if not record_payloads:
        filtered_attrs = {}
        for k, v in attrs.items():
            if k.lower() in (
                "input.value",
                "output.value",
                "llm.prompt",
                "llm.response",
                "chunk.content",
                "document.text",
            ):
                # Replace with content length to preserve observability without data leakage
                filtered_attrs[f"{k}.length"] = len(str(v))
            else:
                filtered_attrs[k] = v
        attrs = filtered_attrs

    with active_tracer.start_as_current_span(name, record_exception=False) as span:
        for k, v in attrs.items():
            if v is not None:
                span.set_attribute(k, v)
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            try:
                span.record_exception(exc)
            except Exception:
                pass
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


def get_current_trace_id() -> Optional[str]:
    """Return current 128-bit hex trace ID or None if span not active."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx and ctx.trace_id != 0:
        return f"{ctx.trace_id:032x}"
    return None
