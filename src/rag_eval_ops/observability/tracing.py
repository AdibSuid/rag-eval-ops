"""OpenTelemetry tracing wired to Arize Phoenix over OTLP/HTTP.

Spans across the codebase are created with the OTel *API* only (no-ops until a provider is
installed) and annotated with OpenInference semantic conventions
(`openinference.span.kind`, `input.value`, `llm.token_count.*`, `retrieval.documents.*`) so
Phoenix renders agent / LLM / tool / retriever spans natively.

`setup_tracing` installs the global SDK provider once per process. Exporter failures (Phoenix
down) are logged by the BatchSpanProcessor and never fail a request.
"""

from __future__ import annotations

import logging
import threading

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from rag_eval_ops import __version__
from rag_eval_ops.config import Settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_provider: TracerProvider | None = None


def build_provider(settings: Settings, exporter: SpanExporter | None = None) -> TracerProvider:
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.version": __version__,
            "deployment.environment": settings.app_env,
            # Phoenix routes spans to a project by this resource attribute.
            "openinference.project.name": settings.otel_service_name,
        }
    )
    provider = TracerProvider(resource=resource)
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        headers = None
        if settings.phoenix_api_key is not None:
            headers = {"authorization": f"Bearer {settings.phoenix_api_key.get_secret_value()}"}
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint=settings.otel_exporter_otlp_endpoint, headers=headers, timeout=5
                )
            )
        )
    return provider


def setup_tracing(
    settings: Settings, exporter: SpanExporter | None = None
) -> TracerProvider | None:
    """Install the global tracer provider (idempotent). Returns None when tracing is disabled."""
    global _provider
    if not settings.tracing_enabled and exporter is None:
        return None
    with _lock:
        if _provider is None:
            _provider = build_provider(settings, exporter)
            trace.set_tracer_provider(_provider)
            target = "in-process exporter" if exporter else settings.otel_exporter_otlp_endpoint
            log.info("OpenTelemetry tracing enabled -> %s", target)
        return _provider


def shutdown_tracing() -> None:
    if _provider is not None:
        _provider.force_flush(timeout_millis=3000)


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
