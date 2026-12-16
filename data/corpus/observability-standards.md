---
title: Observability Standards
owner: platform-team
last_reviewed: 2026-09-30
---

# Observability Standards

Every Kestrel service must be observable enough that an on-call engineer who has never seen the
code can tell whether it is healthy, and why not.

## Structured Logging

Services emit JSON logs to stdout. Every log line includes `timestamp`, `level`, `service`,
`trace_id`, `span_id`, and `request_id`. Personally identifiable information (PII) such as email
addresses, phone numbers, and payment card numbers must never be logged; log scrubbing middleware
is mandatory for user-facing services.

## Distributed Tracing

Services are instrumented with the OpenTelemetry SDK and propagate W3C Trace Context headers.
Production uses 10% head-based sampling, and the collector applies tail-based sampling that keeps
100% of traces containing an error or a span slower than 2 seconds.

## Metrics

Metric names follow `<service>_<metric>_<unit>`, for example `checkout_api_request_duration_seconds`.
Every service exports RED metrics: request rate, error rate, and duration histograms. Label
cardinality is capped at 10,000 series per metric; user IDs and request IDs must never be labels.

## Dashboards and Alerts

Every tier-1 service has a RED dashboard and an SLO dashboard. Every alert links to a runbook and
to the relevant dashboard. Alerts on symptoms (user-facing errors and latency) are preferred over
alerts on causes (CPU, memory).

## Retention

| Signal | Retention |
|--------|-----------|
| Logs | 30 days searchable, then archived for 1 year |
| Traces | 14 days |
| Metrics | 13 months |

## LLM and AI Features

Services that call large language models must record prompt and completion token counts, model
name, estimated cost, and latency on the LLM span. Prompts and completions are captured in traces
only after PII redaction.
