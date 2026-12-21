"""Save native agent telemetry to the run directory."""

import logging
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path

# This official companion package currently does not ship a py.typed marker.
from opentelemetry.instrumentation.logging.handler import (
    LoggingHandler,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    BatchLogRecordProcessor,
    ConsoleLogRecordExporter,
)
from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    ConsoleMetricExporter,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
)
from opentelemetry.trace import Tracer
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings


@contextmanager
def collect_telemetry(directory: Path) -> Generator[Tracer]:
    """Save traces, logs and metrics for one benchmark invocation.

    This owns process-wide Agent instrumentation for the invocation. Use one
    collection context per process; independent benchmark invocations use
    separate processes. Library imports never initialize providers or export.
    """
    target = directory / "telemetry"
    target.mkdir(parents=True, exist_ok=False)
    resource = Resource.create({"service.name": "mam-bench", "mam_bench.run_id": directory.name})
    with ExitStack() as stack:
        traces = stack.enter_context((target / "traces.jsonl").open("a", encoding="utf-8"))
        logs = stack.enter_context((target / "logs.jsonl").open("a", encoding="utf-8"))
        metrics = stack.enter_context((target / "metrics.jsonl").open("a", encoding="utf-8"))
        trace_provider = TracerProvider(resource=resource, shutdown_on_exit=False)
        log_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
        trace_provider.add_span_processor(
            BatchSpanProcessor(
                ConsoleSpanExporter(
                    out=traces, formatter=lambda span: span.to_json(indent=None) + "\n"
                ),
                schedule_delay_millis=1000,
            )
        )
        log_provider.add_log_record_processor(
            BatchLogRecordProcessor(
                ConsoleLogRecordExporter(
                    out=logs,
                    formatter=lambda record: record.to_json(indent=None) + "\n",
                ),
                schedule_delay_millis=1000,
            )
        )
        stack.callback(trace_provider.shutdown)
        stack.callback(log_provider.shutdown)
        metric_reader = PeriodicExportingMetricReader(
            ConsoleMetricExporter(
                out=metrics,
                formatter=lambda data: data.to_json(indent=None) + "\n",
                preferred_temporality={
                    Counter: AggregationTemporality.DELTA,
                    Histogram: AggregationTemporality.DELTA,
                },
            ),
            export_interval_millis=30_000,
        )
        meter_provider = MeterProvider(
            resource=resource, metric_readers=[metric_reader], shutdown_on_exit=False
        )
        stack.callback(meter_provider.shutdown, timeout_millis=3000)
        Agent.instrument_all(
            InstrumentationSettings(
                tracer_provider=trace_provider,
                meter_provider=meter_provider,
                include_content=True,
                include_binary_content=False,
                include_model_request_parameters=True,
                use_aggregated_usage_attribute_names=True,
            )
        )
        stack.callback(Agent.instrument_all, False)
        logger = logging.getLogger("mam_bench")
        old_level = logger.level
        if old_level == logging.NOTSET:
            logger.setLevel(logging.INFO)
        stack.callback(logger.setLevel, old_level)
        handler = LoggingHandler(logger_provider=log_provider)
        logger.addHandler(handler)
        stack.callback(handler.close)
        stack.callback(logger.removeHandler, handler)
        tracer = trace_provider.get_tracer("mam_bench")
        with tracer.start_as_current_span("benchmark", attributes={"run_id": directory.name}):
            yield tracer
