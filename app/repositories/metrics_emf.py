"""CloudWatch Embedded Metric Format (EMF) emitter and test/no-op adapters."""

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

import structlog

from app.domain.observability import MetricDatum, MetricUnit

_MAX_EMF_METRICS = 100
_MAX_EMF_DIM_LEN = 1024
_RESERVED_KEYS = frozenset({"_aws", "ServiceName", "Environment", "Operation"})


def _validate_emf_str(value: str, *, field_name: str, disallow_aws_prefix: bool = False) -> str:
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_EMF_DIM_LEN:
        raise ValueError(f"{field_name} must be 1..{_MAX_EMF_DIM_LEN} characters.")
    if disallow_aws_prefix and cleaned.startswith("AWS/"):
        raise ValueError(f"{field_name} must not start with 'AWS/'.")
    return cleaned


class CloudWatchEmfEmitter:
    """Emits single-line AWS CloudWatch EMF JSON synchronized with structlog stdout."""

    def __init__(
        self,
        *,
        namespace: str = "SuburbScout",
        service_name: str = "suburb-scout",
        environment: str = "local",
        stream: TextIO | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._namespace = _validate_emf_str(
            namespace,
            field_name="namespace",
            disallow_aws_prefix=True,
        )
        self._service_name = _validate_emf_str(service_name, field_name="service_name")
        self._environment = _validate_emf_str(environment, field_name="environment")
        self._stream = stream
        self._clock_ms = clock_ms if clock_ms is not None else lambda: int(time.time() * 1000)

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def service_name(self) -> str:
        return self._service_name

    @property
    def environment(self) -> str:
        return self._environment

    def emit(
        self,
        *,
        operation: str,
        metrics: Sequence[MetricDatum],
        properties: Mapping[str, Any] | None = None,
    ) -> None:
        """Serialize and write one EMF JSON line; fail-safe so telemetry never breaks requests."""
        try:
            op = _validate_emf_str(operation, field_name="operation")
            if not metrics or len(metrics) > _MAX_EMF_METRICS:
                return

            metric_defs: list[dict[str, str]] = []
            payload: dict[str, Any] = {
                "_aws": {
                    "Timestamp": int(self._clock_ms()),
                    "CloudWatchMetrics": [
                        {
                            "Namespace": self._namespace,
                            "Dimensions": [["ServiceName", "Environment", "Operation"]],
                            "Metrics": metric_defs,
                        }
                    ],
                },
                "ServiceName": self._service_name,
                "Environment": self._environment,
                "Operation": op,
            }

            metric_names: set[str] = set()
            for datum in metrics:
                if not datum.name or datum.name in _RESERVED_KEYS:
                    continue
                metric_defs.append({"Name": datum.name, "Unit": datum.unit.value})
                payload[datum.name] = datum.value
                metric_names.add(datum.name)

            if not metric_defs:
                return

            if properties:
                for key, value in properties.items():
                    if key in _RESERVED_KEYS or key in metric_names:
                        continue
                    payload[key] = value

            line = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
            # Share structlog's per-file stdout lock so EMF JSON lines never interleave with logs.
            structlog.PrintLogger(file=self._stream).msg(line)
        except (OSError, ValueError, TypeError):
            return


class NoopMetricsEmitter:
    """No-op emitter used when METRICS_EMF_ENABLED=false."""

    def emit(
        self,
        *,
        operation: str,
        metrics: Sequence[MetricDatum],
        properties: Mapping[str, Any] | None = None,
    ) -> None:
        return


@dataclass(frozen=True, slots=True)
class EmittedMetricEvent:
    """Captured metric emission for deterministic unit-test assertions."""

    operation: str
    metrics: dict[str, tuple[int | float, MetricUnit]]
    properties: dict[str, Any]


class InMemoryMetricsEmitter:
    """Thread-safe in-memory MetricsEmitter capturing all emitted events for unit tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[EmittedMetricEvent] = []

    def emit(
        self,
        *,
        operation: str,
        metrics: Sequence[MetricDatum],
        properties: Mapping[str, Any] | None = None,
    ) -> None:
        event = EmittedMetricEvent(
            operation=operation,
            metrics={m.name: (m.value, m.unit) for m in metrics},
            properties=dict(properties) if properties is not None else {},
        )
        with self._lock:
            self._events.append(event)

    @property
    def events(self) -> list[EmittedMetricEvent]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
