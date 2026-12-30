"""Serve the driver's latest scalar steps from a run-local Prometheus registry."""

import logging
import re
from threading import Lock

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import GaugeMetricFamily


class PrometheusMetrics:
    """Collect each step axis independently and release its HTTP listener on close."""

    def __init__(self, port: int, addr: str | None):
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("prometheus_port must be an integer between 0 and 65535")
        self._latest: dict[str, dict[str, float]] = {}
        self._lock = Lock()
        registry = CollectorRegistry(support_collectors_without_names=True)
        registry.register(self)
        self._server, _ = start_http_server(port, addr="127.0.0.1" if addr is None else addr, registry=registry)
        logging.getLogger(__name__).info("Prometheus metrics listening on %s", self._server.server_address)

    def update(self, axis: str, step: int, scalars: dict[str, float]) -> None:
        with self._lock:
            values = self._latest.setdefault(axis, {})
            if values.get(axis) != step:
                values.clear()
            values.update(scalars)
            values[axis] = step

    def collect(self):
        """Build gauge families on the scrape thread from a consistent snapshot."""
        with self._lock:
            snapshot = {axis: values.copy() for axis, values in self._latest.items()}
        families = {}
        for axis, values in snapshot.items():
            for key, value in values.items():
                name = "unirl_" + re.sub(r"[^a-zA-Z0-9_]", "_", key)
                if name not in families:
                    families[name] = GaugeMetricFamily(name, "Latest UniRL scalar", labels=["key", "axis"])
                families[name].add_metric([key, axis], value)
        return families.values()

    def close(self) -> None:
        try:
            self._server.shutdown()
        finally:
            self._server.server_close()
