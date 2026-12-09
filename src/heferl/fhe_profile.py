"""Small, dependency-free wall-clock profiler for the FHE pipeline.

Events are deliberately JSON-serializable so timings collected inside Ray
workers can be returned to the server and written as one run artifact.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import os
import statistics
import threading
import time


@dataclass
class EncryptionSummary:
    total_ciphertexts: int
    total_samples: int
    encode_seconds: float
    pure_encrypt_seconds: float
    serialize_seconds: float
    io_seconds: float
    total_wall_seconds: float
    throughput_ciphertexts_per_sec: float
    throughput_samples_per_sec: float
    total_bytes: int
    throughput_mb_per_sec: float
    median_encrypt_ms: float
    mean_encrypt_ms: float
    min_encrypt_ms: float
    max_encrypt_ms: float

    def to_dict(self):
        return asdict(self)


class PipelineProfiler:
    def __init__(self, enabled=True, scope="server"):
        self.enabled = enabled
        self.scope = scope
        self.events = []
        # Nesting is per thread: one actor may run several operations at once.
        self._local = threading.local()
        self._lock = threading.Lock()

    @property
    def _parents(self):
        stack = getattr(self._local, "parents", None)
        if stack is None:
            stack = self._local.parents = []
        return stack

    @staticmethod
    def _event_fields(step, start_ns, end_ns, metadata, parent=None):
        phase = metadata.pop("phase", step)
        operation = metadata.pop("operation", step)
        device = metadata.pop("device", "cpu")
        ciphertexts = metadata.get("ciphertexts", metadata.get("ciphertext_count", 0))
        bytes_count = metadata.get("bytes", metadata.get("ciphertext_bytes", 0))
        return {
            "operation": operation, "phase": phase,
            "start_ns": start_ns, "end_ns": end_ns,
            "duration_ms": (end_ns - start_ns) / 1_000_000,
            "process_id": os.getpid(), "thread_id": threading.get_ident(),
            "parent_operation": parent, "device": device,
            "ciphertext_count": ciphertexts, "ciphertext_bytes": bytes_count,
            "slot_count": metadata.get("slots", metadata.get("slot_count", 0)),
            "polynomial_degree": metadata.get("polynomial_degree", metadata.get("ring_dim", 0)),
            "gpu_id": metadata.get("gpu_id"),
            "scope": metadata.pop("scope", None), "step": step,
            **metadata,
        }

    @contextmanager
    def step(self, name, **metadata):
        start_ns = time.monotonic_ns()
        parent = self._parents[-1] if self._parents else None
        self._parents.append(name)
        try:
            yield
        finally:
            self._parents.pop()
            if self.enabled:
                end_ns = time.monotonic_ns()
                event = self._event_fields(name, start_ns, end_ns, dict(metadata), parent)
                event["scope"] = self.scope
                event["seconds"] = (end_ns - start_ns) / 1_000_000_000
                with self._lock:
                    self.events.append(event)

    def add(self, name, seconds, **metadata):
        if self.enabled:
            end_ns = time.monotonic_ns()
            start_ns = end_ns - int(seconds * 1_000_000_000)
            event = self._event_fields(name, start_ns, end_ns, dict(metadata),
                                       self._parents[-1] if self._parents else None)
            event["scope"] = self.scope
            event["seconds"] = seconds
            with self._lock:
                self.events.append(event)

    def extend(self, events):
        if self.enabled:
            with self._lock:
                self.events.extend(events)

    def critical_path(self, scope=None):
        """Return wall span and non-overlapping time by phase/device."""
        events = [e for e in self.events if "start_ns" in e]
        if scope is not None:
            events = [e for e in events if e.get("scope") == scope]
        if not events:
            return {"wall_ms": 0.0, "phases": {}}
        phases = {}
        for event in events:
            phases.setdefault(event.get("phase", event.get("step")), []).append(
                (event["start_ns"], event["end_ns"]))

        def union(intervals):
            total = 0
            current_end = None
            for start, end in sorted(intervals):
                if current_end is not None and start <= current_end:
                    current_end = max(current_end, end)
                else:
                    total += end - start
                    current_end = end
            return total / 1_000_000

        return {"wall_ms": (max(e["end_ns"] for e in events) - min(e["start_ns"] for e in events)) / 1_000_000,
                "phases": {phase: union(intervals) for phase, intervals in phases.items()}}

    def drain(self):
        with self._lock:
            events, self.events = self.events, []
        return events

    def summarize_encryption(self, scope=None):
        """Aggregate encryption-related profile events into an EncryptionSummary."""
        events = self.events if scope is None else [e for e in self.events if e.get("scope") == scope]

        encode_events = [e for e in events if e.get("step") in ("crypto_encode", "trusted_encode", "trusted_native_encode")]
        encrypt_events = [e for e in events if e.get("step") in ("crypto_encrypt", "trusted_encrypt", "trusted_native_encrypt")]
        serialize_events = [e for e in events if e.get("step") in ("crypto_serialize", "nn_encrypt_serialize", "trusted_serialize", "trusted_native_serialize")]
        io_events = [e for e in events if e.get("step") in ("crypto_io", "nn_encrypt_io")]
        batch_events = [e for e in events if e.get("step") in ("nn_encrypt_input", "encrypt_fresh", "initial_encrypt_and_distribute_data")]

        pure_encrypt_seconds = sum(e["seconds"] for e in encrypt_events)
        encode_seconds = sum(e["seconds"] for e in encode_events)
        serialize_seconds = sum(e["seconds"] for e in serialize_events)
        io_seconds = sum(e["seconds"] for e in io_events)

        total_ciphertexts = 0
        if encrypt_events:
            total_ciphertexts = sum(e.get("ciphertexts", 1) for e in encrypt_events)
        elif serialize_events:
            total_ciphertexts = sum(e.get("ciphertexts", 1) for e in serialize_events)

        total_samples = sum(e.get("samples", 0) for e in encrypt_events)
        if total_samples == 0:
            total_samples = sum(e.get("samples", 0) for e in encode_events)

        total_bytes = sum(e.get("bytes", 0) for e in serialize_events + io_events)

        if batch_events:
            total_wall_seconds = sum(e["seconds"] for e in batch_events)
        else:
            total_wall_seconds = encode_seconds + pure_encrypt_seconds + serialize_seconds + io_seconds

        time_basis = max(total_wall_seconds, pure_encrypt_seconds + encode_seconds, 1e-9)
        throughput_cts = total_ciphertexts / time_basis if total_ciphertexts else 0.0
        throughput_samples = total_samples / time_basis if total_samples else 0.0

        io_basis = max(serialize_seconds + io_seconds, 1e-9)
        throughput_mb = (total_bytes / (1024 * 1024)) / io_basis if total_bytes else 0.0

        encrypt_latencies_ms = [e["seconds"] * 1000.0 for e in encrypt_events]
        if encrypt_latencies_ms:
            median_ms = float(statistics.median(encrypt_latencies_ms))
            mean_ms = float(statistics.mean(encrypt_latencies_ms))
            min_ms = float(min(encrypt_latencies_ms))
            max_ms = float(max(encrypt_latencies_ms))
        else:
            median_ms = mean_ms = min_ms = max_ms = 0.0

        return EncryptionSummary(
            total_ciphertexts=total_ciphertexts,
            total_samples=total_samples,
            encode_seconds=encode_seconds,
            pure_encrypt_seconds=pure_encrypt_seconds,
            serialize_seconds=serialize_seconds,
            io_seconds=io_seconds,
            total_wall_seconds=total_wall_seconds,
            throughput_ciphertexts_per_sec=throughput_cts,
            throughput_samples_per_sec=throughput_samples,
            total_bytes=total_bytes,
            throughput_mb_per_sec=throughput_mb,
            median_encrypt_ms=median_ms,
            mean_encrypt_ms=mean_ms,
            min_encrypt_ms=min_ms,
            max_encrypt_ms=max_ms,
        )
