"""
Prometheus metrics for the voice isolator, on prometheus_client's default registry.

livekit-agents depends on prometheus_client and serves that registry itself:
`WorkerOptions(prometheus_port=9100)` exposes it at `:9100/metrics`. Calls run in job
processes, not the worker, so the worker sees their metrics only in multiprocess
mode: `WorkerOptions(prometheus_multiproc_dir=...)` or `PROMETHEUS_MULTIPROC_DIR`.
Without it the worker's `/metrics` shows none of these.

    voice_isolator_rtf{backend}                  histogram, one sample per frame
    voice_isolator_process_seconds_total{backend}  time `_process` held the audio loop
    voice_isolator_audio_seconds_total{backend}    audio it was handed
    voice_isolator_active_calls{backend}         gauge: VoiceIsolators open
    voice_isolator_open_connections              gauge: WebSockets to the GPU server
    voice_isolator_connections_lost_total        connections lost mid-call
    voice_isolator_connect_failures_total        connections that never opened

RTF is the time `_process` held the agent's audio loop over the audio's duration.
For `LocalIsolator` that is the model's compute. For `RemoteIsolator` it is mostly
the wait for the server's reply (up to `wait_ms`, never more than 60% of a frame),
not the GPU's work: the server's own step time is the server's to report.

A call whose connection is lost stays in `active_calls` and leaves
`open_connections`: the difference is the calls going out unfiltered.

The gauges are `livesum` in multiprocess mode. LiveKit 1.8.0 never calls
`multiprocess.mark_process_dead`, so a job process killed before its calls closed
leaves them counted until the worker restarts. 1.8.12 calls it when a job process
exits.

Without prometheus_client every metric is a no-op.
"""

from __future__ import annotations

__all__ = [
    "ACTIVE_CALLS",
    "AUDIO_SECONDS",
    "CONNECT_FAILURES",
    "CONNECTIONS_LOST",
    "OPEN_CONNECTIONS",
    "PROCESS_SECONDS",
    "RTF",
]

RTF_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.8,
    1.0,
    1.5,
    2.0,
    5.0,
)


class _Noop:
    def labels(self, *args, **kwargs) -> _Noop:
        return self

    def inc(self, amount: float = 1.0) -> None:
        pass

    def dec(self, amount: float = 1.0) -> None:
        pass

    def observe(self, amount: float) -> None:
        pass


try:
    import prometheus_client
    from prometheus_client import REGISTRY
except ImportError:  # pragma: no cover - livekit-agents brings it
    prometheus_client = None


def _metric(kind: str, name: str, doc: str, labels=(), **kwargs):
    if prometheus_client is None:
        return _Noop()
    try:
        return getattr(prometheus_client, kind)(name, doc, list(labels), **kwargs)
    except ValueError:
        # already registered: this module imported a second time under another name
        # (the package is also `app` in the server's image)
        return REGISTRY._names_to_collectors[name]  # noqa: SLF001


RTF = _metric(
    "Histogram",
    "voice_isolator_rtf",
    "Per frame: time VoiceIsolator held the audio loop over the frame's duration",
    ["backend"],
    buckets=RTF_BUCKETS,
)
PROCESS_SECONDS = _metric(
    "Counter",
    "voice_isolator_process_seconds",
    "Time VoiceIsolator held the audio loop",
    ["backend"],
)
AUDIO_SECONDS = _metric(
    "Counter",
    "voice_isolator_audio_seconds",
    "Audio VoiceIsolator was handed",
    ["backend"],
)
ACTIVE_CALLS = _metric(
    "Gauge",
    "voice_isolator_active_calls",
    "VoiceIsolators open (one per call's audio stream)",
    ["backend"],
    multiprocess_mode="livesum",
)
OPEN_CONNECTIONS = _metric(
    "Gauge",
    "voice_isolator_open_connections",
    "WebSockets open to the voice isolator's GPU server",
    multiprocess_mode="livesum",
)
CONNECTIONS_LOST = _metric(
    "Counter",
    "voice_isolator_connections_lost",
    "Connections to the GPU server lost mid-call (the call then goes out unfiltered)",
)
CONNECT_FAILURES = _metric(
    "Counter",
    "voice_isolator_connect_failures",
    "Connections to the GPU server that could not open",
)
