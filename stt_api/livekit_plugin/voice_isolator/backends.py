"""
The models behind the voice isolator: one local, one remote, one interface.

A voice isolator keeps the caller and removes every other voice and the noise,
before the VAD, the turn detector and the STT hear the call. A noise suppressor
such as `../noise_cancellation/` cannot do the second half: another person's
voice *is* speech, and cleaning the noise off it makes the VAD fire on it more,
not less.

Two backends, because the useful deployments are genuinely different:

* `LocalIsolator`: the CPU model, `Scicom-intl/voice-isolator-cpu`, distilled from
  the GPU release into a transformer that one CPU thread steps live. onnxruntime
  and numpy inside the agent process: no GPU, no torch, nothing to deploy.
* `RemoteIsolator`: the GPU release, `Scicom-intl/voice-isolator` (M with a
  causal WavLM-Large branch, 555M parameters), on a GPU server that steps every
  call it holds in one batched step per 20 ms. One WebSocket per call. The server
  is the model repository's own `vi.server_mp` (see `Dockerfile`).

Both satisfy `Backend`: `open()` gives one call's stream, which takes 16 kHz
float32 audio in any amounts and returns the isolated audio that is ready. The
frame processor does not know or care which it has.

Both enroll the caller from the call itself: from 3 s in, the loudest 3 s heard
so far, re-made every half second, fixed once the call is 15.5 s old. Pass
`enrollment=` (16 kHz float32, a few seconds of the caller alone) to lock a known
voice in from the first frame instead.

`voicebot=True` (both) is for an agent that speaks first: until the caller is
enrolled the model keeps no voice at all, rather than every voice, and the first
enrollment waits for a voice clearly louder than the call's first 3 s (6 dB, or
10 s in). Noise and other voices on the line then interrupt the agent's greeting
less often; a caller who talks from the first second loses part of that first turn.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import threading
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np

from . import metrics
from .onnx_stream import OnnxStream, load_model, parse_gate

__all__ = ["Backend", "LocalIsolator", "RemoteIsolator", "Stream"]

logger = logging.getLogger(__name__)


class Stream(Protocol):
    """One call. Audio in, the isolated audio that is ready out."""

    delay_s: float
    """The model's own delay inside what `push` returns: its STFT look-ahead."""

    def push(self, pcm: np.ndarray) -> np.ndarray:
        """`pcm` is mono float32 in [-1, 1] at 16 kHz, any length."""
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class Backend(Protocol):
    def open(self) -> Stream:
        """A stream for one call. Raises if the model or server is unusable."""
        ...


def _to_pcm16(x: np.ndarray) -> bytes:
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


class LocalIsolator:
    """
    The CPU model in the agent process, on onnxruntime.

    `model` is a Hugging Face repository (default `Scicom-intl/voice-isolator-cpu`,
    public), a folder of one (`Scicom-intl/voice-isolator-cpu/agent`: the agent
    model) or a local directory with
    `config.json`, `step.onnx` and `enroll.onnx`; `VOICE_ISOLATOR_MODEL` overrides
    the default. `quantized=True` takes the 8-bit export from the repository's
    `int8/` folder: about 1.4x cheaper per call, at the price of agreeing with the
    float model to tens of dB rather than to float rounding.

    One instance per process is enough: the sessions are shared and each `open()`
    starts a call from a clean state.

    `live_enroll`: the live enrollment (see onnx_stream.py). None (default) serves
    the model as it asks to be served in its config.json: the agent model with no
    enrollment, the others enrolled on the loudest 3 s of the call's start. True
    and False set it whatever the model says.

    `voicebot=True`: the voicebot mode (see the module's notes and README.md), for
    an agent that speaks first.

    `gate`: the agent model's presence gate (see onnx_stream.py). "auto" (default)
    takes the model's own setting, none for a model without a presence head; "off"
    runs the agent model without it;
    "THETA:HOLD:THETA_OFF:KEEP_DB[:SUS_THETA:SUS_N]" sets another.
    """

    REPO = "Scicom-intl/voice-isolator-cpu"
    kind = "local"  # the metrics' backend label

    def __init__(
        self,
        model: str | None = None,
        *,
        quantized: bool = False,
        num_threads: int = 1,
        live_enroll: bool | None = None,
        enrollment: np.ndarray | None = None,
        voicebot: bool = False,
        gate: str | None = "auto",
    ) -> None:
        if voicebot and (enrollment is not None or live_enroll is False):
            raise ValueError(
                "voicebot=True holds back the live enrollment until the caller is "
                "heard: it needs live_enroll=True and no enrollment="
            )
        self.voicebot = voicebot
        self.gate = gate
        self.model_dir = self._resolve(
            model or os.environ.get("VOICE_ISOLATOR_MODEL") or self.REPO, quantized
        )
        self.num_threads = num_threads
        self.live_enroll = live_enroll
        self.enrollment = (
            None if enrollment is None else np.asarray(enrollment, np.float32)
        )
        # Open the sessions now: a model that cannot load fails at session start,
        # not as audio passed through untouched on the first frame.
        cfg = load_model(self.model_dir, num_threads)[0]
        if gate != "auto" and parse_gate(gate) is not None and not cfg.get("gate_out"):
            raise ValueError(
                f"gate={gate!r} needs a model exported with its presence head (the "
                f"agent model); {self.model_dir} has none"
            )

    @staticmethod
    def _resolve(model: str, quantized: bool) -> str:
        d = Path(model)
        if not d.is_dir():
            from huggingface_hub import snapshot_download

            # ORG/REPO, or ORG/REPO/FOLDER for a model in a folder of the repository
            parts = model.strip("/").split("/")
            repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
            files = ["config.json", "step.onnx", "enroll.onnx"]
            if quantized:
                files = [f"int8/{f}" for f in files]
            if sub:
                files = [f"{sub}/{f}" for f in files]
            d = Path(snapshot_download(repo, allow_patterns=files))
            if sub:
                d = d / sub
        if quantized and (d / "int8" / "config.json").is_file():
            d = d / "int8"
        if not (d / "config.json").is_file():
            raise FileNotFoundError(
                f"{d} holds no config.json: not a model written by Voice-Isolator's "
                "scripts/export_onnx.py"
            )
        return str(d.resolve())

    def open(self) -> OnnxStream:
        s = OnnxStream(
            self.model_dir,
            num_threads=self.num_threads,
            live_enroll=self.live_enroll,
            voicebot=self.voicebot,
            gate=self.gate,
        )
        if self.enrollment is not None:
            s.set_enrollment(self.enrollment)
        return s


def _with_query(url: str, **params) -> str:
    """`url` with `params` in its query, replacing any of the same names."""
    u = urlsplit(url)
    q = [
        (k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k not in params
    ]
    q += [(k, str(v)) for k, v in params.items()]
    return urlunsplit(u._replace(path=u.path or "/", query=urlencode(q)))


# One event loop on one daemon thread carries the WebSockets of every remote call
# in the process: `_process` is synchronous and runs on the agent's audio read
# loop, so the network has to live somewhere else.
_IO_LOOP: asyncio.AbstractEventLoop | None = None
_IO_LOCK = threading.Lock()


def _io_loop() -> asyncio.AbstractEventLoop:
    global _IO_LOOP
    with _IO_LOCK:
        if _IO_LOOP is None or not _IO_LOOP.is_running():
            loop = asyncio.new_event_loop()
            threading.Thread(
                target=loop.run_forever, name="voice-isolator-io", daemon=True
            ).start()
            _IO_LOOP = loop
        return _IO_LOOP


class RemoteIsolator:
    """
    The GPU release on a server, one WebSocket per call.

    The protocol is the model repository's server (`vi.server_mp`): a connection
    is a call; binary messages carry 16 kHz mono int16 PCM, any length, in both
    directions; a text message `{"enroll": "<base64 int16 PCM>"}` sets the
    caller's voice. Started with `--enroll-loud`, the server runs the same live
    enrollment rule as `LocalIsolator`.

    `wait_ms` and `max_lag_ms` are what `VoiceIsolator` uses unless given its own:
    each frame waits up to 30 ms for the server's reply to it, and a reply later
    than 40 ms of delay allows passes that piece through unfiltered rather than
    delaying the rest of the call (tuned on LiveKit's 50 ms frames with the server
    at 40 ms steps; `wait_ms=0, max_lag_ms=250` is the old, non-blocking behaviour:
    about 90 ms behind).

    `voicebot=True` asks the server for the voicebot mode on every call (the URL's
    `?voicebot=1`; `False` sends `?voicebot=0`, `None` leaves it to the server's
    `--voicebot` default). The server must run `--enroll-loud`; a server older than
    the mode ignores the request.

    `vad=True` asks the server to score the audio it sends with Silero VAD as well
    (the URL's `?vad=1`; the server must run `--vad`): p(speech) of every 512-sample
    window of the isolated audio comes back on the same connection, and
    `IsolatorVAD` uses it as the session's VAD without a model run or a second
    upload. A server that does not know the request ignores it, and `IsolatorVAD`
    then scores the audio on this CPU.

    `url` defaults to `VOICE_ISOLATOR_URL`. An unreachable server raises at
    `open()`. A connection lost mid-call logs one warning and passes the caller's
    audio through untouched for the rest of the call, so the agent keeps hearing
    them; it does not reconnect, because the server's state for the call (its
    enrollment, its last 10 s) went with the connection.
    """

    kind = "remote"  # the metrics' backend label

    def __init__(
        self,
        url: str | None = None,
        *,
        headers: dict[str, str] | None = None,
        connect_timeout: float = 5.0,
        enrollment: np.ndarray | None = None,
        wait_ms: float = 30.0,
        max_lag_ms: float = 40.0,
        voicebot: bool | None = None,
        vad: bool = False,
    ) -> None:
        url = url or os.environ.get("VOICE_ISOLATOR_URL")
        self.wait_ms, self.max_lag_ms = wait_ms, max_lag_ms
        if not url:
            raise ValueError(
                "RemoteIsolator needs url= or VOICE_ISOLATOR_URL (ws://host:port)"
            )
        if voicebot and enrollment is not None:
            raise ValueError(
                "voicebot=True holds back the live enrollment until the caller is "
                "heard: it does not go with enrollment="
            )
        self.voicebot = voicebot
        self.vad = vad
        self.url = url if voicebot is None else _with_query(url, voicebot=int(voicebot))
        if vad:
            self.url = _with_query(self.url, vad=1)
        self.headers = headers or {}
        self.connect_timeout = connect_timeout
        self.enrollment = (
            None if enrollment is None else np.asarray(enrollment, np.float32)
        )

    def open(self) -> _RemoteStream:
        return _RemoteStream(
            self.url, self.headers, self.connect_timeout, self.enrollment
        )


class _RemoteStream:
    VAD_RING = 256  # windows of p(speech) kept (8 s)

    def __init__(self, url, headers, timeout, enrollment) -> None:
        self.url = url
        self.delay_s = 0.010  # the server's model: the same 20 ms window every 10 ms
        self._loop = _io_loop()
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._ready = threading.Condition(
            self._lock
        )  # audio came back, or the connection went
        self._down = False
        self._closed = False
        self._counted = False  # in metrics.OPEN_CONNECTIONS
        # the server's VAD of the audio it sends (`RemoteIsolator(vad=True)`): what it
        # said it would send, p(speech) of the last VAD_RING windows, how many it has
        # sent, and who to tell when more come or the connection goes
        self.vad_ready: dict | None = None
        self.vad_count = 0
        self._vad_p = np.zeros(self.VAD_RING, np.float32)
        self._vad_listeners: list = []
        fut = asyncio.run_coroutine_threadsafe(
            self._connect(headers, enrollment), self._loop
        )
        try:
            fut.result(timeout)
        except Exception as exc:  # noqa: BLE001 - surfaced as one clear error
            fut.cancel()
            metrics.CONNECT_FAILURES.inc()
            raise ConnectionError(
                f"voice isolator server at {url} is unusable: {exc!r}"
            ) from exc

    async def _connect(self, headers, enrollment) -> None:
        import aiohttp

        self._session = aiohttp.ClientSession()
        try:
            self._ws = await self._session.ws_connect(
                self.url, headers=headers, max_msg_size=0
            )
        except BaseException:
            await self._session.close()
            raise
        if enrollment is not None:
            pcm = base64.b64encode(_to_pcm16(enrollment)).decode("ascii")
            await self._ws.send_str(json.dumps({"enroll": pcm}))
        self._q: asyncio.Queue[bytes | None] = asyncio.Queue()
        with self._lock:
            self._counted = True
        metrics.OPEN_CONNECTIONS.inc()
        self._tasks = [
            asyncio.ensure_future(self._send()),
            asyncio.ensure_future(self._recv()),
        ]

    async def _send(self) -> None:
        try:
            while (b := await self._q.get()) is not None:
                await self._ws.send_bytes(b)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    async def _recv(self) -> None:
        import aiohttp

        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    with self._ready:
                        self._buf.extend(msg.data)
                        self._ready.notify_all()
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    self._on_text(msg.data)
                elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            return
        self._fail(ConnectionError("the server closed the connection"))

    def _on_text(self, data: str) -> None:
        """The server's VAD: `{"vad_ready": {...}}` once, then `{"vad": [p, ...],
        "at": i}` for windows i, i+1, ... of the audio it has sent."""
        d = json.loads(data)
        if "vad_ready" in d:
            self.vad_ready = d["vad_ready"]
        elif "vad" in d:
            at = int(d["at"])
            for j, p in enumerate(d["vad"]):
                self._vad_p[(at + j) % self.VAD_RING] = p
            self.vad_count = at + len(d["vad"])  # after the values
            self._tell()

    def _tell(self) -> None:
        for cb in tuple(self._vad_listeners):
            try:
                cb()
            except Exception:  # noqa: BLE001 - a listener's trouble is not the call's
                logger.exception("voice isolator: a VAD listener failed")

    @property
    def down(self) -> bool:
        return self._down

    def vad_p(self, i: int) -> float | None:
        """p(speech) of window i (samples [512 i, 512 i + 512) of the isolated audio
        as it was received); None when it has not come yet, or is VAD_RING old."""
        if not self.vad_count - self.VAD_RING <= i < self.vad_count:
            return None
        return float(self._vad_p[i % self.VAD_RING])

    def vad_listen(self, cb) -> None:
        """`cb()` on the I/O thread whenever more windows have come, and once when the
        connection is lost."""
        self._vad_listeners.append(cb)

    def vad_unlisten(self, cb) -> None:
        if cb in self._vad_listeners:
            self._vad_listeners.remove(cb)

    def _uncount(self) -> None:
        """Out of metrics.OPEN_CONNECTIONS, once: lost (I/O thread) or closed."""
        with self._lock:
            counted, self._counted = self._counted, False
        if counted:
            metrics.OPEN_CONNECTIONS.dec()

    def _fail(self, exc: BaseException) -> None:
        self._uncount()
        if not self._down and not self._closed:
            metrics.CONNECTIONS_LOST.inc()
            logger.warning(
                "voice isolator server at %s lost mid-call (%r): passing the caller's "
                "audio through untouched for the rest of this call",
                self.url,
                exc,
            )
        self._down = True
        with self._ready:
            self._ready.notify_all()
        self._tell()

    def push(self, pcm: np.ndarray) -> np.ndarray:
        if self._down:
            return np.asarray(pcm, np.float32)
        self._loop.call_soon_threadsafe(self._q.put_nowait, _to_pcm16(pcm))
        with self._lock:
            out = bytes(self._buf)
            self._buf.clear()
        return np.frombuffer(out, "<i2").astype(np.float32) / 32768.0

    def wait(self, samples: int, timeout: float) -> np.ndarray:
        """Up to `timeout` seconds for `samples` more isolated samples to come back;
        returns what came back meanwhile, all of it or not."""
        with self._ready:
            self._ready.wait_for(
                lambda: len(self._buf) >= 2 * samples or self._down, timeout
            )
            out = bytes(self._buf)
            self._buf.clear()
        return np.frombuffer(out, "<i2").astype(np.float32) / 32768.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._uncount()

        async def _close() -> None:
            self._q.put_nowait(None)
            for t in self._tasks:
                t.cancel()
            await self._ws.close()
            await self._session.close()

        try:
            asyncio.run_coroutine_threadsafe(_close(), self._loop).result(2.0)
        except Exception:  # noqa: BLE001 - closing a dead connection is not an error
            pass
