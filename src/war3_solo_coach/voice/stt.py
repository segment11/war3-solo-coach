from __future__ import annotations

import io
import logging
import math
import threading
import wave
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import numpy as np

from war3_solo_coach.config import SpeechConfig, VLMConfig

logger = logging.getLogger(__name__)


def _make_async_client(timeout: float) -> httpx.AsyncClient:
    try:
        return httpx.AsyncClient(timeout=timeout)
    except ImportError as exc:
        if "socksio" in str(exc).lower():
            logger.debug("socksio not installed; creating httpx.AsyncClient with trust_env=False")
            return httpx.AsyncClient(timeout=timeout, trust_env=False)
        raise


def _origin_key(url: str) -> tuple[str, str, int] | None:
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if not scheme or not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        if scheme == "http":
            port = 80
        elif scheme == "https":
            port = 443
        else:
            return None
    return (scheme, hostname, port)


def pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode 1D or 2D (N, channels) int16 or float PCM samples as uncompressed WAV bytes."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if not isinstance(samples, np.ndarray) or samples.size == 0:
        raise ValueError("samples must be a non-empty numpy ndarray")
    if samples.ndim not in (1, 2) or samples.shape[0] <= 0:
        raise ValueError(f"samples must be a 1D or 2D array with frames > 0, got shape {samples.shape}")
    if samples.ndim == 2 and samples.shape[1] < 1:
        raise ValueError(f"samples must have at least 1 channel, got shape {samples.shape}")

    if samples.dtype == np.int16:
        pcm = np.ascontiguousarray(samples, dtype="<i2")
    elif np.issubdtype(samples.dtype, np.floating):
        if not np.all(np.isfinite(samples)):
            raise ValueError("Floating-point samples must contain only finite values")
        clipped = np.clip(samples.astype(np.float64, copy=False), -1.0, 1.0)
        pcm = np.ascontiguousarray(np.round(clipped * 32767.0), dtype="<i2")
    else:
        raise ValueError(
            f"Unsupported audio sample dtype {samples.dtype}; expected int16 or floating-point"
        )

    channels = 1 if samples.ndim == 1 else int(samples.shape[1])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class MicRecorder:
    """Push-to-Talk microphone recorder producing PCM WAV bytes with duration guards."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        min_seconds: float = 0.15,
        max_seconds: float = 15.0,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError(f"channels must be an integer >= 1, got {channels!r}")
        if (
            isinstance(min_seconds, bool)
            or not isinstance(min_seconds, (int, float))
            or not math.isfinite(min_seconds)
            or min_seconds < 0.0
        ):
            raise ValueError(f"min_seconds must be finite and >= 0, got {min_seconds!r}")
        if (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds)
            or max_seconds <= 0.0
            or max_seconds < min_seconds
        ):
            raise ValueError(
                f"max_seconds must be finite, > 0, and >= min_seconds ({min_seconds}), got {max_seconds!r}"
            )

        self.sample_rate: int = sample_rate
        self.channels: int = channels
        self.min_seconds: float = float(min_seconds)
        self.max_seconds: float = float(max_seconds)
        self._stream_factory: Callable[..., Any] | None = stream_factory
        self._max_frames: int = math.floor(self.max_seconds * self.sample_rate + 1e-9)

        # Two-lock discipline:
        # - _lifecycle_lock serializes start(), stop(), and close().
        # - _data_lock guards _recording, _chunks, and _captured_frames only.
        # _audio_callback ONLY acquires _data_lock so stream.stop()/close() inside
        # _lifecycle_lock can never deadlock with PortAudio's audio callback thread.
        self._lifecycle_lock: threading.Lock = threading.Lock()
        self._data_lock: threading.Lock = threading.Lock()
        self._stream: Any | None = None
        self._recording: bool = False
        self._chunks: list[np.ndarray] = []
        self._captured_frames: int = 0

    @property
    def is_recording(self) -> bool:
        with self._data_lock:
            return self._recording

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int = 0,
        time_info: Any = None,
        status: Any = None,
    ) -> None:
        del frames, time_info, status
        with self._data_lock:
            if not self._recording:
                return
            remaining = self._max_frames - self._captured_frames
            if remaining <= 0:
                return

            arr = np.asarray(indata)
            if arr.size == 0:
                return
            if arr.ndim == 1:
                if self.channels == 1:
                    arr = arr.reshape(-1, 1)
                elif arr.size % self.channels == 0:
                    arr = arr.reshape(-1, self.channels)
                else:
                    return
            elif arr.ndim == 2:
                if arr.shape[1] < self.channels:
                    return
                if arr.shape[1] > self.channels:
                    arr = arr[:, : self.channels]
            else:
                return

            if arr.shape[0] > remaining:
                arr = arr[:remaining]

            if arr.shape[0] <= 0:
                return

            # Copy buffer because PortAudio/sounddevice reuses indata memory after callback returns.
            self._chunks.append(np.array(arr, copy=True))
            self._captured_frames += int(arr.shape[0])

    def start(self) -> bool:
        with self._lifecycle_lock:
            with self._data_lock:
                if self._recording:
                    return True
                self._chunks.clear()
                self._captured_frames = 0

            stream: Any | None = None
            try:
                if self._stream_factory is not None:
                    factory = self._stream_factory
                else:
                    import sounddevice as sd

                    factory = sd.InputStream

                stream = factory(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                self._stream = stream
                with self._data_lock:
                    self._recording = True
                stream.start()
                return True
            except Exception as exc:
                with self._data_lock:
                    self._recording = False
                    self._chunks.clear()
                    self._captured_frames = 0
                self._stream = None
                if stream is not None and hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception:
                        pass
                logger.warning(
                    "MicRecorder failed to start audio input (%s): %s", type(exc).__name__, exc
                )
                return False

    def _teardown_stream_locked(self) -> tuple[list[np.ndarray], int] | None:
        with self._data_lock:
            if not self._recording and self._stream is None:
                self._chunks.clear()
                self._captured_frames = 0
                return None
            self._recording = False

        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                if hasattr(stream, "stop"):
                    stream.stop()
            except Exception as exc:
                logger.warning("MicRecorder stream stop error (%s): %s", type(exc).__name__, exc)
            finally:
                if hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception as exc:
                        logger.warning(
                            "MicRecorder stream close error (%s): %s", type(exc).__name__, exc
                        )

        with self._data_lock:
            chunks = list(self._chunks)
            captured_frames = self._captured_frames
            self._chunks.clear()
            self._captured_frames = 0
        return chunks, captured_frames

    def stop(self) -> bytes | None:
        with self._lifecycle_lock:
            result = self._teardown_stream_locked()

        if result is None:
            return None

        chunks, captured_frames = result
        if not chunks or captured_frames <= 0:
            return None

        duration_seconds = captured_frames / float(self.sample_rate)
        if duration_seconds < self.min_seconds:
            return None

        audio = np.concatenate(chunks, axis=0)
        if self.channels == 1 and audio.ndim == 2 and audio.shape[1] == 1:
            audio = audio[:, 0]
        return pcm_to_wav_bytes(audio, sample_rate=self.sample_rate)

    def close(self) -> None:
        with self._lifecycle_lock:
            self._teardown_stream_locked()

    def __enter__(self) -> MicRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class STTClient:
    """Async OpenAI-compatible speech-to-text client for Push-to-Talk WAV audio."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "whisper-1",
        api_key: str = "",
        language: Literal["en", "zh"] | None = None,
        timeout_seconds: float = 8.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError(f"timeout_seconds must be a finite number > 0, got {timeout_seconds!r}")

        self.base_url: str = base_url
        self.model: str = model
        self.api_key: str = api_key
        self.language: Literal["en", "zh"] | None = language
        self.timeout_seconds: float = float(timeout_seconds)

        self._client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or (self._owns_client and self._client.is_closed):
            self._client = _make_async_client(self.timeout_seconds)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> STTClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def transcribe(
        self,
        wav_bytes: bytes,
        *,
        language: Literal["en", "zh"] | None = None,
    ) -> str | None:
        cleaned_base = self.base_url.strip()
        if not wav_bytes or not cleaned_base:
            return None

        endpoint = f"{cleaned_base.rstrip('/')}/audio/transcriptions"
        files = {"file": ("ptt.wav", wav_bytes, "audio/wav")}
        data: dict[str, str] = {"model": self.model}
        effective_lang = language if language is not None else self.language
        if effective_lang is not None:
            data["language"] = effective_lang

        headers: dict[str, str] = {}
        cleaned_key = self.api_key.strip()
        if cleaned_key:
            headers["Authorization"] = f"Bearer {cleaned_key}"

        client = self._get_client()
        try:
            response = await client.post(
                endpoint,
                files=files,
                data=data,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError) as exc:
            logger.warning("STT request failed (%s): %s", type(exc).__name__, exc)
            return None

        content_type = response.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type == "text/plain":
            cleaned_text = response.text.strip()
            return cleaned_text if cleaned_text else None

        try:
            payload = response.json()
        except ValueError as exc:
            logger.warning("STT response JSON decode failed (%s): %s", type(exc).__name__, exc)
            return None

        if not isinstance(payload, dict):
            logger.warning("STT response JSON root is not an object")
            return None

        raw_text = payload.get("text")
        if not isinstance(raw_text, str):
            logger.warning("STT response missing string 'text' field")
            return None

        cleaned_text = raw_text.strip()
        return cleaned_text if cleaned_text else None


def create_stt_client(
    speech_config: SpeechConfig,
    vlm_config: VLMConfig,
    language: Literal["en", "zh"],
) -> STTClient | None:
    """Create an STTClient from speech & VLM configs without leaking VLM keys cross-origin."""
    explicit_stt_url = (speech_config.stt_base_url or "").strip()
    vlm_url = vlm_config.base_url.strip()
    base_url = explicit_stt_url or vlm_url
    if not base_url:
        return None

    api_key = speech_config.resolve_stt_api_key().strip()
    if not api_key:
        if not explicit_stt_url:
            api_key = vlm_config.resolve_api_key()
        else:
            stt_origin = _origin_key(explicit_stt_url)
            vlm_origin = _origin_key(vlm_url)
            if stt_origin is not None and stt_origin == vlm_origin:
                api_key = vlm_config.resolve_api_key()

    return STTClient(
        base_url=base_url,
        model=speech_config.stt_model,
        api_key=api_key,
        language=language,
    )
