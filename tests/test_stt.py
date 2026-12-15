from __future__ import annotations

import io
import logging
import math
import threading
import time
import wave
from typing import Any

import httpx
import numpy as np
import pytest
import respx

import war3_solo_coach.voice as voice_pkg
from war3_solo_coach.config import SpeechConfig, VLMConfig
from war3_solo_coach.voice.stt import (
    MicRecorder,
    STTClient,
    _make_async_client,
    create_stt_client,
    pcm_to_wav_bytes,
)


def _read_wav(wav_bytes: bytes) -> tuple[int, int, int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return channels, sampwidth, framerate, samples


class _FakeInputStream:
    def __init__(
        self,
        *,
        samplerate: int,
        channels: int,
        dtype: str,
        callback: Any,
        on_start_chunks: list[np.ndarray] | None = None,
        fail_on_start: Exception | None = None,
        fail_on_stop: Exception | None = None,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.on_start_chunks = on_start_chunks or []
        self.fail_on_start = fail_on_start
        self.fail_on_stop = fail_on_stop
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        if self.fail_on_start is not None:
            raise self.fail_on_start
        self.started = True
        for chunk in self.on_start_chunks:
            self.push(chunk)

    def push(self, chunk: np.ndarray) -> None:
        self.callback(chunk, len(chunk), None, None)

    def stop(self) -> None:
        self.stopped = True
        if self.fail_on_stop is not None:
            raise self.fail_on_stop

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. pcm_to_wav_bytes
# ---------------------------------------------------------------------------


class TestPcmToWavBytes:
    def test_float32_mono_clips_out_of_range_and_roundtrips(self) -> None:
        samples = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.25], dtype=np.float32)
        wav_bytes = pcm_to_wav_bytes(samples, sample_rate=16000)

        channels, sampwidth, framerate, decoded = _read_wav(wav_bytes)
        assert channels == 1
        assert sampwidth == 2
        assert framerate == 16000
        expected = np.array([-32767, -32767, -16384, 0, 16384, 32767, 32767], dtype="<i2")
        np.testing.assert_array_equal(decoded, expected)

    def test_float64_stereo_roundtrips(self) -> None:
        samples = np.array([[0.0, 1.0], [-1.0, 0.25], [1.5, -2.0]], dtype=np.float64)
        wav_bytes = pcm_to_wav_bytes(samples, sample_rate=44100)

        channels, sampwidth, framerate, decoded = _read_wav(wav_bytes)
        assert channels == 2
        assert sampwidth == 2
        assert framerate == 44100
        expected = np.array([[0, 32767], [-32767, 8192], [32767, -32767]], dtype="<i2")
        np.testing.assert_array_equal(decoded, expected)

    def test_int16_mono_1d_and_2d_exact_roundtrip(self) -> None:
        samples_1d = np.array([-32768, -1024, 0, 1024, 32767], dtype=np.int16)
        wav_1d = pcm_to_wav_bytes(samples_1d, sample_rate=8000)
        channels, sampwidth, framerate, decoded = _read_wav(wav_1d)
        assert (channels, sampwidth, framerate) == (1, 2, 8000)
        np.testing.assert_array_equal(decoded, samples_1d)

        samples_2d = samples_1d.reshape(-1, 1)
        wav_2d = pcm_to_wav_bytes(samples_2d, sample_rate=16000)
        channels2, sampwidth2, framerate2, decoded2 = _read_wav(wav_2d)
        assert (channels2, sampwidth2, framerate2) == (1, 2, 16000)
        np.testing.assert_array_equal(decoded2, samples_1d)

    @pytest.mark.parametrize(
        "samples,sample_rate",
        [
            (np.array([], dtype=np.float32), 16000),
            (np.zeros((0, 1), dtype=np.int16), 16000),
            (np.zeros((10, 0), dtype=np.int16), 16000),
            (np.zeros((2, 2, 2), dtype=np.float32), 16000),
            (np.array([1, 2, 3], dtype=np.int32), 16000),
            (np.array([1, 2, 3], dtype=np.uint8), 16000),
            (np.array([True, False], dtype=bool), 16000),
            (np.array([0.0, np.nan], dtype=np.float32), 16000),
            (np.array([0.0, np.inf], dtype=np.float64), 16000),
            ([0.1, 0.2], 16000),  # type: ignore[arg-type]
            (np.zeros(10, dtype=np.int16), 0),
            (np.zeros(10, dtype=np.int16), -16000),
            (np.zeros(10, dtype=np.int16), True),  # type: ignore[arg-type]
            (np.zeros(10, dtype=np.int16), 16000.5),  # type: ignore[arg-type]
        ],
    )
    def test_invalid_inputs_raise_value_error(self, samples: Any, sample_rate: Any) -> None:
        with pytest.raises(ValueError):
            pcm_to_wav_bytes(samples, sample_rate=sample_rate)


# ---------------------------------------------------------------------------
# 2. MicRecorder
# ---------------------------------------------------------------------------


class TestMicRecorder:
    def test_constructor_validation(self) -> None:
        with pytest.raises(ValueError):
            MicRecorder(sample_rate=0)
        with pytest.raises(ValueError):
            MicRecorder(sample_rate=-16000)
        with pytest.raises(ValueError):
            MicRecorder(sample_rate=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            MicRecorder(channels=0)
        with pytest.raises(ValueError):
            MicRecorder(channels=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            MicRecorder(min_seconds=-0.1)
        with pytest.raises(ValueError):
            MicRecorder(min_seconds=0.0, max_seconds=0.0)
        with pytest.raises(ValueError):
            MicRecorder(min_seconds=2.0, max_seconds=1.0)
        with pytest.raises(ValueError):
            MicRecorder(min_seconds=math.nan)
        with pytest.raises(ValueError):
            MicRecorder(max_seconds=math.inf)
        with pytest.raises(ValueError):
            MicRecorder(max_seconds=True)  # type: ignore[arg-type]

    def test_record_and_stop_returns_valid_wav(self) -> None:
        created_streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(**kwargs)
            created_streams.append(stream)
            return stream

        recorder = MicRecorder(
            sample_rate=16000,
            channels=1,
            min_seconds=0.1,
            max_seconds=5.0,
            stream_factory=factory,
        )
        assert recorder.is_recording is False
        assert recorder.start() is True
        assert recorder.is_recording is True
        assert len(created_streams) == 1
        stream = created_streams[0]
        assert stream.started is True

        # Push 0.25s across two chunks (4000 samples total at 16kHz)
        chunk1 = np.full((2000, 1), 0.25, dtype=np.float32)
        chunk2 = np.full((2000, 1), -0.5, dtype=np.float32)
        stream.push(chunk1)
        # Mutating caller buffer after callback must not corrupt recorded audio
        chunk1[:] = 0.0
        stream.push(chunk2)

        wav_bytes = recorder.stop()
        assert recorder.is_recording is False
        assert stream.stopped is True
        assert stream.closed is True
        assert wav_bytes is not None

        channels, sampwidth, framerate, decoded = _read_wav(wav_bytes)
        assert (channels, sampwidth, framerate) == (1, 2, 16000)
        assert len(decoded) == 4000
        assert decoded[0] == 8192
        assert decoded[-1] == -16384

    def test_short_recording_below_min_seconds_returns_none(self) -> None:
        streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(**kwargs)
            streams.append(stream)
            return stream

        recorder = MicRecorder(
            sample_rate=16000,
            min_seconds=0.15,
            max_seconds=5.0,
            stream_factory=factory,
        )
        assert recorder.start() is True
        # 1000 samples = 0.0625s < 0.15s
        streams[0].push(np.zeros((1000, 1), dtype=np.float32))

        assert recorder.stop() is None
        assert recorder.is_recording is False
        assert streams[0].stopped is True
        assert streams[0].closed is True

    def test_max_seconds_cap_enforced(self) -> None:
        streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(**kwargs)
            streams.append(stream)
            return stream

        recorder = MicRecorder(
            sample_rate=1000,
            channels=1,
            min_seconds=0.1,
            max_seconds=0.5,  # max 500 frames
            stream_factory=factory,
        )
        assert recorder.start() is True
        streams[0].push(np.full((300, 1), 0.5, dtype=np.float32))
        streams[0].push(np.full((400, 1), -0.5, dtype=np.float32))
        streams[0].push(np.full((300, 1), 1.0, dtype=np.float32))

        wav_bytes = recorder.stop()
        assert wav_bytes is not None
        _, _, framerate, decoded = _read_wav(wav_bytes)
        assert framerate == 1000
        assert len(decoded) == 500
        assert decoded[299] == 16384
        assert decoded[300] == -16384
        assert decoded[499] == -16384

    def test_stop_when_not_recording_is_idempotent(self) -> None:
        recorder = MicRecorder(stream_factory=lambda **kw: _FakeInputStream(**kw))
        assert recorder.is_recording is False
        assert recorder.stop() is None
        assert recorder.stop() is None

    @pytest.mark.parametrize(
        "error",
        [
            ImportError("sounddevice missing"),
            OSError("No default input device"),
            RuntimeError("PortAudio device busy"),
        ],
    )
    def test_stream_open_failure_logs_warning_and_returns_false(
        self,
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        def failing_factory(**kwargs: Any) -> Any:
            raise error

        recorder = MicRecorder(stream_factory=failing_factory)
        with caplog.at_level(logging.WARNING):
            started = recorder.start()

        assert started is False
        assert recorder.is_recording is False
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

    def test_stream_start_failure_closes_stream_and_returns_false(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(fail_on_start=OSError("device disconnected"), **kwargs)
            streams.append(stream)
            return stream

        recorder = MicRecorder(stream_factory=factory)
        with caplog.at_level(logging.WARNING):
            started = recorder.start()

        assert started is False
        assert recorder.is_recording is False
        assert streams[0].closed is True
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

    def test_stream_stop_error_still_closes_stream(self, caplog: pytest.LogCaptureFixture) -> None:
        streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(fail_on_stop=OSError("stop failed"), **kwargs)
            streams.append(stream)
            return stream

        recorder = MicRecorder(sample_rate=1000, min_seconds=0.1, stream_factory=factory)
        assert recorder.start() is True
        streams[0].push(np.full((200, 1), 0.25, dtype=np.float32))

        with caplog.at_level(logging.WARNING):
            wav_bytes = recorder.stop()

        assert wav_bytes is not None
        assert streams[0].closed is True
        assert recorder.is_recording is False

    def test_close_and_context_manager_stop_stream_and_discard_audio(self) -> None:
        streams: list[_FakeInputStream] = []

        def factory(**kwargs: Any) -> _FakeInputStream:
            stream = _FakeInputStream(**kwargs)
            streams.append(stream)
            return stream

        with MicRecorder(sample_rate=1000, min_seconds=0.1, stream_factory=factory) as recorder:
            assert recorder.start() is True
            streams[0].push(np.full((300, 1), 0.5, dtype=np.float32))
            assert recorder.is_recording is True

        assert recorder.is_recording is False
        assert streams[0].stopped is True
        assert streams[0].closed is True
        assert recorder.stop() is None

        # Explicit close() when idle is also idempotent
        recorder.close()

    def test_multithreaded_callback_during_stop_no_deadlock_and_concurrent_lifecycle(self) -> None:
        class _ThreadedInputStream:
            def __init__(self, *, callback: Any, **kwargs: Any) -> None:
                del kwargs
                self.callback = callback
                self._stop_ev = threading.Event()
                self._thread = threading.Thread(target=self._run, daemon=True)
                self.closed = False

            def _run(self) -> None:
                chunk = np.full((160, 1), 0.25, dtype=np.float32)
                while not self._stop_ev.is_set():
                    self.callback(chunk, len(chunk), None, None)
                    time.sleep(0.001)

            def start(self) -> None:
                self._thread.start()

            def stop(self) -> None:
                self._stop_ev.set()
                # Joining the audio callback thread while MicRecorder holds _lifecycle_lock
                # would deadlock if _audio_callback tried to acquire _lifecycle_lock.
                self._thread.join(timeout=2.0)
                assert not self._thread.is_alive()

            def close(self) -> None:
                self.closed = True

        created: list[_ThreadedInputStream] = []

        def factory(**kwargs: Any) -> _ThreadedInputStream:
            stream = _ThreadedInputStream(**kwargs)
            created.append(stream)
            return stream

        recorder = MicRecorder(
            sample_rate=16000,
            channels=1,
            min_seconds=0.01,
            max_seconds=2.0,
            stream_factory=factory,
        )
        assert recorder.start() is True
        time.sleep(0.03)
        wav_bytes = recorder.stop()
        assert wav_bytes is not None
        assert created[0].closed is True
        assert recorder.is_recording is False

        # Concurrent start()/stop()/close() hammer across worker threads
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                for _ in range(10):
                    if idx % 2 == 0:
                        recorder.start()
                        time.sleep(0.002)
                        recorder.stop()
                    else:
                        recorder.stop()
                        recorder.close()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        recorder.close()
        assert errors == []
        assert recorder.is_recording is False
        assert all(s.closed for s in created)


# ---------------------------------------------------------------------------
# 3. STTClient
# ---------------------------------------------------------------------------


class TestSTTClient:
    def test_timeout_validation(self) -> None:
        for bad in (0.0, -2.0, math.nan, math.inf, True):
            with pytest.raises(ValueError):
                STTClient("https://api.example.com/v1", timeout_seconds=bad)  # type: ignore[arg-type]

    @respx.mock
    async def test_transcribe_multipart_with_auth_and_default_language(self) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(1600, dtype=np.int16), sample_rate=16000)
        captured_request: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_request["headers"] = dict(request.headers)
            captured_request["body"] = request.read()
            return httpx.Response(200, json={"text": "  Should I expand now?  "})

        route = respx.post("https://api.example.com/v1/audio/transcriptions").mock(
            side_effect=handler
        )

        async with STTClient(
            "https://api.example.com/v1/",
            model="whisper-1",
            api_key="sk-secret-token",
            language="en",
        ) as client:
            result = await client.transcribe(wav_bytes)

        assert route.called
        assert result == "Should I expand now?"
        assert captured_request["headers"]["authorization"] == "Bearer sk-secret-token"
        assert "multipart/form-data" in captured_request["headers"]["content-type"]
        body: bytes = captured_request["body"]
        assert b'filename="ptt.wav"' in body
        assert b"audio/wav" in body
        assert wav_bytes in body
        assert b'name="model"' in body and b"whisper-1" in body
        assert b'name="language"' in body and b"\r\n\r\nen\r\n" in body

    @respx.mock
    async def test_transcribe_keyless_local_server_omits_authorization_and_language(self) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(800, dtype=np.int16), sample_rate=16000)
        seen_headers: dict[str, str] = {}
        seen_body: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.update(dict(request.headers))
            seen_body.append(request.read())
            return httpx.Response(200, json={"text": "local whisper ok"})

        respx.post("http://127.0.0.1:8080/v1/audio/transcriptions").mock(side_effect=handler)

        async with STTClient(
            "http://127.0.0.1:8080/v1",
            model="whisper-small",
            api_key="   ",
            language=None,
        ) as client:
            result = await client.transcribe(wav_bytes)

        assert result == "local whisper ok"
        assert "authorization" not in {k.lower() for k in seen_headers}
        assert b'name="language"' not in seen_body[0]

    @respx.mock
    async def test_transcribe_language_override_zh(self) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(800, dtype=np.int16), sample_rate=16000)
        seen_body: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_body.append(request.read())
            return httpx.Response(200, json={"text": "现在开矿还是压制？"})

        respx.post("https://api.example.com/v1/audio/transcriptions").mock(side_effect=handler)

        async with STTClient(
            "https://api.example.com/v1",
            model="whisper-1",
            language="en",
        ) as client:
            result = await client.transcribe(wav_bytes, language="zh")

        assert result == "现在开矿还是压制？"
        assert b'name="language"' in seen_body[0]
        assert b"\r\n\r\nzh\r\n" in seen_body[0]

    @respx.mock
    async def test_transcribe_text_plain_response(self) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(800, dtype=np.int16), sample_rate=16000)
        respx.post("https://api.example.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(
                200,
                text="  Build more Dryads  \n",
                headers={"Content-Type": "text/plain; charset=utf-8"},
            )
        )

        async with STTClient("https://api.example.com/v1") as client:
            result = await client.transcribe(wav_bytes)

        assert result == "Build more Dryads"

    @respx.mock
    async def test_transcribe_returns_none_on_empty_wav_or_blank_url(self) -> None:
        route = respx.post("https://api.example.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "should not call"})
        )

        async with STTClient("https://api.example.com/v1") as client:
            assert await client.transcribe(b"") is None

        async with STTClient("   ") as blank_client:
            wav_bytes = pcm_to_wav_bytes(np.zeros(400, dtype=np.int16))
            assert await blank_client.transcribe(wav_bytes) is None

        assert not route.called

    @respx.mock
    async def test_transcribe_graceful_none_on_errors_and_no_api_key_leak(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(800, dtype=np.int16))
        secret = "sk-super-secret-do-not-log"
        url = "https://api.example.com/v1/audio/transcriptions"

        # 1. HTTP 500
        respx.post(url).mock(return_value=httpx.Response(500, text="server boom"))
        with caplog.at_level(logging.WARNING):
            async with STTClient("https://api.example.com/v1", api_key=secret) as client:
                assert await client.transcribe(wav_bytes) is None
        assert secret not in caplog.text

        # 2. Timeout
        respx.post(url).mock(side_effect=httpx.ReadTimeout("timed out"))
        async with STTClient("https://api.example.com/v1", api_key=secret) as client:
            assert await client.transcribe(wav_bytes) is None

        # 3. Invalid JSON
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                text="not-json{{{",
                headers={"Content-Type": "application/json"},
            )
        )
        async with STTClient("https://api.example.com/v1") as client:
            assert await client.transcribe(wav_bytes) is None

        # 4. Non-string text field
        respx.post(url).mock(return_value=httpx.Response(200, json={"text": 12345}))
        async with STTClient("https://api.example.com/v1") as client:
            assert await client.transcribe(wav_bytes) is None

        # 5. Non-dict JSON payload
        respx.post(url).mock(return_value=httpx.Response(200, json=["unexpected"]))
        async with STTClient("https://api.example.com/v1") as client:
            assert await client.transcribe(wav_bytes) is None

        # 6. Whitespace-only text
        respx.post(url).mock(return_value=httpx.Response(200, json={"text": "   "}))
        async with STTClient("https://api.example.com/v1") as client:
            assert await client.transcribe(wav_bytes) is None

        # 7. Malformed URL -> httpx.InvalidURL handled gracefully without raising
        async with STTClient("http://[::1", api_key=secret) as bad_url_client:
            assert await bad_url_client.transcribe(wav_bytes) is None
        assert secret not in caplog.text

    @respx.mock
    async def test_client_lifecycle_owned_vs_injected(self) -> None:
        wav_bytes = pcm_to_wav_bytes(np.zeros(400, dtype=np.int16))
        respx.post("https://api.example.com/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "ok"})
        )

        # Owned client is closed on context exit and recreated if reused
        client = STTClient("https://api.example.com/v1")
        async with client:
            assert await client.transcribe(wav_bytes) == "ok"
            owned = client._client
            assert owned is not None
            assert not owned.is_closed
        assert owned.is_closed
        assert client._client is None

        # Re-using after close recreates a fresh owned client
        assert await client.transcribe(wav_bytes) == "ok"
        assert client._client is not None and not client._client.is_closed
        # Manually closing the owned client also triggers recreation on next call
        stale_owned = client._client
        await stale_owned.aclose()
        assert stale_owned.is_closed
        assert await client.transcribe(wav_bytes) == "ok"
        assert client._client is not None and client._client is not stale_owned
        await client.aclose()

        # Caller-injected client is NOT closed by STTClient.aclose() / __aexit__
        injected = _make_async_client(5.0)
        try:
            async with STTClient("https://api.example.com/v1", http_client=injected) as wrapped:
                assert await wrapped.transcribe(wav_bytes) == "ok"
            assert not injected.is_closed
        finally:
            await injected.aclose()

    def test_make_async_client_socksio_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[dict[str, Any]] = []
        sentinel = object()

        def fake_async_client(**kwargs: Any) -> Any:
            calls.append(kwargs)
            if "trust_env" not in kwargs:
                raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")
            return sentinel

        monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
        result = _make_async_client(5.0)
        assert result is sentinel
        assert calls == [{"timeout": 5.0}, {"timeout": 5.0, "trust_env": False}]

        # Non-socksio ImportError must re-raise
        def other_import_error(**kwargs: Any) -> Any:
            raise ImportError("unrelated missing module")

        monkeypatch.setattr(httpx, "AsyncClient", other_import_error)
        with pytest.raises(ImportError, match="unrelated"):
            _make_async_client(5.0)


# ---------------------------------------------------------------------------
# 4. create_stt_client & package exports
# ---------------------------------------------------------------------------


class TestCreateSttClient:
    def test_cross_origin_stt_base_url_does_not_leak_vlm_api_key(self) -> None:
        speech_cfg = SpeechConfig(
            stt_base_url="http://localhost:9000/v1",
            stt_model="faster-whisper-medium",
        )
        vlm_cfg = VLMConfig(
            base_url="https://vlm.example.com/v1",
            api_key="sk-cloud-vlm-secret",
        )
        client = create_stt_client(speech_cfg, vlm_cfg, language="zh")
        assert client is not None
        assert client.base_url == "http://localhost:9000/v1"
        assert client.model == "faster-whisper-medium"
        assert client.api_key == ""
        assert client.language == "zh"

    def test_cross_origin_stt_uses_explicit_stt_api_key_or_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("CUSTOM_STT_KEY", "sk-stt-env-secret")
        vlm_cfg = VLMConfig(base_url="https://vlm.example.com/v1", api_key="sk-vlm-secret")

        # Direct stt_api_key takes precedence
        direct_cfg = SpeechConfig(
            stt_base_url="http://localhost:9000/v1",
            stt_api_key="sk-stt-direct",
            stt_api_key_env="CUSTOM_STT_KEY",
        )
        client_direct = create_stt_client(direct_cfg, vlm_cfg, language="en")
        assert client_direct is not None
        assert client_direct.api_key == "sk-stt-direct"

        # stt_api_key_env used when stt_api_key is unset
        env_cfg = SpeechConfig(
            stt_base_url="http://localhost:9000/v1",
            stt_api_key_env="CUSTOM_STT_KEY",
        )
        client_env = create_stt_client(env_cfg, vlm_cfg, language="en")
        assert client_env is not None
        assert client_env.api_key == "sk-stt-env-secret"

    def test_same_origin_stt_base_url_inherits_vlm_api_key(self) -> None:
        speech_cfg = SpeechConfig(
            stt_base_url="https://vlm.example.com:443/audio_v2",
            stt_model="whisper-1",
        )
        vlm_cfg = VLMConfig(
            base_url="https://vlm.example.com/v1",
            api_key="sk-shared-origin-key",
        )
        client = create_stt_client(speech_cfg, vlm_cfg, language="en")
        assert client is not None
        assert client.base_url == "https://vlm.example.com:443/audio_v2"
        assert client.api_key == "sk-shared-origin-key"

    def test_falls_back_to_vlm_base_url_and_env_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("WAR3_SOLO_COACH_API_KEY", "env-key-123")
        speech_cfg = SpeechConfig(stt_base_url=None, stt_model="whisper-1")
        vlm_cfg = VLMConfig(base_url="https://vlm.example.com/v1/", api_key=None)

        client = create_stt_client(speech_cfg, vlm_cfg, language="en")
        assert client is not None
        assert client.base_url == "https://vlm.example.com/v1/"
        assert client.model == "whisper-1"
        assert client.api_key == "env-key-123"
        assert client.language == "en"

    def test_returns_none_when_no_base_url(self) -> None:
        speech_cfg = SpeechConfig(stt_base_url=None)
        vlm_cfg = VLMConfig(base_url="   ")
        assert create_stt_client(speech_cfg, vlm_cfg, language="en") is None

    def test_voice_package_exports(self) -> None:
        for name in ("MicRecorder", "STTClient", "create_stt_client", "pcm_to_wav_bytes"):
            assert hasattr(voice_pkg, name)
            assert name in voice_pkg.__all__
