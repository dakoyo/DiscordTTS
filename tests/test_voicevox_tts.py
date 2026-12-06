"""Tests for VoicevoxWebEngine fast/slow API synthesis, fallback, key rotation, and config."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pytest

from discord_tts.config import AppConfig
from discord_tts.tts.base import QuotaExceededError, SynthesisRequest, TTSError
from discord_tts.tts.engines.aquestalk import AQUESTALK10_VOICES
from discord_tts.tts.engines.edge import EDGE_JAPANESE_VOICE_NAMES
from discord_tts.tts.engines.gemini import GEMINI_JAPANESE_VOICES
from discord_tts.tts.engines.google_cloud import GOOGLE_CLOUD_JAPANESE_VOICES
from discord_tts.tts.engines.voicevox import (
    JST,
    VOICEVOX_EXTRA_VOICES,
    VOICEVOX_FAST_AUDIO_URL,
    VOICEVOX_JAPANESE_VOICES,
    VOICEVOX_SLOW_SYNTHESIS_URL,
    VoicevoxWebEngine,
    map_voicevox_pitch,
    next_jst_reset_timestamp,
)
from discord_tts.tts.registry import create_default_registry


class _FakeHttpResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        body: bytes = b"",
        json_data: Any | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._body = body
        self._json_data = json_data
        self.headers = headers or {}
        if json_data is not None and not body:
            self._body = json.dumps(json_data).encode("utf-8")

    async def __aenter__(self) -> _FakeHttpResponse:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb

    async def read(self) -> bytes:
        return self._body

    async def json(self, *, content_type: str | None = None) -> Any:
        del content_type
        if self._json_data is not None:
            return self._json_data
        return json.loads(self._body.decode("utf-8"))


class _FakeHttpSession:
    def __init__(self, handler: Callable[[str, str, dict[str, Any]], _FakeHttpResponse]) -> None:
        self.closed = False
        self._handler = handler
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.post_calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def post(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> _FakeHttpResponse:
        call_params = params or {}
        call_data = data or {}
        merged = {**call_params, **call_data}
        self.calls.append(("POST", url, merged))
        self.post_calls.append((url, call_params, call_data))
        return self._handler("POST", url, merged)

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> _FakeHttpResponse:
        call_params = params or {}
        self.calls.append(("GET", url, call_params))
        return self._handler("GET", url, call_params)


def test_voicevox_curated_voices_unique_and_disjoint() -> None:
    assert len(VOICEVOX_JAPANESE_VOICES) == 14
    assert len(VOICEVOX_EXTRA_VOICES) == 8

    all_vv = (*VOICEVOX_JAPANESE_VOICES, *VOICEVOX_EXTRA_VOICES)
    ids = [v.voice_id for v in all_vv]
    names = [v.name for v in all_vv]
    assert len(ids) == 22
    assert len(ids) == len(set(ids))
    assert len(names) == len(set(names))
    assert all(name.startswith("[VV] ") for name in names)
    assert all(v.engine_id == "voicevox" for v in all_vv)

    other_names = (
        set(EDGE_JAPANESE_VOICE_NAMES.values())
        | {v.name for v in GOOGLE_CLOUD_JAPANESE_VOICES}
        | {v.name for v in GEMINI_JAPANESE_VOICES}
        | {v.name for v in AQUESTALK10_VOICES}
    )
    assert set(names).isdisjoint(other_names)


def test_voicevox_helpers_pitch_and_jst_reset() -> None:
    assert map_voicevox_pitch(0.0) == 0.0
    assert map_voicevox_pitch(1.0) == 0.15
    assert map_voicevox_pitch(-1.0) == -0.15
    assert map_voicevox_pitch(2.5) == 0.15
    assert map_voicevox_pitch(-2.5) == -0.15

    before_9 = datetime(2026, 12, 6, 8, 59, tzinfo=JST).timestamp()
    same_day_9 = datetime(2026, 12, 6, 9, 0, tzinfo=JST).timestamp()
    after_9 = datetime(2026, 12, 6, 13, 0, tzinfo=JST).timestamp()
    next_day_9 = datetime(2026, 12, 7, 9, 0, tzinfo=JST).timestamp()

    assert next_jst_reset_timestamp(before_9) == same_day_9
    assert next_jst_reset_timestamp(same_day_9) == next_day_9
    assert next_jst_reset_timestamp(after_9) == next_day_9


async def test_voicevox_fast_api_success() -> None:
    def _handler(method: str, url: str, payload: dict[str, Any]) -> _FakeHttpResponse:
        assert method == "POST"
        assert url == VOICEVOX_FAST_AUDIO_URL
        return _FakeHttpResponse(
            status=200,
            body=b"RIFF-fast-wav",
            headers={"Content-Type": "audio/wav"},
        )

    session = _FakeHttpSession(_handler)
    engine = VoicevoxWebEngine(
        api_keys=("fast-key-1",),
        session=session,  # type: ignore[arg-type]
    )
    assert engine.resolve_voice_label("3") == "[VV] ずんだもん"
    assert len(await engine.list_voices("ja")) == 14

    result = await engine.synthesize(
        SynthesisRequest(
            text="  こんにちはなのだ  ",
            voice_id="3",
            speed=1.25,
            pitch=0.5,
        )
    )
    assert result.audio_bytes == b"RIFF-fast-wav"
    assert result.audio_format == "wav"
    assert session.post_calls == [
        (
            VOICEVOX_FAST_AUDIO_URL,
            {
                "speaker": "3",
                "speed": "1.25",
                "pitch": "0.075",
                "intonationScale": "1",
            },
            {
                "key": "fast-key-1",
                "text": "こんにちはなのだ",
            },
        )
    ]

    with pytest.raises(TTSError):
        await engine.synthesize(SynthesisRequest(text="   ", voice_id="3"))


async def test_voicevox_fast_key_rotation_slow_fallback_and_jst_recovery() -> None:
    current_time = datetime(2026, 12, 6, 8, 30, tzinfo=JST).timestamp()
    reset_9 = datetime(2026, 12, 6, 9, 0, tzinfo=JST).timestamp()
    poll_count = 0

    def _handler(method: str, url: str, payload: dict[str, Any]) -> _FakeHttpResponse:
        nonlocal poll_count
        if method == "POST" and url == VOICEVOX_FAST_AUDIO_URL:
            key = payload["key"]
            if key in {"key-1", "key-2"} and current_time < reset_9:
                return _FakeHttpResponse(
                    status=400,
                    json_data={"errorMessage": "notEnoughPoints"},
                )
            return _FakeHttpResponse(
                status=200,
                body=f"RIFF-from-{key}".encode(),
                headers={"Content-Type": "audio/wav"},
            )

        if method == "GET" and url == VOICEVOX_SLOW_SYNTHESIS_URL:
            return _FakeHttpResponse(
                status=200,
                json_data={
                    "success": True,
                    "audioStatusUrl": "https://audio1.tts.quest/v1/data/abc/status.json",
                    "mp3DownloadUrl": "https://audio1.tts.quest/v1/data/abc/audio.mp3",
                    "wavDownloadUrl": "https://audio1.tts.quest/v1/data/abc/audio.wav",
                },
            )

        if method == "GET" and url == "https://audio1.tts.quest/v1/data/abc/status.json":
            poll_count += 1
            return _FakeHttpResponse(
                status=200,
                json_data={"isAudioReady": poll_count >= 2, "isAudioError": False},
            )

        if method == "GET" and url == "https://audio1.tts.quest/v1/data/abc/audio.mp3":
            return _FakeHttpResponse(status=200, body=b"ID3-slow-mp3")

        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    session = _FakeHttpSession(_handler)
    engine = VoicevoxWebEngine(
        api_keys=("key-1", "key-2"),
        slow_poll_interval=0.0,
        session=session,  # type: ignore[arg-type]
        now_fn=lambda: current_time,
    )

    # First call: key-1 and key-2 both hit notEnoughPoints -> falls back to slow API v3
    res1 = await engine.synthesize(SynthesisRequest(text="テスト1", voice_id="8"))
    assert res1.audio_bytes == b"ID3-slow-mp3"
    assert res1.audio_format == "mp3"
    assert poll_count == 2
    assert [c[2].get("key") for c in session.calls if c[0] == "POST"] == ["key-1", "key-2"]

    # Second call before 09:00 JST: skips paused key-1 & key-2 directly to slow API
    session.calls.clear()
    poll_count = 0
    res2 = await engine.synthesize(SynthesisRequest(text="テスト2", voice_id="8"))
    assert res2.audio_bytes == b"ID3-slow-mp3"
    assert not any(c[0] == "POST" for c in session.calls)

    # Advance past 09:00 JST: key-1 automatically resumes fast API
    current_time = datetime(2026, 12, 6, 9, 1, tzinfo=JST).timestamp()
    session.calls.clear()
    res3 = await engine.synthesize(SynthesisRequest(text="テスト3", voice_id="8"))
    assert res3.audio_bytes == b"RIFF-from-key-1"
    assert res3.audio_format == "wav"


async def test_voicevox_invalid_key_marked_permanently_invalid_and_falls_back() -> None:
    current_time = datetime(2026, 12, 6, 8, 30, tzinfo=JST).timestamp()

    def _handler(method: str, url: str, payload: dict[str, Any]) -> _FakeHttpResponse:
        del payload
        if method == "POST":
            return _FakeHttpResponse(
                status=401,
                json_data={"errorMessage": "invalidApiKey"},
            )
        if url == VOICEVOX_SLOW_SYNTHESIS_URL:
            return _FakeHttpResponse(
                status=200,
                json_data={
                    "success": True,
                    "wavDownloadUrl": "https://audio1.tts.quest/v1/data/xyz/audio.wav",
                },
            )
        if url == "https://audio1.tts.quest/v1/data/xyz/audio.wav":
            return _FakeHttpResponse(status=200, body=b"RIFF-slow-wav")
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    session = _FakeHttpSession(_handler)
    engine = VoicevoxWebEngine(
        api_keys=("bad-key",),
        session=session,  # type: ignore[arg-type]
        now_fn=lambda: current_time,
    )

    res1 = await engine.synthesize(SynthesisRequest(text="無効キーテスト", voice_id="2"))
    assert res1.audio_bytes == b"RIFF-slow-wav"
    assert res1.audio_format == "wav"

    # Even after JST 09:00 next day, permanently invalid key is not retried
    current_time = datetime(2026, 12, 7, 10, 0, tzinfo=JST).timestamp()
    session.calls.clear()
    res2 = await engine.synthesize(SynthesisRequest(text="翌日も無効", voice_id="2"))
    assert res2.audio_bytes == b"RIFF-slow-wav"
    assert not any(c[0] == "POST" for c in session.calls)


async def test_voicevox_slow_api_retry_after_and_quota_error() -> None:
    now_value = 1_000.0
    attempts = 0

    def _retry_then_ok(method: str, url: str, payload: dict[str, Any]) -> _FakeHttpResponse:
        nonlocal attempts
        del method, payload
        if url == VOICEVOX_SLOW_SYNTHESIS_URL:
            attempts += 1
            if attempts == 1:
                return _FakeHttpResponse(
                    status=429,
                    json_data={"success": False, "retryAfter": 0.01},
                )
            return _FakeHttpResponse(
                status=200,
                json_data={
                    "success": True,
                    "mp3DownloadUrl": "https://audio1.tts.quest/v1/data/ok/audio.mp3",
                },
            )
        if url == "https://audio1.tts.quest/v1/data/ok/audio.mp3":
            return _FakeHttpResponse(status=200, body=b"ID3-retry-ok")
        raise AssertionError(f"Unexpected URL: {url}")

    retry_engine = VoicevoxWebEngine(
        slow_max_retry_wait=1.0,
        session=_FakeHttpSession(_retry_then_ok),  # type: ignore[arg-type]
        now_fn=lambda: now_value,
    )
    res = await retry_engine.synthesize(SynthesisRequest(text="リトライ", voice_id="3"))
    assert res.audio_bytes == b"ID3-retry-ok"
    assert attempts == 2

    # Long retryAfter -> sets cooldown and raises QuotaExceededError
    long_session = _FakeHttpSession(
        lambda m, u, p: _FakeHttpResponse(
            status=429,
            json_data={"success": False, "retryAfter": 30},
        )
    )
    long_engine = VoicevoxWebEngine(
        slow_max_retry_wait=5.0,
        session=long_session,  # type: ignore[arg-type]
        now_fn=lambda: now_value,
    )
    with pytest.raises(QuotaExceededError):
        await long_engine.synthesize(SynthesisRequest(text="混雑", voice_id="3"))

    # Next call during cooldown raises immediately without issuing HTTP call
    calls_before = len(long_session.calls)
    with pytest.raises(QuotaExceededError):
        await long_engine.synthesize(SynthesisRequest(text="待機中", voice_id="3"))
    assert len(long_session.calls) == calls_before

    # isAudioError: True -> raises QuotaExceededError
    def _status_err(method: str, url: str, payload: dict[str, Any]) -> _FakeHttpResponse:
        del method, payload
        if url == VOICEVOX_SLOW_SYNTHESIS_URL:
            return _FakeHttpResponse(
                status=200,
                json_data={
                    "success": True,
                    "audioStatusUrl": "https://audio1.tts.quest/v1/data/err/status.json",
                    "mp3DownloadUrl": "https://audio1.tts.quest/v1/data/err/audio.mp3",
                },
            )
        return _FakeHttpResponse(
            status=200,
            json_data={"isAudioReady": False, "isAudioError": True},
        )

    err_engine = VoicevoxWebEngine(
        session=_FakeHttpSession(_status_err),  # type: ignore[arg-type]
    )
    with pytest.raises(QuotaExceededError):
        await err_engine.synthesize(SynthesisRequest(text="合成エラー", voice_id="3"))


def test_registry_voicevox_registration_and_config_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_reg = create_default_registry(AppConfig(discord_token="t"))
    assert default_reg.has("voicevox")

    disabled_reg = create_default_registry(
        AppConfig(discord_token="t", voicevox_enabled=False)
    )
    assert not disabled_reg.has("voicevox")

    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("VOICEVOX_API_KEY", " key1 , key2 ,, key3 ")
    monkeypatch.setenv("VOICEVOX_ENABLED", "true")
    cfg = AppConfig.from_env(load_env_file=False)
    assert cfg.voicevox_enabled is True
    assert cfg.voicevox_api_keys == ("key1", "key2", "key3")

    monkeypatch.setenv("VOICEVOX_ENABLED", "off")
    cfg_off = AppConfig.from_env(load_env_file=False)
    assert cfg_off.voicevox_enabled is False


async def test_voicevox_expands_with_extra_voices_when_gemini_is_absent() -> None:
    without_gemini = create_default_registry(AppConfig(discord_token="t"))
    assert not without_gemini.has("gemini")
    vv_expanded = without_gemini.get("voicevox")
    expanded_voices = await vv_expanded.list_voices()
    assert len(expanded_voices) == 22
    assert vv_expanded.resolve_voice_label("23") == "[VV] WhiteCUL"

    with_gemini = create_default_registry(
        AppConfig(discord_token="t", gemini_api_key="AIza-test")
    )
    assert with_gemini.has("gemini")
    vv_standard = with_gemini.get("voicevox")
    assert len(await vv_standard.list_voices()) == 14
    # Label resolution still supports extra IDs cleanly
    assert vv_standard.resolve_voice_label("23") == "[VV] WhiteCUL"
