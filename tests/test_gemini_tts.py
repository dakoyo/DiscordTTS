"""Tests for GeminiTTSEngine prebuilt voices, Interactions API payload, and 429 cooldown."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import pytest

from discord_tts.config import AppConfig
from discord_tts.tts.base import QuotaExceededError, SynthesisRequest, TTSError
from discord_tts.tts.engines.edge import EDGE_JAPANESE_VOICE_NAMES
from discord_tts.tts.engines.gemini import (
    GEMINI_JAPANESE_VOICES,
    GeminiTTSEngine,
    _is_rate_limit_error,
    build_style_hint,
)
from discord_tts.tts.engines.google_cloud import GOOGLE_CLOUD_JAPANESE_VOICES
from discord_tts.tts.registry import create_default_registry


class _FakeInteractions:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self.interactions = _FakeInteractions(handler)
        self.aio = SimpleNamespace(interactions=self.interactions, aclose=self._aclose)
        self.closed = False
        self.aclosed = False

    async def _aclose(self) -> None:
        self.aclosed = True

    def close(self) -> None:
        self.closed = True


class _RateLimitError(Exception):
    def __init__(self, message: str = "Too Many Requests", code: int = 429) -> None:
        super().__init__(message)
        self.code = code


def test_curated_voices_unique_and_total_25_across_engines() -> None:
    assert len(GEMINI_JAPANESE_VOICES) == 8

    edge_names = set(EDGE_JAPANESE_VOICE_NAMES.values())
    google_names = {v.name for v in GOOGLE_CLOUD_JAPANESE_VOICES}
    gemini_names = [v.name for v in GEMINI_JAPANESE_VOICES]
    assert all(name.startswith("[Gemini] ") for name in gemini_names)

    assert len(gemini_names) == len(set(gemini_names))
    assert set(gemini_names).isdisjoint(edge_names)
    assert set(gemini_names).isdisjoint(google_names)
    assert len(edge_names | google_names | set(gemini_names)) == (
        len(edge_names) + len(google_names) + len(gemini_names)
    )


def test_build_style_hint() -> None:
    assert build_style_hint(1.0, 0.0) is None
    assert build_style_hint(1.2, 0.3) is None
    assert build_style_hint(1.4, 0.0) == "speaking briskly"
    assert build_style_hint(0.7, 0.0) == "speaking slowly"
    assert build_style_hint(1.0, 0.5) == "higher-pitched tone"
    assert build_style_hint(1.3, -0.5) == "speaking briskly, deeper tone"


async def test_gemini_synthesize_payload_and_wav_output() -> None:
    encoded_wav = base64.b64encode(b"RIFF-fake-wav").decode("ascii")

    def _ok_handler(kwargs: dict[str, Any]) -> Any:
        del kwargs
        return SimpleNamespace(
            output_audio=SimpleNamespace(data=encoded_wav, mime_type="audio/wav")
        )

    fake_client = _FakeClient(_ok_handler)
    engine = GeminiTTSEngine(
        api_key="AIza-gemini-key",
        model="gemini-3.8-flash-lite-tts",
        client=fake_client,
    )
    assert engine.resolve_voice_label("Zephyr") == "[Gemini] Zephyr"
    assert len(await engine.list_voices("ja")) == 8

    # Default speed/pitch -> omits annotations
    res1 = await engine.synthesize(
        SynthesisRequest(text="こんにちは", voice_id="Zephyr", speed=1.0, pitch=0.0)
    )
    assert res1.audio_bytes == b"RIFF-fake-wav"
    assert res1.audio_format == "wav"
    call1 = fake_client.interactions.calls[0]
    assert call1["model"] == "gemini-3.8-flash-lite-tts"
    assert call1["response_format"] == {"type": "audio"}
    assert call1["generation_config"] == {"speech_config": [{"voice": "Zephyr"}]}
    assert call1["store"] is False
    assert call1["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": "こんにちは"}]}
    ]

    # Adjusted speed/pitch -> includes speech_metadata style annotation
    await engine.synthesize(
        SynthesisRequest(text="おはよう", voice_id="Achird", speed=1.4, pitch=0.5)
    )
    call2 = fake_client.interactions.calls[1]
    assert call2["generation_config"] == {"speech_config": [{"voice": "Achird"}]}
    assert call2["input"] == [
        {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": "おはよう",
                    "annotations": [
                        {
                            "type": "speech_metadata",
                            "style": "speaking briskly, higher-pitched tone",
                        }
                    ],
                }
            ],
        }
    ]


async def test_gemini_rate_limit_triggers_cooldown_and_non_429_does_not() -> None:
    def _rate_limit_handler(kwargs: dict[str, Any]) -> Any:
        del kwargs
        raise _RateLimitError("RESOURCE_EXHAUSTED", code=429)

    rl_client = _FakeClient(_rate_limit_handler)
    rl_engine = GeminiTTSEngine(
        api_key="AIza-gemini-key",
        rate_limit_cooldown=60.0,
        client=rl_client,
    )

    with pytest.raises(QuotaExceededError):
        await rl_engine.synthesize(SynthesisRequest(text="テスト1", voice_id="Zephyr"))
    assert len(rl_client.interactions.calls) == 1

    # Immediate second call raises QuotaExceededError from cooldown without hitting API
    with pytest.raises(QuotaExceededError):
        await rl_engine.synthesize(SynthesisRequest(text="テスト2", voice_id="Zephyr"))
    assert len(rl_client.interactions.calls) == 1

    # Non-429 error raises TTSError and does NOT activate cooldown
    attempts = 0

    def _transient_handler(kwargs: dict[str, Any]) -> Any:
        nonlocal attempts
        del kwargs
        attempts += 1
        if attempts == 1:
            raise RuntimeError("500 internal error")
        return SimpleNamespace(output_audio=SimpleNamespace(data=b"RIFF-ok"))

    err_client = _FakeClient(_transient_handler)
    err_engine = GeminiTTSEngine(api_key="AIza-gemini-key", client=err_client)
    with pytest.raises(TTSError):
        await err_engine.synthesize(SynthesisRequest(text="失敗", voice_id="Zephyr"))
    res = await err_engine.synthesize(SynthesisRequest(text="成功", voice_id="Zephyr"))
    assert res.audio_bytes == b"RIFF-ok"
    assert attempts == 2


def test_registry_registers_gemini_only_when_api_key_present() -> None:
    without_key = create_default_registry(AppConfig(discord_token="t"))
    assert not without_key.has("gemini")

    with_key = create_default_registry(
        AppConfig(
            discord_token="t",
            gemini_api_key="AIza-gemini",
            gemini_tts_model="gemini-3.8-flash-tts",
        )
    )
    assert with_key.has("gemini")
    assert with_key.get("gemini")._model == "gemini-3.8-flash-tts"  # type: ignore[attr-defined]


def test_is_rate_limit_error_variants() -> None:
    assert _is_rate_limit_error(RuntimeError("Too Many Requests"))
    assert _is_rate_limit_error(RuntimeError("too_many_requests"))
    assert _is_rate_limit_error(RuntimeError("Rate limit exceeded"))
    assert _is_rate_limit_error(RuntimeError("You exceeded your current quota"))
    assert _is_rate_limit_error(
        SimpleNamespace(raw_response=SimpleNamespace(status_code=429))  # type: ignore[arg-type]
    )

    inner = _RateLimitError("RESOURCE_EXHAUSTED", code=429)
    try:
        try:
            raise inner
        except _RateLimitError as cause:
            raise RuntimeError("wrapped error") from cause
    except RuntimeError as outer:
        assert _is_rate_limit_error(outer)

    assert not _is_rate_limit_error(RuntimeError("500 internal server error"))


async def test_gemini_client_disables_sdk_retries_on_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    httpx2 = pytest.importorskip("httpx2")
    from google import genai as real_genai

    class _Mock429Transport(httpx2.AsyncBaseTransport):
        def __init__(self) -> None:
            self.calls = 0

        async def handle_async_request(self, request: Any) -> Any:
            self.calls += 1
            return httpx2.Response(
                429,
                headers={"Retry-After": "60"},
                json={"error": {"code": "too_many_requests", "message": "Too Many Requests"}},
                request=request,
            )

    transport = _Mock429Transport()
    async_client = httpx2.AsyncClient(transport=transport)
    captured_http_options: list[dict[str, Any]] = []
    orig_client = real_genai.Client

    def _patched_client(*, api_key: str, http_options: dict[str, Any]) -> Any:
        captured_http_options.append(dict(http_options))
        opts = {**http_options, "httpx_async_client": async_client}
        return orig_client(api_key=api_key, http_options=opts)

    monkeypatch.setattr("discord_tts.tts.engines.gemini.genai.Client", _patched_client)

    engine = GeminiTTSEngine(api_key="AIza-test", rate_limit_cooldown=60.0)
    try:
        with pytest.raises(QuotaExceededError):
            await engine.synthesize(SynthesisRequest(text="テスト", voice_id="Zephyr"))

        # SDK retry loop must be disabled (1 HTTP attempt, no 60s Retry-After sleep)
        assert transport.calls == 1
        assert captured_http_options == [
            {
                "api_version": "v1beta",
                "timeout": 15000,
                "retry_options": {"attempts": 1},
            }
        ]

        # Cooldown skips API call on the follow-up synthesis attempt
        with pytest.raises(QuotaExceededError):
            await engine.synthesize(SynthesisRequest(text="テスト2", voice_id="Zephyr"))
        assert transport.calls == 1
    finally:
        await engine.close()


async def test_gemini_failed_interaction_errors_trigger_quota_or_tts_error() -> None:
    def _failed_rl_handler(kwargs: dict[str, Any]) -> Any:
        del kwargs
        return SimpleNamespace(
            status="failed",
            output_audio=None,
            errors=[{"code": "too_many_requests", "message": "Too Many Requests"}],
        )

    rl_engine = GeminiTTSEngine(
        api_key="AIza-test",
        rate_limit_cooldown=60.0,
        client=_FakeClient(_failed_rl_handler),
    )
    with pytest.raises(QuotaExceededError):
        await rl_engine.synthesize(SynthesisRequest(text="テスト", voice_id="Zephyr"))
    assert rl_engine._cooldown_until > 0

    def _failed_other_handler(kwargs: dict[str, Any]) -> Any:
        del kwargs
        return SimpleNamespace(
            status="failed",
            output_audio=None,
            errors=[{"code": "internal_error", "message": "backend error"}],
        )

    other_engine = GeminiTTSEngine(
        api_key="AIza-test",
        client=_FakeClient(_failed_other_handler),
    )
    with pytest.raises(TTSError) as exc_info:
        await other_engine.synthesize(SynthesisRequest(text="テスト", voice_id="Zephyr"))
    assert not isinstance(exc_info.value, QuotaExceededError)
