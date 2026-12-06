"""Tests for GoogleCloudTTSEngine synthesis, voice catalog, and monthly quota guard."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import QuotaExceededError, SynthesisRequest, TTSError
from discord_tts.tts.engines.edge import EDGE_JAPANESE_VOICE_NAMES
from discord_tts.tts.engines.google_cloud import (
    GOOGLE_CLOUD_JAPANESE_VOICES,
    GoogleCloudTTSEngine,
    tier_for_voice,
)


class _FakeResponse:
    def __init__(self, status: int, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status = status
        self._payload = payload or {}
        self._text = text

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb

    async def json(self) -> dict[str, Any]:
        return self._payload

    async def text(self) -> str:
        return self._text


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self.closed = False
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
        self.requests.append({"url": url, "headers": headers, "json": json})
        return self.response


def test_curated_voices_count_uniqueness_and_tier_mapping() -> None:
    assert len(GOOGLE_CLOUD_JAPANESE_VOICES) == 15

    names = [v.name for v in GOOGLE_CLOUD_JAPANESE_VOICES]
    assert all(name.startswith("[GCP] ") for name in names)
    assert len(names) == len(set(names))
    bare_names = [name.removeprefix("[GCP] ") for name in names]
    edge_bare = {name.removeprefix("[Edge] ") for name in EDGE_JAPANESE_VOICE_NAMES.values()}
    assert set(bare_names).isdisjoint(edge_bare)

    assert tier_for_voice("ja-JP-Wavenet-A") == "wavenet"
    assert tier_for_voice("ja-JP-Neural2-B") == "neural2"
    assert tier_for_voice("ja-JP-Chirp3-HD-Aoede") == "chirp3_hd"
    assert tier_for_voice("ja-JP-Standard-A") == "standard"


async def test_google_cloud_synthesize_wavenet_and_chirp3_payloads() -> None:
    storage = SQLiteStorage(":memory:")
    encoded_audio = base64.b64encode(b"fake-mp3-bytes").decode("ascii")

    # WaveNet request includes pitch in audioConfig
    wavenet_session = _FakeSession(_FakeResponse(200, {"audioContent": encoded_audio}))
    engine = GoogleCloudTTSEngine(
        api_key="AIza-test-key",
        usage_tracker=storage,
        session=wavenet_session,  # type: ignore[arg-type]
    )
    assert engine.resolve_voice_label("ja-JP-Wavenet-A") == "[GCP] あかり"
    assert len(await engine.list_voices("ja")) == 15

    res1 = await engine.synthesize(
        SynthesisRequest(text="こんにちは", voice_id="ja-JP-Wavenet-A", speed=1.25, pitch=0.5)
    )
    assert res1.audio_bytes == b"fake-mp3-bytes"
    assert res1.audio_format == "mp3"
    assert len(wavenet_session.requests) == 1
    req1 = wavenet_session.requests[0]
    assert req1["headers"]["X-Goog-Api-Key"] == "AIza-test-key"
    assert req1["json"]["audioConfig"]["audioEncoding"] == "MP3"
    assert req1["json"]["audioConfig"]["speakingRate"] == 1.25
    assert req1["json"]["audioConfig"]["pitch"] == 3.0
    assert storage.get_monthly_usage("google_cloud", "wavenet") == 5

    # Chirp 3: HD request omits pitch from audioConfig
    chirp_session = _FakeSession(_FakeResponse(200, {"audioContent": encoded_audio}))
    chirp_engine = GoogleCloudTTSEngine(
        api_key="AIza-test-key",
        usage_tracker=storage,
        session=chirp_session,  # type: ignore[arg-type]
    )
    await chirp_engine.synthesize(
        SynthesisRequest(
            text="テスト",
            voice_id="ja-JP-Chirp3-HD-Aoede",
            speed=1.1,
            pitch=0.5,
        )
    )
    req2 = chirp_session.requests[0]
    assert "pitch" not in req2["json"]["audioConfig"]
    assert req2["json"]["audioConfig"]["speakingRate"] == 1.1
    assert storage.get_monthly_usage("google_cloud", "chirp3_hd") == 3
    storage.close()


async def test_google_cloud_quota_guard_blocks_before_http_and_http_error_does_not_charge() -> None:
    storage = SQLiteStorage(":memory:")
    fake_session = _FakeSession(_FakeResponse(200, {"audioContent": "YWJj"}))
    engine = GoogleCloudTTSEngine(
        api_key="AIza-test-key",
        usage_tracker=storage,
        quota_ratio=0.8,
        session=fake_session,  # type: ignore[arg-type]
    )

    limit = engine.monthly_limit_for_tier("neural2")
    assert limit == 800_000
    storage.add_monthly_usage("google_cloud", "neural2", limit - 2)

    # 3 chars exceeds remaining 2 chars -> raises QuotaExceededError without HTTP request
    with pytest.raises(QuotaExceededError):
        await engine.synthesize(SynthesisRequest(text="あいう", voice_id="ja-JP-Neural2-B"))
    assert fake_session.requests == []

    # 2 chars fits within remaining 2 chars -> succeeds
    await engine.synthesize(SynthesisRequest(text="あい", voice_id="ja-JP-Neural2-B"))
    assert len(fake_session.requests) == 1
    assert storage.get_monthly_usage("google_cloud", "neural2") == limit

    # HTTP 403 on wavenet -> raises TTSError and does NOT record usage
    err_session = _FakeSession(_FakeResponse(403, text="Forbidden"))
    err_engine = GoogleCloudTTSEngine(
        api_key="AIza-bad-key",
        usage_tracker=storage,
        session=err_session,  # type: ignore[arg-type]
    )
    with pytest.raises(TTSError):
        await err_engine.synthesize(SynthesisRequest(text="失敗テスト", voice_id="ja-JP-Wavenet-A"))
    assert storage.get_monthly_usage("google_cloud", "wavenet") == 0
    storage.close()
