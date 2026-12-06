"""Tests for TTSRegistry and EdgeTTSEngine."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from discord_tts.tts.base import (
    EngineNotFoundError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)
from discord_tts.tts.engines.edge import EdgeTTSEngine, format_pitch, format_rate
from discord_tts.tts.registry import TTSRegistry


class _DummyEngine(TTSEngine):
    def __init__(self, engine_id: str, default_voice: str = "dummy-voice") -> None:
        self._engine_id = engine_id
        self._default_voice = default_voice
        self.closed = False

    @property
    def engine_id(self) -> str:
        return self._engine_id

    @property
    def display_name(self) -> str:
        return f"Dummy ({self._engine_id})"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        return SynthesisResult(audio_bytes=b"dummy", audio_format="wav")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return [VoiceInfo(voice_id=self._default_voice, name="Dummy", language="ja-JP")]

    async def close(self) -> None:
        self.closed = True


def test_format_rate_and_pitch_clamping() -> None:
    assert format_rate(1.0) == "+0%"
    assert format_rate(1.25) == "+25%"
    assert format_rate(0.8) == "-20%"
    assert format_rate(5.0) == "+100%"
    assert format_rate(0.1) == "-50%"

    assert format_pitch(0.0) == "+0Hz"
    assert format_pitch(0.5) == "+25Hz"
    assert format_pitch(-0.5) == "-25Hz"
    assert format_pitch(3.0) == "+50Hz"
    assert format_pitch(-3.0) == "-50Hz"


async def test_registry_register_get_default_and_close() -> None:
    registry = TTSRegistry()
    with pytest.raises(EngineNotFoundError):
        registry.get_default()

    first = _DummyEngine("first")
    second = _DummyEngine("second")
    registry.register(first)
    registry.register(second)

    assert registry.default_engine_id == "first"
    registry.set_default("second")
    assert registry.get_default() is second
    assert [e.engine_id for e in registry.list_engines()] == ["first", "second"]

    with pytest.raises(EngineNotFoundError):
        registry.get("missing")

    await registry.close_all()
    assert first.closed is True
    assert second.closed is True


async def test_edge_engine_synthesize_and_empty_error(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeCommunicate:
        def __init__(self, *, text: str, voice: str, rate: str, pitch: str) -> None:
            captured["text"] = text
            captured["voice"] = voice
            captured["rate"] = rate
            captured["pitch"] = pitch

        async def stream(self) -> AsyncIterator[dict[str, Any]]:
            yield {"type": "audio", "data": b"part1"}
            yield {"type": "WordBoundary", "data": b"ignored"}
            yield {"type": "audio", "data": b"part2"}

    monkeypatch.setattr("discord_tts.tts.engines.edge.edge_tts.Communicate", _FakeCommunicate)

    engine = EdgeTTSEngine(default_voice_id="ja-JP-NanamiNeural")
    result = await engine.synthesize(
        SynthesisRequest(
            text="  こんにちは  ",
            voice_id="ja-JP-KeitaNeural",
            speed=1.25,
            pitch=-0.5,
        )
    )
    assert result.audio_bytes == b"part1part2"
    assert result.audio_format == "mp3"
    assert captured == {
        "text": "こんにちは",
        "voice": "ja-JP-KeitaNeural",
        "rate": "+25%",
        "pitch": "-25Hz",
    }

    with pytest.raises(TTSError):
        await engine.synthesize(SynthesisRequest(text="   ", voice_id="ja-JP-NanamiNeural"))


async def test_edge_engine_list_voices_japanese_only_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    async def _fake_list_voices() -> list[dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        return [
            {
                "ShortName": "en-US-JennyNeural",
                "LocalName": "Jenny",
                "Locale": "en-US",
                "Gender": "Female",
            },
            {
                "ShortName": "ja-JP-KeitaNeural",
                "LocalName": "Keita",
                "Locale": "ja-JP",
                "Gender": "Male",
            },
            {
                "ShortName": "ja-JP-NanamiNeural",
                "LocalName": "Nanami",
                "Locale": "ja-JP",
                "Gender": "Female",
            },
        ]

    monkeypatch.setattr("discord_tts.tts.engines.edge.edge_tts.list_voices", _fake_list_voices)

    engine = EdgeTTSEngine(default_voice_id="ja-JP-NanamiNeural", voice_cache_ttl=3600.0)
    assert engine.resolve_voice_label("ja-JP-NanamiNeural") == "[Edge] ななみ"
    assert engine.resolve_voice_label("ja-JP-KeitaNeural") == "[Edge] けいた"

    all_voices = await engine.list_voices()
    assert [(v.voice_id, v.name, v.gender) for v in all_voices] == [
        ("ja-JP-NanamiNeural", "[Edge] ななみ", "女性"),
        ("ja-JP-KeitaNeural", "[Edge] けいた", "男性"),
    ]

    ja_voices = await engine.list_voices(language="ja")
    assert [v.voice_id for v in ja_voices] == ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"]
    assert call_count == 1


class _VoiceListEngine(TTSEngine):
    def __init__(self, engine_id: str, voices: list[VoiceInfo]) -> None:
        self._engine_id = engine_id
        self._voices = voices

    @property
    def engine_id(self) -> str:
        return self._engine_id

    @property
    def display_name(self) -> str:
        return self._engine_id

    @property
    def default_voice_id(self) -> str:
        return self._voices[0].voice_id

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        return SynthesisResult(audio_bytes=b"dummy", audio_format="wav")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        del language
        return list(self._voices)


async def test_registry_unified_voice_lookup_and_routing() -> None:
    registry = TTSRegistry()
    edge_stub = _VoiceListEngine(
        "edge",
        [
            VoiceInfo("ja-JP-NanamiNeural", "[Edge] ななみ", "ja-JP", "女性", "edge"),
            VoiceInfo("ja-JP-KeitaNeural", "[Edge] けいた", "ja-JP", "男性", "edge"),
        ],
    )
    voicevox_stub = _VoiceListEngine(
        "voicevox",
        [
            VoiceInfo("3", "[VOICEVOX] ずんだもん", "ja-JP", "女性", "voicevox"),
        ],
    )
    registry.register(edge_stub, default=True)
    registry.register(voicevox_stub)

    all_voices = await registry.list_all_voices()
    assert [v.name for v in all_voices] == [
        "[Edge] ななみ",
        "[Edge] けいた",
        "[VOICEVOX] ずんだもん",
    ]

    by_prefixed_name = await registry.find_voice("[VOICEVOX] ずんだもん")
    assert by_prefixed_name is not None
    assert by_prefixed_name[0] is voicevox_stub
    assert by_prefixed_name[1].voice_id == "3"

    by_bare_name = await registry.find_voice("けいた")
    assert by_bare_name is not None
    assert by_bare_name[0] is edge_stub
    assert by_bare_name[1].voice_id == "ja-JP-KeitaNeural"

    by_label = await registry.find_voice("[Edge] けいた（男性）")
    assert by_label is not None
    assert by_label[0] is edge_stub
    assert by_label[1].voice_id == "ja-JP-KeitaNeural"

    by_id = await registry.find_voice("ja-JP-NanamiNeural")
    assert by_id is not None
    assert by_id[0] is edge_stub
    assert by_id[1].name == "[Edge] ななみ"

    assert await registry.find_voice("存在しない") is None
    assert await registry.get_voice_display_name("voicevox", "3") == "[VOICEVOX] ずんだもん"
