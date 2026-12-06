"""Tests for GuildAudioSession sequential playback, error resilience, and queue control."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from typing import Any

import pytest

from discord_tts.audio.player import GuildAudioSession, QueueItem, VoiceManager
from discord_tts.tts.base import (
    QuotaExceededError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)
from discord_tts.tts.registry import TTSRegistry


class _FakeTTSEngine(TTSEngine):
    def __init__(self, fail_texts: set[str] | None = None) -> None:
        self.fail_texts = fail_texts or set()
        self.synthesized_texts: list[str] = []

    @property
    def engine_id(self) -> str:
        return "fake"

    @property
    def display_name(self) -> str:
        return "Fake Engine"

    @property
    def default_voice_id(self) -> str:
        return "fake-voice"

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if request.text in self.fail_texts:
            raise TTSError(f"boom on {request.text}")
        self.synthesized_texts.append(request.text)
        return SynthesisResult(audio_bytes=request.text.encode("utf-8"), audio_format="mp3")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return []


class _FakeVoiceClient:
    def __init__(self, *, hold_playback: bool = False) -> None:
        self.connected = True
        self.playing = False
        self.played_paths: list[str] = []
        self.observed_volumes: list[float] = []
        self.hold_playback = hold_playback
        self._after_cb: Callable[[Exception | None], None] | None = None
        self.started_event = asyncio.Event()

    def is_connected(self) -> bool:
        return self.connected

    def is_playing(self) -> bool:
        return self.playing

    def is_paused(self) -> bool:
        return False

    def play(self, source: Any, *, after: Callable[[Exception | None], None]) -> None:
        self.playing = True
        self.observed_volumes.append(source.volume)
        self.played_paths.append(source.original.path)
        self._after_cb = after
        self.started_event.set()
        if not self.hold_playback:
            self.playing = False
            after(None)

    def stop(self) -> None:
        if self.playing and self._after_cb is not None:
            cb = self._after_cb
            self._after_cb = None
            self.playing = False
            cb(None)


def _patch_discord_audio(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    created_paths: list[str] = []

    class _FakeFFmpegPCMAudio:
        def __init__(self, source: str, **kwargs: Any) -> None:
            del kwargs
            self.path = source
            created_paths.append(source)

    class _FakeVolumeTransformer:
        def __init__(self, original: Any, *, volume: float) -> None:
            self.original = original
            self.volume = volume

    monkeypatch.setattr("discord_tts.audio.player.discord.FFmpegPCMAudio", _FakeFFmpegPCMAudio)
    monkeypatch.setattr(
        "discord_tts.audio.player.discord.PCMVolumeTransformer",
        _FakeVolumeTransformer,
    )
    return created_paths


async def test_session_plays_in_order_cleans_temp_files_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_paths = _patch_discord_audio(monkeypatch)
    engine = _FakeTTSEngine(fail_texts={"fail-me"})
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient()

    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    assert session.enqueue(QueueItem(text="first", engine_id="fake", voice_id="v", volume=0.75))
    assert session.enqueue(QueueItem(text="fail-me", engine_id="fake", voice_id="v"))
    assert session.enqueue(QueueItem(text="second", engine_id="fake", voice_id="v", volume=1.25))

    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await session.stop()

    assert engine.synthesized_texts == ["first", "second"]
    assert len(created_paths) == 2
    assert vc.observed_volumes == [0.75, 1.25]
    for path in created_paths:
        assert not os.path.exists(path)


async def test_session_skip_and_clear_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeTTSEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=True)

    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    session.enqueue(QueueItem(text="one", engine_id="fake", voice_id="v"))
    session.enqueue(QueueItem(text="two", engine_id="fake", voice_id="v"))
    session.enqueue(QueueItem(text="three", engine_id="fake", voice_id="v"))

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    assert session.skip() is True
    cleared = session.clear_queue(stop_current=True)
    await session.stop()

    assert cleared >= 1
    assert "three" not in engine.synthesized_texts


async def test_session_play_now_and_wait_clears_queue_and_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeTTSEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient()

    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    session.enqueue(QueueItem(text="queued-1", engine_id="fake", voice_id="v"))
    session.enqueue(QueueItem(text="queued-2", engine_id="fake", voice_id="v"))

    await session.play_now_and_wait(
        QueueItem(text="読み上げを終了します", engine_id="fake", voice_id="v"),
        timeout=2.0,
    )
    await session.stop()

    assert "読み上げを終了します" in engine.synthesized_texts
    assert engine.synthesized_texts[-1] == "読み上げを終了します"


class _QuotaEngine(TTSEngine):
    @property
    def engine_id(self) -> str:
        return "quota_limited"

    @property
    def display_name(self) -> str:
        return "Quota Limited"

    @property
    def default_voice_id(self) -> str:
        return "limited-voice"

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        raise QuotaExceededError("monthly guard reached")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return []


async def test_session_falls_back_to_default_engine_on_quota_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    fallback_engine = _FakeTTSEngine()
    registry = TTSRegistry()
    registry.register(fallback_engine, default=True)
    registry.register(_QuotaEngine())
    vc = _FakeVoiceClient()

    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    session.enqueue(
        QueueItem(
            text="フォールバックテスト",
            engine_id="quota_limited",
            voice_id="limited-voice",
        )
    )
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await session.stop()

    assert fallback_engine.synthesized_texts == ["フォールバックテスト"]
    assert len(vc.played_paths) == 1


async def test_voice_manager_connect_uses_self_deaf() -> None:
    registry = TTSRegistry()
    registry.register(_FakeTTSEngine(), default=True)
    manager = VoiceManager(registry)

    connect_calls: list[dict[str, Any]] = []
    fake_vc = _FakeVoiceClient()

    class _FakeGuild:
        id = 42
        voice_client = None

        async def change_voice_state(self, **kwargs: Any) -> None:
            del kwargs

    class _FakeChannel:
        id = 100
        guild = _FakeGuild()

        async def connect(self, **kwargs: Any) -> _FakeVoiceClient:
            connect_calls.append(kwargs)
            return fake_vc

    session = await manager.connect(_FakeChannel(), text_channel_id=200)  # type: ignore[arg-type]
    assert connect_calls == [{"self_deaf": True}]
    assert session.voice_client is fake_vc
    await session.stop()


async def test_voice_manager_move_enforces_self_deaf() -> None:
    registry = TTSRegistry()
    registry.register(_FakeTTSEngine(), default=True)
    manager = VoiceManager(registry)

    move_calls: list[Any] = []
    voice_state_calls: list[dict[str, Any]] = []

    class _MovableVC(_FakeVoiceClient):
        def __init__(self, initial_channel: Any) -> None:
            super().__init__()
            self.channel = initial_channel

        async def move_to(self, channel: Any) -> None:
            move_calls.append(channel)
            self.channel = channel

    class _FakeGuild:
        id = 42
        voice_client: Any = None

        async def change_voice_state(self, **kwargs: Any) -> None:
            voice_state_calls.append(kwargs)

    class _FakeChannel:
        def __init__(self, channel_id: int, guild: Any) -> None:
            self.id = channel_id
            self.guild = guild

        async def connect(self, **kwargs: Any) -> Any:
            raise AssertionError("Should reuse existing connected voice client")

    guild = _FakeGuild()
    old_channel = _FakeChannel(100, guild)
    new_channel = _FakeChannel(101, guild)
    existing_vc = _MovableVC(old_channel)
    guild.voice_client = existing_vc

    session = await manager.connect(new_channel, text_channel_id=200)  # type: ignore[arg-type]
    assert move_calls == [new_channel]
    assert voice_state_calls == [{"channel": new_channel, "self_deaf": True}]
    await session.stop()


async def test_session_falls_back_to_edge_even_when_quota_engine_is_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)

    class _EdgeFallbackEngine(_FakeTTSEngine):
        @property
        def engine_id(self) -> str:
            return "edge"

        @property
        def default_voice_id(self) -> str:
            return "ja-JP-NanamiNeural"

    edge_engine = _EdgeFallbackEngine()
    quota_engine = _QuotaEngine()
    registry = TTSRegistry()
    registry.register(edge_engine)
    registry.register(quota_engine, default=True)
    vc = _FakeVoiceClient()

    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    session.enqueue(
        QueueItem(
            text="デフォルトエンジン429テスト",
            engine_id="quota_limited",
            voice_id="limited-voice",
        )
    )
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await session.stop()

    assert edge_engine.synthesized_texts == ["デフォルトエンジン429テスト"]
    assert len(vc.played_paths) == 1
