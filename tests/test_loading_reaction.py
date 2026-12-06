"""Tests for loading message reactions, emoji resolution, and queue cleanup."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest

from discord_tts.audio.player import GuildAudioSession, QueueItem
from discord_tts.audio.reaction import (
    FALLBACK_LOADING_EMOJI,
    ReactionHandle,
    emojis_match,
    resolve_loading_emoji,
)
from discord_tts.cogs.tts_cog import TTSCog
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)
from discord_tts.tts.registry import TTSRegistry


class _FakeEngine(TTSEngine):
    def __init__(self, fail_texts: set[str] | None = None) -> None:
        self.fail_texts = fail_texts or set()
        self.synthesized_texts: list[str] = []

    @property
    def engine_id(self) -> str:
        return "edge"

    @property
    def display_name(self) -> str:
        return "Edge"

    @property
    def default_voice_id(self) -> str:
        return "ja-JP-NanamiNeural"

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if request.text in self.fail_texts:
            raise TTSError(f"boom on {request.text}")
        self.synthesized_texts.append(request.text)
        return SynthesisResult(audio_bytes=b"audio", audio_format="mp3")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return [
            VoiceInfo(
                voice_id="ja-JP-NanamiNeural",
                name="[Edge] ななみ",
                language="ja-JP",
                engine_id="edge",
            )
        ]


class _FakeVoiceClient:
    def __init__(self, *, hold_playback: bool = False) -> None:
        self.connected = True
        self.playing = False
        self.hold_playback = hold_playback
        self._after_cb: Callable[[Exception | None], None] | None = None
        self.started_event = asyncio.Event()
        self.channel = SimpleNamespace(id=999, name="Voice")

    def is_connected(self) -> bool:
        return self.connected

    def is_playing(self) -> bool:
        return self.playing

    def is_paused(self) -> bool:
        return False

    def play(self, source: Any, *, after: Callable[[Exception | None], None]) -> None:
        del source
        self.playing = True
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

    def finish_current_playback(self) -> None:
        self.stop()


def _patch_discord_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeFFmpegPCMAudio:
        def __init__(self, source: str, **kwargs: Any) -> None:
            del kwargs
            self.path = source

    class _FakeVolumeTransformer:
        def __init__(self, original: Any, *, volume: float) -> None:
            self.original = original
            self.volume = volume

    monkeypatch.setattr("discord_tts.audio.player.discord.FFmpegPCMAudio", _FakeFFmpegPCMAudio)
    monkeypatch.setattr(
        "discord_tts.audio.player.discord.PCMVolumeTransformer",
        _FakeVolumeTransformer,
    )


class _FakeMessage:
    def __init__(
        self,
        message_id: int = 100,
        *,
        add_delay: float = 0.0,
        add_errors: dict[Any, discord.HTTPException] | None = None,
    ) -> None:
        self.id = message_id
        self.add_delay = add_delay
        self.add_errors = add_errors or {}
        self.added_emojis: list[Any] = []
        self.removed_emojis: list[tuple[Any, Any]] = []
        self.active_emojis: list[Any] = []

    async def add_reaction(self, emoji: Any) -> None:
        if self.add_delay > 0:
            await asyncio.sleep(self.add_delay)
        if emoji in self.add_errors:
            raise self.add_errors[emoji]
        self.added_emojis.append(emoji)
        self.active_emojis.append(emoji)

    async def remove_reaction(self, emoji: Any, member: Any) -> None:
        self.removed_emojis.append((emoji, member))
        if emoji in self.active_emojis:
            self.active_emojis.remove(emoji)


def _make_http_exception(code: int, message: str) -> discord.HTTPException:
    resp = SimpleNamespace(status=400, reason="Bad Request")
    return discord.HTTPException(resp, {"code": code, "message": message})  # type: ignore[arg-type]


async def _yield_tasks(steps: int = 5) -> None:
    for _ in range(steps):
        await asyncio.sleep(0)


async def test_reaction_added_immediately_and_removed_after_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    msg = _FakeMessage()
    bot_user = discord.Object(id=42)
    handle = ReactionHandle(msg, "tts_loading", bot_user)  # type: ignore[arg-type]

    assert session.enqueue(
        QueueItem(
            text="こんにちは",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            on_finish=handle.finish,
        )
    )
    handle.start()

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    await _yield_tasks()
    assert msg.added_emojis == ["tts_loading"]
    assert msg.active_emojis == ["tts_loading"]
    assert msg.removed_emojis == []

    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await _yield_tasks()

    assert msg.removed_emojis == [("tts_loading", bot_user)]
    assert msg.active_emojis == []
    await session.stop()


async def test_reaction_removal_waits_for_slow_add_reaction() -> None:
    msg = _FakeMessage(add_delay=0.03)
    bot_user = discord.Object(id=42)
    handle = ReactionHandle(msg, "⏳", bot_user)  # type: ignore[arg-type]

    handle.start()
    await asyncio.sleep(0.005)
    handle.finish()

    await asyncio.sleep(0.06)
    assert msg.added_emojis == ["⏳"]
    assert msg.removed_emojis == [("⏳", bot_user)]
    assert msg.active_emojis == []


async def test_reaction_removed_on_synthesis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeEngine(fail_texts={"fail"})
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient()
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    msg = _FakeMessage()
    bot_user = discord.Object(id=42)
    handle = ReactionHandle(msg, "⏳", bot_user)  # type: ignore[arg-type]
    session.enqueue(
        QueueItem(
            text="fail",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            on_finish=handle.finish,
        )
    )
    handle.start()

    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await _yield_tasks()
    assert msg.active_emojis == []
    assert msg.removed_emojis == [("⏳", bot_user)]
    await session.stop()


async def test_clear_queue_and_stop_remove_all_pending_reactions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    bot_user = discord.Object(id=42)
    msgs = [_FakeMessage(1), _FakeMessage(2), _FakeMessage(3)]
    handles = [
        ReactionHandle(msg, "⏳", bot_user)  # type: ignore[arg-type]
        for msg in msgs
    ]
    for idx, handle in enumerate(handles, start=1):
        session.enqueue(
            QueueItem(
                text=f"msg-{idx}",
                engine_id="edge",
                voice_id="ja-JP-NanamiNeural",
                on_finish=handle.finish,
            )
        )
        handle.start()

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    await _yield_tasks()

    cleared = session.clear_queue(stop_current=False)
    await _yield_tasks()
    assert cleared >= 1
    assert msgs[1].active_emojis == []
    assert msgs[2].active_emojis == []

    await session.stop()
    await _yield_tasks()
    assert msgs[0].active_emojis == []


async def test_reaction_falls_back_to_hourglass_on_unknown_emoji() -> None:
    bad_emoji = discord.PartialEmoji(name="bad", id=12345)
    msg = _FakeMessage(add_errors={bad_emoji: _make_http_exception(10014, "Unknown Emoji")})
    bot_user = discord.Object(id=42)
    invalid_calls: list[bool] = []

    handle = ReactionHandle(
        msg,  # type: ignore[arg-type]
        bad_emoji,
        bot_user,
        on_emoji_invalid=lambda: invalid_calls.append(True),
    )
    handle.start()
    await _yield_tasks()
    assert invalid_calls == [True]
    assert msg.added_emojis == [FALLBACK_LOADING_EMOJI]
    assert msg.active_emojis == [FALLBACK_LOADING_EMOJI]

    handle.finish()
    await _yield_tasks()
    assert msg.removed_emojis == [(FALLBACK_LOADING_EMOJI, bot_user)]
    assert msg.active_emojis == []


async def test_reaction_permission_error_fails_silently() -> None:
    msg = _FakeMessage(add_errors={"⏳": _make_http_exception(50013, "Missing Permissions")})
    bot_user = discord.Object(id=42)
    handle = ReactionHandle(msg, "⏳", bot_user)  # type: ignore[arg-type]

    handle.start()
    await _yield_tasks()
    handle.finish()
    await _yield_tasks()

    assert msg.added_emojis == []
    assert msg.removed_emojis == []


class _FakeEmojiBot:
    def __init__(
        self,
        *,
        app_emojis: list[Any] | None = None,
        guild_emojis: dict[int, Any] | None = None,
    ) -> None:
        self.app_emojis = app_emojis or []
        self.guild_emojis = guild_emojis or {}
        self.created: list[tuple[str, bytes]] = []

    async def fetch_application_emojis(self) -> list[Any]:
        return list(self.app_emojis)

    async def create_application_emoji(self, *, name: str, image: bytes) -> Any:
        self.created.append((name, image))
        emoji = SimpleNamespace(name=name, id=987654321)
        self.app_emojis.append(emoji)
        return emoji

    def get_emoji(self, emoji_id: int) -> Any:
        return self.guild_emojis.get(emoji_id)


async def test_resolve_loading_emoji_variants(tmp_path: Path) -> None:
    portal_emoji = SimpleNamespace(name="tts_loading", id=111222333)
    bot_with_portal = _FakeEmojiBot(app_emojis=[portal_emoji])
    assert await resolve_loading_emoji(bot_with_portal, "tts_loading") is portal_emoji

    gif_path = tmp_path / "spinner.gif"
    gif_path.write_bytes(b"GIF89a-dummy")
    bot_empty = _FakeEmojiBot()
    uploaded = await resolve_loading_emoji(
        bot_empty,
        "tts_loading",
        emoji_file=str(gif_path),
    )
    assert uploaded.name == "tts_loading"  # type: ignore[union-attr]
    assert bot_empty.created == [("tts_loading", b"GIF89a-dummy")]

    bot_no_file = _FakeEmojiBot()
    assert (
        await resolve_loading_emoji(
            bot_no_file,
            "tts_loading",
            emoji_file=str(tmp_path / "missing.gif"),
        )
        == FALLBACK_LOADING_EMOJI
    )

    markup = await resolve_loading_emoji(bot_no_file, "<a:tts_loading:123456789012345678>")
    assert isinstance(markup, discord.PartialEmoji)
    assert markup.name == "tts_loading"
    assert markup.id == 123456789012345678
    assert markup.animated is True

    pair = await resolve_loading_emoji(bot_no_file, "tts_loading:123456789012345678")
    assert isinstance(pair, discord.PartialEmoji)
    assert pair.name == "tts_loading"
    assert pair.id == 123456789012345678

    assert await resolve_loading_emoji(bot_no_file, "🔊") == "🔊"
    assert await resolve_loading_emoji(bot_no_file, "off") is None
    assert await resolve_loading_emoji(bot_no_file, "none") is None


async def test_tts_cog_on_message_attaches_and_cleans_up_reaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    storage = SQLiteStorage(tmp_path / "bot.db")
    registry = TTSRegistry()
    registry.register(_FakeEngine(), default=True)

    vc = _FakeVoiceClient(hold_playback=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=10,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )
    voice_manager = SimpleNamespace(get_session=lambda guild_id: session if guild_id == 1 else None)
    bot_user = discord.Object(id=99)

    bot = SimpleNamespace(
        user=bot_user,
        storage=storage,
        tts_registry=registry,
        voice_manager=voice_manager,
        config=SimpleNamespace(skip_prefix=";"),
        loading_emoji="⏳",
        fallback_loading_emoji=lambda: None,
    )
    cog = TTSCog(bot, auto_join_delay=0.0)  # type: ignore[arg-type]

    reaction_log: list[tuple[str, Any]] = []

    class _CogMessage:
        def __init__(self) -> None:
            self.id = 555
            self.guild = SimpleNamespace(id=1)
            self.channel = SimpleNamespace(id=10)
            self.author = SimpleNamespace(id=200, bot=False, display_name="ユーザー")
            self.clean_content = "テストメッセージ"
            self.attachments: list[Any] = []
            self.stickers: list[Any] = []

        async def add_reaction(self, emoji: Any) -> None:
            reaction_log.append(("add", emoji))

        async def remove_reaction(self, emoji: Any, member: Any) -> None:
            reaction_log.append(("remove", (emoji, member)))

    await cog.on_message(_CogMessage())  # type: ignore[arg-type]
    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    await _yield_tasks()

    assert reaction_log == [("add", "⏳")]

    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await _yield_tasks()

    assert reaction_log == [("add", "⏳"), ("remove", ("⏳", bot_user))]
    await session.stop()
    storage.close()


def test_emojis_match() -> None:
    custom_portal = discord.PartialEmoji(name="tts_loading", id=123456)
    custom_same_id = discord.PartialEmoji(name="other_name", id=123456)
    custom_diff_id = discord.PartialEmoji(name="tts_loading", id=999999)
    unicode_plain = "⏳"
    unicode_partial = discord.PartialEmoji(name="⏳")
    unicode_variation = discord.PartialEmoji(name="⏱\ufe0f")

    assert emojis_match(custom_portal, custom_same_id) is True
    assert emojis_match(custom_portal, custom_diff_id) is False
    assert emojis_match(custom_portal, unicode_partial) is False
    assert emojis_match(unicode_plain, unicode_partial) is True
    assert emojis_match("⏱", unicode_variation) is True
    assert emojis_match("⏳", "👍") is False


async def test_session_cancel_message_during_playback_and_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    finished: list[int] = []
    session.enqueue(
        QueueItem(
            text="first",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            message_id=101,
            on_finish=lambda: finished.append(101),
        )
    )
    session.enqueue(
        QueueItem(
            text="second-skip",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            message_id=102,
            on_finish=lambda: finished.append(102),
        )
    )
    session.enqueue(
        QueueItem(
            text="third",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            message_id=103,
            on_finish=lambda: finished.append(103),
        )
    )

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    assert engine.synthesized_texts == ["first"]

    # Cancel queued item (102) and currently playing item (101)
    assert session.cancel_message(102) is True
    assert session.cancel_message(101) is True

    vc.started_event.clear()
    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    assert engine.synthesized_texts == ["first", "third"]

    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    assert set(finished) == {101, 102, 103}
    await session.stop()


async def test_session_cancel_message_during_synthesis_aborts_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)

    class _SlowEngine(_FakeEngine):
        def __init__(self) -> None:
            super().__init__()
            self.synth_started = asyncio.Event()
            self.release_synth = asyncio.Event()
            self.played_texts: list[str] = []

        async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
            self.synthesized_texts.append(request.text)
            if request.text == "slow-first":
                self.synth_started.set()
                await self.release_synth.wait()
            self.played_texts.append(request.text)
            return SynthesisResult(audio_bytes=b"audio", audio_format="mp3")

    engine = _SlowEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=False)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    finished: list[int] = []
    session.enqueue(
        QueueItem(
            text="slow-first",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            message_id=201,
            on_finish=lambda: finished.append(201),
        )
    )
    session.enqueue(
        QueueItem(
            text="fast-second",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            message_id=202,
            on_finish=lambda: finished.append(202),
        )
    )

    await asyncio.wait_for(engine.synth_started.wait(), timeout=2.0)
    assert session.cancel_message(201) is True

    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    assert engine.played_texts == ["fast-second"]
    assert finished == [201, 202]
    await session.stop()


async def test_session_cancel_queued_message_leaves_active_playing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_discord_audio(monkeypatch)
    engine = _FakeEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    vc = _FakeVoiceClient(hold_playback=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )

    session.enqueue(
        QueueItem(text="one", engine_id="edge", voice_id="ja-JP-NanamiNeural", message_id=301)
    )
    session.enqueue(
        QueueItem(text="two", engine_id="edge", voice_id="ja-JP-NanamiNeural", message_id=302)
    )
    session.enqueue(
        QueueItem(text="three", engine_id="edge", voice_id="ja-JP-NanamiNeural", message_id=303)
    )

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    assert session.cancel_message(302) is True
    assert vc.is_playing() is True

    vc.started_event.clear()
    vc.finish_current_playback()
    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)

    assert engine.synthesized_texts == ["one", "three"]
    await session.stop()


def _make_cog_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    loading_emoji: Any = "⏳",
    hold_playback: bool = True,
) -> tuple[TTSCog, GuildAudioSession, _FakeVoiceClient, _FakeEngine, SQLiteStorage, Any]:
    _patch_discord_audio(monkeypatch)
    storage = SQLiteStorage(tmp_path / "bot.db")
    engine = _FakeEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)

    vc = _FakeVoiceClient(hold_playback=hold_playback)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=10,
        voice_client=vc,  # type: ignore[arg-type]
        registry=registry,
    )
    voice_manager = SimpleNamespace(get_session=lambda guild_id: session if guild_id == 1 else None)
    bot_user = discord.Object(id=99)
    bot = SimpleNamespace(
        user=bot_user,
        storage=storage,
        tts_registry=registry,
        voice_manager=voice_manager,
        config=SimpleNamespace(skip_prefix=";"),
        loading_emoji=loading_emoji,
        fallback_loading_emoji=lambda: None,
    )
    cog = TTSCog(bot, auto_join_delay=0.0)  # type: ignore[arg-type]
    return cog, session, vc, engine, storage, bot_user


class _FakeCogMessage:
    def __init__(
        self,
        message_id: int,
        author_id: int,
        content: str,
        reaction_log: list[tuple[str, int, Any]],
    ) -> None:
        self.id = message_id
        self.guild = SimpleNamespace(id=1)
        self.channel = SimpleNamespace(id=10)
        self.author = SimpleNamespace(id=author_id, bot=False, display_name="ユーザー")
        self.clean_content = content
        self.attachments: list[Any] = []
        self.stickers: list[Any] = []
        self._reaction_log = reaction_log

    async def add_reaction(self, emoji: Any) -> None:
        self._reaction_log.append(("add", self.id, emoji))

    async def remove_reaction(self, emoji: Any, member: Any) -> None:
        member_id = getattr(member, "id", member)
        self._reaction_log.append(("remove", self.id, (emoji, member_id)))


async def test_author_reaction_cancels_playback_and_ignores_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_emoji = discord.PartialEmoji(name="tts_loading", id=777888)
    cog, session, vc, engine, storage, bot_user = _make_cog_env(
        tmp_path,
        monkeypatch,
        loading_emoji=custom_emoji,
    )
    reaction_log: list[tuple[str, int, Any]] = []

    await cog.on_message(_FakeCogMessage(1001, 200, "最初の読み上げ", reaction_log))  # type: ignore[arg-type]
    await cog.on_message(_FakeCogMessage(1002, 200, "次の読み上げ", reaction_log))  # type: ignore[arg-type]

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    await _yield_tasks()

    # Bot's own reaction -> ignored
    await cog.on_raw_reaction_add(
        SimpleNamespace(
            message_id=1001,
            user_id=bot_user.id,
            emoji=custom_emoji,
        )  # type: ignore[arg-type]
    )
    # Non-author reaction -> ignored
    await cog.on_raw_reaction_add(
        SimpleNamespace(
            message_id=1001,
            user_id=300,
            emoji=custom_emoji,
        )  # type: ignore[arg-type]
    )
    # Author clicking a different emoji -> ignored
    await cog.on_raw_reaction_add(
        SimpleNamespace(
            message_id=1001,
            user_id=200,
            emoji=discord.PartialEmoji(name="👍"),
        )  # type: ignore[arg-type]
    )
    assert vc.is_playing() is True

    # Author clicking the loading emoji -> cancels 1001, advances to 1002
    vc.started_event.clear()
    await cog.on_raw_reaction_add(
        SimpleNamespace(
            message_id=1001,
            user_id=200,
            emoji=custom_emoji,
        )  # type: ignore[arg-type]
    )
    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    await _yield_tasks()

    assert engine.synthesized_texts == ["最初の読み上げ", "次の読み上げ"]
    assert ("remove", 1001, (custom_emoji, bot_user.id)) in reaction_log
    assert ("remove", 1001, (custom_emoji, 200)) in reaction_log

    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await session.stop()
    storage.close()


async def test_message_delete_and_bulk_delete_cancel_without_remove_reaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cog, session, vc, engine, storage, _ = _make_cog_env(
        tmp_path,
        monkeypatch,
        loading_emoji=None,
    )
    reaction_log: list[tuple[str, int, Any]] = []

    await cog.on_message(_FakeCogMessage(2001, 200, "削除される1", reaction_log))  # type: ignore[arg-type]
    await cog.on_message(_FakeCogMessage(2002, 200, "削除される2", reaction_log))  # type: ignore[arg-type]
    await cog.on_message(_FakeCogMessage(2003, 200, "削除される3", reaction_log))  # type: ignore[arg-type]
    await cog.on_message(_FakeCogMessage(2004, 200, "残るメッセージ", reaction_log))  # type: ignore[arg-type]

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)

    # Bulk delete queued 2002 & 2003, then single delete active 2001
    await cog.on_raw_bulk_message_delete(
        SimpleNamespace(message_ids={2002, 2003})  # type: ignore[arg-type]
    )
    vc.started_event.clear()
    await cog.on_raw_message_delete(
        SimpleNamespace(message_id=2001)  # type: ignore[arg-type]
    )

    await asyncio.wait_for(vc.started_event.wait(), timeout=2.0)
    vc.finish_current_playback()
    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    await _yield_tasks()

    assert engine.synthesized_texts == ["削除される1", "残るメッセージ"]
    assert reaction_log == []

    # Verify with loading_emoji enabled that deleting active message never calls remove_reaction
    cog2, session2, vc2, _, storage2, _ = _make_cog_env(
        tmp_path / "with_emoji",
        monkeypatch,
        loading_emoji="⏳",
    )
    (tmp_path / "with_emoji").mkdir(parents=True, exist_ok=True)
    reaction_log2: list[tuple[str, int, Any]] = []
    await cog2.on_message(_FakeCogMessage(3001, 200, "すぐ削除", reaction_log2))  # type: ignore[arg-type]
    await asyncio.wait_for(vc2.started_event.wait(), timeout=2.0)
    await _yield_tasks()

    await cog2.on_raw_message_delete(SimpleNamespace(message_id=3001))  # type: ignore[arg-type]
    await asyncio.wait_for(session2._queue.join(), timeout=2.0)
    await _yield_tasks()

    assert reaction_log2 == [("add", 3001, "⏳")]

    await session.stop()
    await session2.stop()
    storage.close()
    storage2.close()

