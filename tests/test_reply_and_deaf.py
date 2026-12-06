"""Tests for reply prefix formatting and bot voice self-deaf privacy."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord

from discord_tts.audio.player import QueueItem
from discord_tts.cogs.tts_cog import TTSCog, _is_reply_message
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.registry import TTSRegistry


class _StubEngine(TTSEngine):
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
        return SynthesisResult(audio_bytes=b"data", audio_format="mp3")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return []


class _FakeSession:
    def __init__(self, text_channel_id: int) -> None:
        self.text_channel_id = text_channel_id
        self.voice_client = SimpleNamespace(channel=None)
        self.enqueued: list[QueueItem] = []

    def enqueue(self, item: QueueItem) -> bool:
        self.enqueued.append(item)
        return True


class _FakeVoiceManager:
    def __init__(self, session: _FakeSession | None = None) -> None:
        self._session = session

    def get_session(self, guild_id: int) -> _FakeSession | None:
        del guild_id
        return self._session

    async def cleanup_session(self, guild_id: int) -> None:
        del guild_id


class _FakeSummarizer:
    async def summarize_url(self, url: str) -> str:
        del url
        return "リンク、記事の要約"


def _make_cog(
    tmp_path: Path,
    *,
    session: _FakeSession,
    summarizer: Any = None,
) -> tuple[TTSCog, SQLiteStorage]:
    storage = SQLiteStorage(tmp_path / "reply_deaf.db")
    registry = TTSRegistry()
    registry.register(_StubEngine(), default=True)
    bot = SimpleNamespace(
        user=SimpleNamespace(id=999),
        storage=storage,
        tts_registry=registry,
        voice_manager=_FakeVoiceManager(session),
        config=SimpleNamespace(skip_prefix=";"),
        link_summarizer=summarizer,
        loading_emoji=None,
        fallback_loading_emoji=None,
    )
    return TTSCog(bot, auto_join_delay=0.0), storage  # type: ignore[arg-type]


def _make_message(
    *,
    content: str = "こんにちは",
    msg_type: discord.MessageType = discord.MessageType.default,
    reference: Any = None,
    attachments: list[Any] | None = None,
    stickers: list[Any] | None = None,
    display_name: str = "太郎",
    msg_id: int = 1,
) -> Any:
    return SimpleNamespace(
        id=msg_id,
        author=SimpleNamespace(id=10, bot=False, display_name=display_name),
        guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=200),
        clean_content=content,
        type=msg_type,
        reference=reference,
        attachments=attachments or [],
        stickers=stickers or [],
    )


def test_is_reply_message_distinguishes_reply_and_forward() -> None:
    normal = _make_message(msg_type=discord.MessageType.default, reference=None)
    assert _is_reply_message(normal) is False

    reply = _make_message(
        msg_type=discord.MessageType.reply,
        reference=SimpleNamespace(type=discord.MessageReferenceType.default),
    )
    assert _is_reply_message(reply) is True

    ref_default = _make_message(
        msg_type=discord.MessageType.default,
        reference=SimpleNamespace(type=discord.MessageReferenceType.default),
    )
    assert _is_reply_message(ref_default) is True

    forwarded = _make_message(
        msg_type=discord.MessageType.default,
        reference=SimpleNamespace(type=discord.MessageReferenceType.forward),
    )
    assert _is_reply_message(forwarded) is False

    pins_add = _make_message(
        msg_type=discord.MessageType.pins_add,
        reference=SimpleNamespace(type=discord.MessageReferenceType.default),
    )
    assert _is_reply_message(pins_add) is False


async def test_on_message_prepends_reply_prefix(tmp_path: Path) -> None:
    session = _FakeSession(text_channel_id=200)
    cog, storage = _make_cog(tmp_path, session=session, summarizer=_FakeSummarizer())
    try:
        storage.update_guild_settings(1, read_username=False, summarize_urls=True)

        await cog.on_message(_make_message(content="通常メッセージ", msg_id=1))
        await cog.on_message(
            _make_message(
                content="了解です",
                msg_type=discord.MessageType.reply,
                reference=SimpleNamespace(type=discord.MessageReferenceType.default),
                msg_id=2,
            )
        )
        await cog.on_message(
            _make_message(
                content="",
                msg_type=discord.MessageType.reply,
                reference=SimpleNamespace(type=discord.MessageReferenceType.default),
                attachments=[SimpleNamespace(id=55)],
                msg_id=3,
            )
        )
        await cog.on_message(
            _make_message(
                content="転送テスト",
                msg_type=discord.MessageType.default,
                reference=SimpleNamespace(type=discord.MessageReferenceType.forward),
                msg_id=4,
            )
        )

        assert [item.text for item in session.enqueued] == [
            "通常メッセージ",
            "リプライ、了解です",
            "リプライ、添付ファイル",
            "転送テスト",
        ]

        # With read_username=True, username comes before "リプライ、".
        storage.update_guild_settings(1, read_username=True)
        await cog.on_message(
            _make_message(
                content="https://example.com/news",
                msg_type=discord.MessageType.reply,
                reference=SimpleNamespace(type=discord.MessageReferenceType.default),
                display_name="太郎",
                msg_id=5,
            )
        )
        url_item = session.enqueued[-1]
        assert url_item.text == "太郎、リプライ、URL省略"
        assert url_item.text_resolver is not None
        assert await url_item.text_resolver() == "太郎、リプライ、リンク、記事の要約"
    finally:
        storage.close()


async def test_on_voice_state_update_enforces_bot_self_deaf(tmp_path: Path) -> None:
    session = _FakeSession(text_channel_id=200)
    cog, storage = _make_cog(tmp_path, session=session)
    try:
        calls: list[dict[str, Any]] = []

        class _FakeGuild:
            id = 1

            async def change_voice_state(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        guild = _FakeGuild()
        bot_member = SimpleNamespace(id=999, bot=True, guild=guild)
        channel = SimpleNamespace(id=50)

        await cog.on_voice_state_update(
            bot_member,  # type: ignore[arg-type]
            SimpleNamespace(channel=channel, self_deaf=True),  # type: ignore[arg-type]
            SimpleNamespace(channel=channel, self_deaf=True),  # type: ignore[arg-type]
        )
        assert calls == []

        await cog.on_voice_state_update(
            bot_member,  # type: ignore[arg-type]
            SimpleNamespace(channel=channel, self_deaf=True),  # type: ignore[arg-type]
            SimpleNamespace(channel=channel, self_deaf=False),  # type: ignore[arg-type]
        )
        assert calls == [{"channel": channel, "self_deaf": True}]
    finally:
        storage.close()
