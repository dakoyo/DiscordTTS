"""Tests for automatic VC join and leave handling in TTSCog."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import discord

from discord_tts.audio.player import QueueItem
from discord_tts.cogs.tts_cog import END_ANNOUNCEMENT, START_ANNOUNCEMENT, TTSCog
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.registry import TTSRegistry
from discord_tts.ui import COLOR_NEUTRAL, COLOR_PRIMARY, VoiceSessionControlView


def _embed_to_text(embed: discord.Embed) -> str:
    parts = [embed.title or "", embed.description or ""]
    for field in embed.fields:
        parts.append(f"{field.name}: {field.value}")
    if embed.footer and embed.footer.text:
        parts.append(embed.footer.text)
    return "\n".join(p for p in parts if p)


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


class _FakeTextChannel(discord.abc.Messageable):
    def __init__(self, channel_id: int, name: str = "tts-chat") -> None:
        self.id = channel_id
        self.name = name
        self.mention = f"<#{channel_id}>"
        self.sent_messages: list[str] = []
        self.sent_embeds: list[discord.Embed] = []
        self.sent_views: list[Any] = []

    async def _get_channel(self) -> Any:
        return self

    async def send(
        self,
        content: str | None = None,
        *,
        embed: discord.Embed | None = None,
        view: Any = None,
        **kwargs: Any,
    ) -> Any:
        del kwargs
        if embed is not None:
            self.sent_embeds.append(embed)
            self.sent_messages.append(_embed_to_text(embed))
        elif content is not None:
            self.sent_messages.append(content)
        self.sent_views.append(view)
        return None


@dataclass
class _FakeVoiceChannel:
    id: int
    name: str
    members: list[Any]


class _FakeSession:
    def __init__(self, voice_channel: _FakeVoiceChannel, text_channel_id: int) -> None:
        self.text_channel_id = text_channel_id
        self.voice_client = SimpleNamespace(channel=voice_channel)
        self.enqueued: list[QueueItem] = []
        self.played_and_waited: list[QueueItem] = []

    def enqueue(self, item: QueueItem) -> bool:
        self.enqueued.append(item)
        return True

    async def play_now_and_wait(self, item: QueueItem, *, timeout: float = 8.0) -> None:
        del timeout
        self.played_and_waited.append(item)


class _FakeVoiceManager:
    def __init__(self) -> None:
        self.sessions: dict[int, _FakeSession] = {}
        self.connect_calls: list[tuple[int, int]] = []
        self.disconnect_calls: list[int] = []

    def get_session(self, guild_id: int) -> _FakeSession | None:
        return self.sessions.get(guild_id)

    async def connect(
        self,
        voice_channel: _FakeVoiceChannel,
        text_channel_id: int,
    ) -> _FakeSession:
        self.connect_calls.append((voice_channel.id, text_channel_id))
        session = _FakeSession(voice_channel, text_channel_id)
        self.sessions[1] = session
        return session

    async def disconnect(self, guild_id: int) -> bool:
        self.disconnect_calls.append(guild_id)
        return self.sessions.pop(guild_id, None) is not None

    async def cleanup_session(self, guild_id: int) -> None:
        self.sessions.pop(guild_id, None)


class _FakeGuild:
    def __init__(
        self,
        guild_id: int,
        channels: dict[int, Any],
        members: dict[int, Any] | None = None,
    ) -> None:
        self.id = guild_id
        self._channels = channels
        self._members = members or {}

    def get_channel(self, channel_id: int) -> Any:
        return self._channels.get(channel_id)

    def get_member(self, user_id: int) -> Any:
        return self._members.get(user_id)


def _make_cog(
    storage: SQLiteStorage,
    voice_manager: _FakeVoiceManager,
    *,
    auto_join_delay: float = 0.0,
) -> TTSCog:
    registry = TTSRegistry()
    registry.register(_StubEngine(), default=True)
    bot = SimpleNamespace(
        user=SimpleNamespace(id=999),
        storage=storage,
        voice_manager=voice_manager,
        tts_registry=registry,
    )
    return TTSCog(bot, auto_join_delay=auto_join_delay)  # type: ignore[arg-type]


async def test_auto_join_connects_notifies_and_announces() -> None:
    storage = SQLiteStorage(":memory:")
    storage.set_auto_join_rule(1, 100, 200)
    text_ch = _FakeTextChannel(200)
    vc = _FakeVoiceChannel(id=100, name="General", members=[])
    guild = _FakeGuild(1, {100: vc, 200: text_ch})
    member = SimpleNamespace(id=10, display_name="Alice", bot=False, guild=guild)
    vc.members.append(member)

    vm = _FakeVoiceManager()
    cog = _make_cog(storage, vm)

    await cog.on_voice_state_update(
        member,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=vc),  # type: ignore[arg-type]
    )

    assert vm.connect_calls == [(100, 200)]
    assert len(text_ch.sent_messages) == 1
    assert "General" in text_ch.sent_messages[0]
    assert text_ch.sent_embeds[0].color == COLOR_PRIMARY
    assert isinstance(text_ch.sent_views[0], VoiceSessionControlView)
    session = vm.get_session(1)
    assert session is not None
    assert [item.text for item in session.enqueued] == [START_ANNOUNCEMENT]
    storage.close()


async def test_auto_join_skips_when_user_leaves_during_settle_delay() -> None:
    storage = SQLiteStorage(":memory:")
    storage.set_auto_join_rule(1, 100, 200)
    text_ch = _FakeTextChannel(200)
    vc = _FakeVoiceChannel(id=100, name="General", members=[])
    guild = _FakeGuild(1, {100: vc, 200: text_ch})
    member = SimpleNamespace(id=10, display_name="Alice", bot=False, guild=guild)
    vc.members.append(member)

    vm = _FakeVoiceManager()
    cog = _make_cog(storage, vm, auto_join_delay=0.05)

    task = asyncio.create_task(
        cog.on_voice_state_update(
            member,  # type: ignore[arg-type]
            SimpleNamespace(channel=None),  # type: ignore[arg-type]
            SimpleNamespace(channel=vc),  # type: ignore[arg-type]
        )
    )
    await asyncio.sleep(0.01)
    vc.members.clear()
    await task

    assert vm.connect_calls == []
    assert text_ch.sent_messages == []
    storage.close()


async def test_join_and_leave_commands_play_start_and_end_announcements() -> None:
    class _CmdResponse:
        def __init__(self) -> None:
            self.messages: list[str] = []
            self.embeds: list[discord.Embed] = []
            self.views: list[Any] = []

        async def defer(self, **kwargs: Any) -> None:
            del kwargs

        async def send_message(
            self,
            content: str | None = None,
            *,
            embed: discord.Embed | None = None,
            view: Any = None,
            **kwargs: Any,
        ) -> None:
            del kwargs
            if embed is not None:
                self.embeds.append(embed)
                self.messages.append(_embed_to_text(embed))
            elif content is not None:
                self.messages.append(content)
            self.views.append(view)

    class _CmdFollowup:
        def __init__(self) -> None:
            self.messages: list[str] = []
            self.embeds: list[discord.Embed] = []
            self.views: list[Any] = []

        async def send(
            self,
            content: str | None = None,
            *,
            embed: discord.Embed | None = None,
            view: Any = None,
            **kwargs: Any,
        ) -> None:
            del kwargs
            if embed is not None:
                self.embeds.append(embed)
                self.messages.append(_embed_to_text(embed))
            elif content is not None:
                self.messages.append(content)
            self.views.append(view)

    storage = SQLiteStorage(":memory:")
    text_ch = _FakeTextChannel(200)
    vc = _FakeVoiceChannel(id=100, name="General", members=[])
    member = SimpleNamespace(
        id=10,
        display_name="Alice",
        voice=SimpleNamespace(channel=vc),
    )
    guild = _FakeGuild(1, {100: vc, 200: text_ch}, members={10: member})
    vm = _FakeVoiceManager()
    cog = _make_cog(storage, vm)

    join_interaction = SimpleNamespace(
        guild=guild,
        channel=text_ch,
        user=member,
        response=_CmdResponse(),
        followup=_CmdFollowup(),
    )
    await cog.join.callback(cog, join_interaction)  # type: ignore[arg-type]

    session = vm.get_session(1)
    assert session is not None
    assert [item.text for item in session.enqueued] == [START_ANNOUNCEMENT]
    assert join_interaction.followup.embeds[0].color == COLOR_PRIMARY
    assert isinstance(join_interaction.followup.views[0], VoiceSessionControlView)

    leave_interaction = SimpleNamespace(
        guild=guild,
        channel=text_ch,
        user=member,
        response=_CmdResponse(),
        followup=_CmdFollowup(),
    )
    await cog.leave.callback(cog, leave_interaction)  # type: ignore[arg-type]

    assert [item.text for item in session.played_and_waited] == [END_ANNOUNCEMENT]
    assert vm.disconnect_calls == [1]
    assert vm.get_session(1) is None
    assert any("切断" in msg for msg in leave_interaction.followup.messages)
    assert leave_interaction.followup.embeds[0].color == COLOR_NEUTRAL
    storage.close()


async def test_auto_join_ignores_same_channel_unconfigured_and_bots() -> None:
    storage = SQLiteStorage(":memory:")
    storage.set_auto_join_rule(1, 100, 200)
    configured_vc = _FakeVoiceChannel(id=100, name="General", members=[])
    other_vc = _FakeVoiceChannel(id=101, name="Other", members=[])
    guild = _FakeGuild(1, {100: configured_vc, 101: other_vc})
    vm = _FakeVoiceManager()
    cog = _make_cog(storage, vm)

    human = SimpleNamespace(id=10, display_name="Alice", bot=False, guild=guild)
    other_bot = SimpleNamespace(id=11, display_name="MusicBot", bot=True, guild=guild)

    # Same-channel state change (e.g. mute/unmute)
    configured_vc.members = [human]
    await cog.on_voice_state_update(
        human,  # type: ignore[arg-type]
        SimpleNamespace(channel=configured_vc),  # type: ignore[arg-type]
        SimpleNamespace(channel=configured_vc),  # type: ignore[arg-type]
    )
    assert vm.connect_calls == []

    # Unconfigured VC
    other_vc.members = [human]
    await cog.on_voice_state_update(
        human,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=other_vc),  # type: ignore[arg-type]
    )
    assert vm.connect_calls == []

    # Bot joining configured VC
    configured_vc.members = [other_bot]
    await cog.on_voice_state_update(
        other_bot,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=configured_vc),  # type: ignore[arg-type]
    )
    assert vm.connect_calls == []
    storage.close()


async def test_member_join_and_leave_announcements_use_guild_dictionary() -> None:
    storage = SQLiteStorage(":memory:")
    storage.set_dictionary_entry(1, "小鳥", "ことり")
    storage.set_dictionary_entry(1, "小鳥遊", "たかなし")
    storage.set_dictionary_entry(2, "小鳥遊", "ことりあそび")
    vc = _FakeVoiceChannel(id=100, name="General", members=[SimpleNamespace(bot=False)])
    guild = _FakeGuild(1, {100: vc})
    member = SimpleNamespace(id=10, display_name="小鳥遊", bot=False, guild=guild)
    vc.members.append(member)

    vm = _FakeVoiceManager()
    session = await vm.connect(vc, 200)
    cog = _make_cog(storage, vm)

    await cog.on_voice_state_update(
        member,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=vc),  # type: ignore[arg-type]
    )

    vc.members.remove(member)
    await cog.on_voice_state_update(
        member,  # type: ignore[arg-type]
        SimpleNamespace(channel=vc),  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
    )

    assert [item.text for item in session.enqueued] == [
        "たかなしさんが参加しました",
        "たかなしさんが退出しました",
    ]
    storage.close()


async def test_auto_join_does_not_hijack_active_session_and_auto_leaves_when_empty() -> None:
    storage = SQLiteStorage(":memory:")
    storage.set_auto_join_rule(1, 100, 200)
    storage.set_auto_join_rule(1, 101, 201)

    text_ch_a = _FakeTextChannel(200)
    text_ch_b = _FakeTextChannel(201)
    vc_a = _FakeVoiceChannel(id=100, name="VC-A", members=[])
    vc_b = _FakeVoiceChannel(id=101, name="VC-B", members=[])
    guild = _FakeGuild(1, {100: vc_a, 101: vc_b, 200: text_ch_a, 201: text_ch_b})

    alice = SimpleNamespace(id=10, display_name="Alice", bot=False, guild=guild)
    bob = SimpleNamespace(id=20, display_name="Bob", bot=False, guild=guild)
    vc_a.members = [alice]

    vm = _FakeVoiceManager()
    cog = _make_cog(storage, vm)

    # Alice joins VC-A -> auto-joins VC-A
    await cog.on_voice_state_update(
        alice,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=vc_a),  # type: ignore[arg-type]
    )
    assert vm.connect_calls == [(100, 200)]

    # Bob joins VC-B while Alice is still in VC-A -> does not hijack active session
    vc_b.members = [bob]
    await cog.on_voice_state_update(
        bob,  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=vc_b),  # type: ignore[arg-type]
    )
    assert vm.connect_calls == [(100, 200)]
    assert text_ch_b.sent_messages == []

    # Alice leaves VC-A -> VC-A has 0 humans -> auto-leaves
    vc_a.members = []
    await cog.on_voice_state_update(
        alice,  # type: ignore[arg-type]
        SimpleNamespace(channel=vc_a),  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
    )
    assert vm.disconnect_calls == [1]
    assert vm.get_session(1) is None
    assert any("自動退出" in msg for msg in text_ch_a.sent_messages)
    storage.close()
