"""Tests for voice-centric UI (engine hidden, auto-routing, Japanese voice names)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import discord

from discord_tts.cogs.tts_cog import TTSCog
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.registry import TTSRegistry


def _embed_to_text(embed: discord.Embed) -> str:
    parts = [embed.title or "", embed.description or ""]
    for field in embed.fields:
        parts.append(f"{field.name}: {field.value}")
    if embed.footer and embed.footer.text:
        parts.append(embed.footer.text)
    return "\n".join(p for p in parts if p)


class _VoiceEngineStub(TTSEngine):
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
        return SynthesisResult(audio_bytes=b"data", audio_format="mp3")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        del language
        return list(self._voices)

    def resolve_voice_label(self, voice_id: str) -> str | None:
        for v in self._voices:
            if v.voice_id == voice_id:
                return v.name
        return None


class _FakeResponse:
    def __init__(self) -> None:
        self.done = False
        self.messages: list[str] = []
        self.embeds: list[discord.Embed] = []
        self.views: list[Any] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self, **kwargs: Any) -> None:
        del kwargs
        self.done = True

    async def send_message(
        self,
        content: str | None = None,
        *,
        embed: discord.Embed | None = None,
        view: Any = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.done = True
        if embed is not None:
            self.embeds.append(embed)
            self.messages.append(_embed_to_text(embed))
        elif content is not None:
            self.messages.append(content)
        self.views.append(view)


class _FakeFollowup:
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


class _FakeInteraction:
    def __init__(self, guild_id: int, user_id: int) -> None:
        self.guild = SimpleNamespace(id=guild_id)
        self.user = SimpleNamespace(id=user_id)
        self.response = _FakeResponse()
        self.followup = _FakeFollowup()

    @property
    def all_messages(self) -> list[str]:
        return self.response.messages + self.followup.messages


def _make_cog_with_two_engines() -> tuple[TTSCog, SQLiteStorage, TTSRegistry]:
    registry = TTSRegistry()
    registry.register(
        _VoiceEngineStub(
            "edge",
            [
                VoiceInfo("ja-JP-NanamiNeural", "[Edge] ななみ", "ja-JP", "女性", "edge"),
                VoiceInfo("ja-JP-KeitaNeural", "[Edge] けいた", "ja-JP", "男性", "edge"),
            ],
        ),
        default=True,
    )
    registry.register(
        _VoiceEngineStub(
            "voicevox",
            [
                VoiceInfo("3", "[VOICEVOX] ずんだもん", "ja-JP", "女性", "voicevox"),
            ],
        )
    )
    storage = SQLiteStorage(
        ":memory:",
        default_engine="edge",
        default_voice="ja-JP-NanamiNeural",
    )
    bot = SimpleNamespace(
        storage=storage,
        tts_registry=registry,
    )
    return TTSCog(bot), storage, registry  # type: ignore[arg-type]


def test_cog_hides_engines_from_commands_and_parameters() -> None:
    cog, storage, _ = _make_cog_with_two_engines()
    try:
        command_names = {cmd.name for cmd in cog.get_app_commands()}
        assert "engines" not in command_names

        voice_params = {p.name for p in cog.voice.parameters}
        assert "engine" not in voice_params

        voices_params = {p.name for p in cog.voices.parameters}
        assert voices_params == set()

        settings_set_cmd = next(c for c in cog.settings_group.commands if c.name == "set")
        settings_set_params = {p.name for p in settings_set_cmd.parameters}
        assert "engine" not in settings_set_params
    finally:
        storage.close()


async def test_voice_autocomplete_returns_japanese_names_without_engine_leak() -> None:
    cog, storage, _ = _make_cog_with_two_engines()
    try:
        interaction = _FakeInteraction(guild_id=1, user_id=10)
        choices = await cog._voice_autocomplete(interaction, "")  # type: ignore[arg-type]
        assert [(c.name, c.value) for c in choices] == [
            ("[Edge] ななみ（女性）", "[Edge] ななみ"),
            ("[Edge] けいた（男性）", "[Edge] けいた"),
            ("[VOICEVOX] ずんだもん（女性）", "[VOICEVOX] ずんだもん"),
        ]
        for c in choices:
            assert "ja-JP" not in c.name

        filtered = await cog._voice_autocomplete(interaction, "けい")  # type: ignore[arg-type]
        assert [(c.name, c.value) for c in filtered] == [
            ("[Edge] けいた（男性）", "[Edge] けいた")
        ]
    finally:
        storage.close()


async def test_voice_and_settings_auto_route_engine_without_exposing_it() -> None:
    cog, storage, registry = _make_cog_with_two_engines()
    try:
        user_interaction = _FakeInteraction(guild_id=1, user_id=42)
        await cog.voice.callback(  # type: ignore[arg-type]
            cog, user_interaction, voice="[VOICEVOX] ずんだもん"
        )

        effective_user = storage.resolve_voice_config(1, 42, registry)
        assert effective_user.engine_id == "voicevox"
        assert effective_user.voice_id == "3"
        assert len(user_interaction.all_messages) == 1
        user_reply = user_interaction.all_messages[0]
        assert "[VOICEVOX] ずんだもん" in user_reply
        assert "voicevox" not in user_reply
        assert "エンジン" not in user_reply

        settings_interaction = _FakeInteraction(guild_id=1, user_id=42)
        settings_set_cmd = next(c for c in cog.settings_group.commands if c.name == "set")
        await settings_set_cmd.callback(  # type: ignore[arg-type]
            cog,
            settings_interaction,
            voice="けいた",
        )
        guild_settings = storage.get_guild_settings(1)
        assert guild_settings.default_engine == "edge"
        assert guild_settings.default_voice == "ja-JP-KeitaNeural"
        guild_reply = settings_interaction.all_messages[0]
        assert "[Edge] けいた" in guild_reply
        assert "edge" not in guild_reply
        assert "エンジン" not in guild_reply
        assert "ja-JP-KeitaNeural" not in guild_reply
    finally:
        storage.close()
