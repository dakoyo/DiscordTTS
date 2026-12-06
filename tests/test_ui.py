"""Tests for rich Embed builders, UI emoji resolution, Views, and VoiceSettingsModal."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest

from discord_tts.audio.player import QueueItem
from discord_tts.cogs.tts_cog import END_ANNOUNCEMENT, TTSCog
from discord_tts.storage.sqlite import AutoJoinRule, GuildSettings, SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.registry import TTSRegistry
from discord_tts.ui import (
    COLOR_ERROR,
    COLOR_NEUTRAL,
    COLOR_PRIMARY,
    COLOR_WARNING,
    UIEmojiSet,
    VoiceEmojiSet,
    VoiceListView,
    VoiceSessionControlView,
    VoiceSettingsModal,
    VoiceSettingsView,
    build_autojoin_list_embed,
    build_dictionary_list_embed,
    build_error_embed,
    build_guild_settings_embed,
    build_join_embed,
    build_voice_select_groups,
    build_voice_settings_embed,
    build_voices_embed,
    build_warning_embed,
    format_voice_with_emoji,
    parse_float_input,
    resolve_ui_emojis,
    strip_engine_prefix,
    sync_ui_emojis,
    sync_voice_emojis,
)


class _StubEngine(TTSEngine):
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
        return SynthesisResult(audio_bytes=b"ok", audio_format="mp3")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        del language
        return list(self._voices)

    def resolve_voice_label(self, voice_id: str) -> str | None:
        for v in self._voices:
            if v.voice_id == voice_id:
                return v.name
        return None


class _FakeInteractionResponse:
    def __init__(self) -> None:
        self.done = False
        self.deferred_kwargs: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.edited: list[dict[str, Any]] = []
        self.modals: list[discord.ui.Modal] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self, **kwargs: Any) -> None:
        self.done = True
        self.deferred_kwargs.append(kwargs)

    async def send_message(self, content: str | None = None, **kwargs: Any) -> None:
        self.done = True
        self.sent.append({"content": content, **kwargs})

    async def edit_message(self, **kwargs: Any) -> None:
        self.done = True
        self.edited.append(kwargs)

    async def send_modal(self, modal: discord.ui.Modal) -> None:
        self.done = True
        self.modals.append(modal)


class _FakeInteractionFollowup:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send(self, content: str | None = None, **kwargs: Any) -> None:
        self.sent.append({"content": content, **kwargs})


class _FakeInteraction:
    def __init__(
        self,
        guild_id: int = 1,
        user_id: int = 10,
        *,
        display_name: str = "テストユーザー",
        avatar_url: str | None = "https://example.com/avatar.png",
    ) -> None:
        self.guild = SimpleNamespace(id=guild_id)
        self.user = SimpleNamespace(
            id=user_id,
            mention=f"<@{user_id}>",
            display_name=display_name,
            display_avatar=SimpleNamespace(url=avatar_url) if avatar_url else None,
        )
        self.response = _FakeInteractionResponse()
        self.followup = _FakeInteractionFollowup()


def _make_full_voice_catalog() -> tuple[TTSRegistry, list[VoiceInfo]]:
    edge = [
        VoiceInfo("ja-JP-NanamiNeural", "[Edge] ななみ", "ja-JP", "女性", "edge"),
        VoiceInfo("ja-JP-KeitaNeural", "[Edge] けいた", "ja-JP", "男性", "edge"),
    ]
    voicevox = [
        VoiceInfo(str(i), f"[VV] キャラ{i}", "ja-JP", "女性", "voicevox")
        for i in range(1, 15)
    ]
    gemini = [
        VoiceInfo(f"g{i}", f"[Gemini] 声{i}", "ja-JP", "女性", "gemini")
        for i in range(1, 9)
    ]
    gcp = [
        VoiceInfo(f"gcp-{i}", f"[GCP] 音声{i}", "ja-JP", "男性", "google_cloud")
        for i in range(1, 16)
    ]
    registry = TTSRegistry()
    registry.register(_StubEngine("edge", edge), default=True)
    registry.register(_StubEngine("voicevox", voicevox))
    registry.register(_StubEngine("gemini", gemini))
    registry.register(_StubEngine("google_cloud", gcp))
    return registry, [*edge, *voicevox, *gemini, *gcp]


def test_embed_theme_colors_and_builders() -> None:
    assert COLOR_PRIMARY.value == 0x775CFF
    assert build_warning_embed("注意", "詳細").color == COLOR_WARNING
    assert build_error_embed("失敗", "詳細").color == COLOR_ERROR

    _, voices = _make_full_voice_catalog()
    voices_embed = build_voices_embed(voices)
    assert voices_embed.color == COLOR_PRIMARY
    assert len(voices_embed.fields) == 4
    assert voices_embed.footer.text == "全 39 種類"
    for field in voices_embed.fields:
        assert len(field.value or "") <= 1024

    join_embed = build_join_embed(
        "testvc",
        "<#200>",
        auto_joined=True,
        thumbnail_url="https://example.com/avatar.png",
    )
    assert join_embed.color == COLOR_PRIMARY
    assert "testvc に接続しました" in (join_embed.title or "")
    assert join_embed.description == "読み上げ対象: <#200>"
    assert join_embed.fields == []
    assert join_embed.footer.text is None
    assert join_embed.thumbnail.url == "https://example.com/avatar.png"

    voice_embed = build_voice_settings_embed("[VV] ずんだもん", 1.0, 0.0, is_custom=True)
    assert voice_embed.color == COLOR_PRIMARY
    assert voice_embed.title == "🗣️ 読み上げ設定"
    assert voice_embed.description == "`[VV] ずんだもん`"
    assert [(f.name, f.value) for f in voice_embed.fields] == [
        ("速度", "`1.00`"),
        ("高さ", "`+0.00`"),
    ]
    assert voice_embed.footer.text is None

    guild_embed = build_guild_settings_embed(
        GuildSettings(guild_id=1, default_engine="edge", default_voice="ja-JP-NanamiNeural"),
        "[Edge] ななみ",
        auto_join_count=2,
    )
    assert guild_embed.color == COLOR_PRIMARY
    assert "[Edge] ななみ" in (guild_embed.description or "")

    dict_embed = build_dictionary_list_embed({"Discord": "ディスコード"})
    assert dict_embed.color == COLOR_PRIMARY
    assert "ディスコード" in (dict_embed.description or "")

    auto_embed = build_autojoin_list_embed([AutoJoinRule(1, 100, 200)])
    assert auto_embed.color == COLOR_PRIMARY
    assert "<#100> → <#200>" in (auto_embed.description or "")


def test_parse_float_input() -> None:
    assert parse_float_input("1.25", min_value=0.5, max_value=2.0, label="速度") == 1.25
    assert parse_float_input("１．２５", min_value=0.5, max_value=2.0, label="速度") == 1.25
    assert parse_float_input("−０．３５", min_value=-1.0, max_value=1.0, label="高さ") == -0.35

    for bad in ("", "abc", "NaN", "inf", "3.0", "0.1"):
        with pytest.raises(ValueError):
            parse_float_input(bad, min_value=0.5, max_value=2.0, label="速度")


def test_resolve_ui_emojis() -> None:
    defaults = resolve_ui_emojis([])
    assert defaults == UIEmojiSet()

    custom_settings = SimpleNamespace(name="TTS_Settings", id=111)
    custom_skip = SimpleNamespace(name="tts_skip", id=222)
    resolved = resolve_ui_emojis([custom_settings, custom_skip])
    assert resolved.settings is custom_settings
    assert resolved.skip is custom_skip
    assert resolved.voice == "🗣️"


async def test_voice_settings_modal_structure_and_submission() -> None:
    registry, voices = _make_full_voice_catalog()
    storage = SQLiteStorage(":memory:", default_engine="edge", default_voice="ja-JP-NanamiNeural")
    bot = SimpleNamespace(storage=storage, tts_registry=registry, ui_emojis=UIEmojiSet())

    # Small catalog (<= 25) -> 1 Select + 2 TextInputs
    small_modal = VoiceSettingsModal(
        bot=bot,
        guild_id=1,
        user_id=10,
        voices=voices[:2],
        current_engine_id="edge",
        current_voice_id="ja-JP-NanamiNeural",
        current_speed=1.0,
        current_pitch=0.0,
    )
    assert len(small_modal._voice_selects) == 1
    assert len(small_modal.children) == 3

    # Full 39-voice catalog -> 2 Selects (each <= 25 options) + 2 TextInputs = 4 Label items
    modal = VoiceSettingsModal(
        bot=bot,
        guild_id=1,
        user_id=10,
        voices=voices,
        current_engine_id="edge",
        current_voice_id="ja-JP-NanamiNeural",
        current_speed=1.0,
        current_pitch=0.0,
    )
    assert len(modal._voice_selects) == 2
    assert len(modal.children) <= 5
    for select in modal._voice_selects:
        assert 1 <= len(select.options) <= 25

    payload = modal.to_dict()
    assert [c["type"] for c in payload["components"]] == [18, 18, 18, 18]

    # Submit via Modal._scheduled_task in an isolated Task (matching discord.py dispatch)
    interaction1 = _FakeInteraction(guild_id=1, user_id=10)
    await asyncio.create_task(
        modal._scheduled_task(
            interaction1,  # type: ignore[arg-type]
            [
                {
                    "type": 18,
                    "component": {
                        "type": 3,
                        "custom_id": "tts:modal:voice:0",
                        "values": ["edge:ja-JP-NanamiNeural"],
                    },
                },
                {
                    "type": 18,
                    "component": {
                        "type": 3,
                        "custom_id": "tts:modal:voice:1",
                        "values": ["google_cloud:gcp-3"],
                    },
                },
                {
                    "type": 18,
                    "component": {"type": 4, "custom_id": "tts:modal:speed", "value": "１．３"},
                },
                {
                    "type": 18,
                    "component": {"type": 4, "custom_id": "tts:modal:pitch", "value": "０．２"},
                },
            ],  # type: ignore[arg-type]
            {},
        )
    )
    effective = storage.resolve_voice_config(1, 10, registry)
    assert effective.engine_id == "google_cloud"
    assert effective.voice_id == "gcp-3"
    assert effective.speed == 1.3
    assert effective.pitch == 0.2
    modal_sent = interaction1.response.sent[0]
    assert modal_sent["ephemeral"] is False
    assert modal_sent["embed"].color == COLOR_PRIMARY
    assert modal_sent["embed"].author.name == "テストユーザー"
    assert modal_sent["embed"].author.icon_url == "https://example.com/avatar.png"
    assert isinstance(modal_sent["view"], VoiceSettingsView)

    # Speed/pitch-only change preserves current voice
    modal2 = VoiceSettingsModal(
        bot=bot,
        guild_id=1,
        user_id=10,
        voices=voices,
        current_engine_id=effective.engine_id,
        current_voice_id=effective.voice_id,
        current_speed=effective.speed,
        current_pitch=effective.pitch,
    )
    modal2.speed_input._value = "0.90"
    modal2.pitch_input._value = "-0.10"
    interaction2 = _FakeInteraction(guild_id=1, user_id=10)
    await modal2.on_submit(interaction2)  # type: ignore[arg-type]
    effective2 = storage.resolve_voice_config(1, 10, registry)
    assert effective2.engine_id == "google_cloud"
    assert effective2.voice_id == "gcp-3"
    assert effective2.speed == 0.9
    assert effective2.pitch == -0.1

    # Invalid input returns warning embed without corrupting settings
    modal2.speed_input._value = "9.99"
    interaction3 = _FakeInteraction(guild_id=1, user_id=10)
    await modal2.on_submit(interaction3)  # type: ignore[arg-type]
    assert interaction3.response.sent[0]["ephemeral"] is True
    assert interaction3.response.sent[0]["embed"].color == COLOR_WARNING
    assert storage.resolve_voice_config(1, 10, registry).speed == 0.9
    storage.close()


async def test_voice_command_no_args_and_view_buttons() -> None:
    registry, _ = _make_full_voice_catalog()
    storage = SQLiteStorage(":memory:", default_engine="edge", default_voice="ja-JP-NanamiNeural")
    skipped = False

    class _FakeSession:
        def skip(self) -> bool:
            nonlocal skipped
            skipped = True
            return True

        async def play_now_and_wait(self, item: QueueItem, *, timeout: float = 8.0) -> None:
            del timeout
            assert item.text == END_ANNOUNCEMENT

    active_session: _FakeSession | None = _FakeSession()
    disconnected: list[int] = []

    async def _disconnect(guild_id: int) -> bool:
        nonlocal active_session
        disconnected.append(guild_id)
        active_session = None
        return True

    voice_manager = SimpleNamespace(
        get_session=lambda guild_id: active_session if guild_id == 1 else None,
        disconnect=_disconnect,
    )
    bot = SimpleNamespace(
        storage=storage,
        tts_registry=registry,
        voice_manager=voice_manager,
        ui_emojis=UIEmojiSet(),
    )
    cog = TTSCog(bot, auto_join_delay=0.0)  # type: ignore[arg-type]

    # /voice with no arguments -> #775CFF Embed + VoiceSettingsView
    voice_interaction = _FakeInteraction(guild_id=1, user_id=10)
    await cog.voice.callback(cog, voice_interaction)  # type: ignore[arg-type]
    sent = voice_interaction.response.sent[0]
    assert sent["embed"].color == COLOR_PRIMARY
    assert isinstance(sent["view"], VoiceSettingsView)
    assert sent["ephemeral"] is True

    settings_view = VoiceSettingsView(bot)
    assert settings_view.timeout is None
    assert [getattr(c, "custom_id", None) for c in settings_view.children] == [
        "tts:voice:open_modal",
        "tts:voice:list",
        "tts:voice:reset",
    ]

    # Clicking open_modal sends VoiceSettingsModal
    modal_interaction = _FakeInteraction(guild_id=1, user_id=10)
    await settings_view._on_open_modal(modal_interaction)  # type: ignore[arg-type]
    assert len(modal_interaction.response.modals) == 1
    assert isinstance(modal_interaction.response.modals[0], VoiceSettingsModal)

    # Clicking voice list shows grouped Embed + VoiceListView
    list_interaction = _FakeInteraction(guild_id=1, user_id=10)
    await settings_view._on_list_voices(list_interaction)  # type: ignore[arg-type]
    assert list_interaction.response.sent[0]["embed"].color == COLOR_PRIMARY
    assert isinstance(list_interaction.response.sent[0]["view"], VoiceListView)

    # Updating then clicking reset sends a public message with user author info
    storage.update_user_settings(1, 10, engine_id="voicevox", voice_id="3", speed=1.5, pitch=0.4)
    reset_interaction = _FakeInteraction(guild_id=1, user_id=10, display_name="花子")
    await settings_view._on_reset(reset_interaction)  # type: ignore[arg-type]
    assert storage.get_user_settings(1, 10) is None
    reset_sent = reset_interaction.response.sent[0]
    assert reset_sent["ephemeral"] is False
    assert reset_sent["embed"].color == COLOR_PRIMARY
    assert reset_sent["embed"].author.name == "花子"

    # /voice with voice argument -> public defer + public followup with user author
    cmd_update_interaction = _FakeInteraction(guild_id=1, user_id=10, display_name="太郎")
    await cog.voice.callback(  # type: ignore[arg-type]
        cog,
        cmd_update_interaction,
        voice="[Edge] けいた",
    )
    assert cmd_update_interaction.response.deferred_kwargs == [
        {"ephemeral": False, "thinking": True}
    ]
    cmd_followup = cmd_update_interaction.followup.sent[0]
    assert cmd_followup["ephemeral"] is False
    assert cmd_followup["embed"].author.name == "太郎"

    # /voice reset=True -> public response with user author
    cmd_reset_interaction = _FakeInteraction(guild_id=1, user_id=10, display_name="次郎")
    await cog.voice.callback(cog, cmd_reset_interaction, reset=True)  # type: ignore[arg-type]
    cmd_reset_sent = cmd_reset_interaction.response.sent[0]
    assert cmd_reset_sent["ephemeral"] is False
    assert cmd_reset_sent["embed"].author.name == "次郎"

    # VoiceSessionControlView persistent buttons (skip + leave)
    panel_view = VoiceSessionControlView(bot)
    assert panel_view.timeout is None
    assert [getattr(c, "custom_id", None) for c in panel_view.children] == [
        "tts:panel:voice_settings",
        "tts:panel:voices",
        "tts:panel:skip",
        "tts:panel:leave",
    ]

    skip_interaction = _FakeInteraction(guild_id=1, user_id=10)
    await panel_view._on_skip(skip_interaction)  # type: ignore[arg-type]
    assert skipped is True
    assert skip_interaction.response.sent[0]["embed"].color == COLOR_PRIMARY

    leave_interaction = _FakeInteraction(guild_id=1, user_id=10)
    await panel_view._on_leave(leave_interaction)  # type: ignore[arg-type]
    assert disconnected == [1]
    assert leave_interaction.followup.sent[0]["embed"].color == COLOR_NEUTRAL
    storage.close()


async def test_sync_ui_emojis_uploads_missing_and_falls_back(tmp_path: Path) -> None:
    existing_settings = SimpleNamespace(name="tts_settings", id=101)
    (tmp_path / "tts_settings.png").write_bytes(b"\x89PNG-duplicate")
    (tmp_path / "tts_voice.png").write_bytes(b"\x89PNG-voice")
    (tmp_path / "tts_skip.png").write_bytes(b"\x89PNG-skip")

    class _UploadBot:
        def __init__(self, *, fail_name: str | None = None) -> None:
            self.fail_name = fail_name
            self.uploaded: list[tuple[str, bytes]] = []

        async def create_application_emoji(self, *, name: str, image: bytes) -> Any:
            if name == self.fail_name:
                raise RuntimeError("upload error")
            self.uploaded.append((name, image))
            return SimpleNamespace(name=name, id=len(self.uploaded) + 500)

    # Reuses existing tts_settings, uploads missing tts_voice & tts_skip
    bot_ok = _UploadBot()
    synced = await sync_ui_emojis(
        bot_ok,
        [existing_settings],
        emoji_dir=tmp_path,
        auto_upload=True,
    )
    assert synced.settings is existing_settings
    assert synced.voice.name == "tts_voice"  # type: ignore[union-attr]
    assert synced.skip.name == "tts_skip"  # type: ignore[union-attr]
    assert synced.clear == "🧹"
    assert [name for name, _ in bot_ok.uploaded] == ["tts_voice", "tts_skip"]

    # auto_upload=False skips upload
    bot_disabled = _UploadBot()
    synced_disabled = await sync_ui_emojis(
        bot_disabled,
        [existing_settings],
        emoji_dir=tmp_path,
        auto_upload=False,
    )
    assert synced_disabled.settings is existing_settings
    assert synced_disabled.voice == "🗣️"
    assert bot_disabled.uploaded == []

    # Upload failure falls back cleanly to Unicode
    bot_failing = _UploadBot(fail_name="tts_skip")
    synced_partial = await sync_ui_emojis(
        bot_failing,
        [existing_settings],
        emoji_dir=tmp_path,
        auto_upload=True,
    )
    assert synced_partial.voice.name == "tts_voice"  # type: ignore[union-attr]
    assert synced_partial.skip == "⏭️"


def test_bundled_lucide_emoji_assets_exist_and_are_valid_pngs() -> None:
    expected_names = (
        "tts_voice",
        "tts_connect",
        "tts_disconnect",
        "tts_settings",
        "tts_voices",
        "tts_skip",
        "tts_clear",
        "tts_dict",
        "tts_autojoin",
        "tts_reset",
    )
    emoji_dir = Path("assets/emojis")
    for name in expected_names:
        path = emoji_dir / f"{name}.png"
        assert path.is_file(), f"Missing generated emoji PNG: {path}"
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert 0 < len(data) < 256 * 1024
    assert (emoji_dir / "LICENSE.txt").is_file()


def test_voice_emoji_set_and_formatting() -> None:
    assert strip_engine_prefix("[Edge] ななみ") == "ななみ"
    assert strip_engine_prefix("[Gemini] Zephyr") == "Zephyr"
    assert strip_engine_prefix("ななみ") == "ななみ"

    edge_emoji = discord.PartialEmoji(name="engine_edge", id=101)
    gemini_emoji = discord.PartialEmoji(name="engine_gemini", id=202)
    zunda_emoji = discord.PartialEmoji(name="vv_zundamon", id=303)
    vv_emoji = discord.PartialEmoji(name="engine_voicevox", id=404)

    voice_emojis = VoiceEmojiSet(
        by_engine={"edge": edge_emoji, "gemini": gemini_emoji, "voicevox": vv_emoji},
        by_voice={"voicevox:3": zunda_emoji},
    )
    assert voice_emojis.get("edge", "ja-JP-NanamiNeural") is edge_emoji
    assert voice_emojis.get("gemini", "Zephyr") is gemini_emoji
    # Per-voice emoji overrides engine emoji
    assert voice_emojis.get("voicevox", "3") is zunda_emoji
    assert voice_emojis.get("voicevox", "8") is vv_emoji
    assert voice_emojis.get("google_cloud", "ja-JP-Wavenet-A") is None

    assert (
        format_voice_with_emoji(
            "[Edge] ななみ",
            engine_id="edge",
            voice_id="ja-JP-NanamiNeural",
            voice_emojis=voice_emojis,
        )
        == "<:engine_edge:101> `ななみ`"
    )
    assert (
        format_voice_with_emoji(
            "[GCP] あかり",
            engine_id="google_cloud",
            voice_id="ja-JP-Wavenet-A",
            voice_emojis=voice_emojis,
        )
        == "`[GCP] あかり`"
    )


async def test_sync_voice_emojis_and_ui_rendering(tmp_path: Path) -> None:
    existing_edge = SimpleNamespace(name="engine_edge", id=111)
    (tmp_path / "engine_edge.png").write_bytes(b"\x89PNG-dup")
    (tmp_path / "engine_gemini.png").write_bytes(b"\x89PNG-gem")
    (tmp_path / "engine_voicevox.png").write_bytes(b"\x89PNG-vv")

    class _VoiceUploadBot:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.uploaded: list[str] = []

        async def create_application_emoji(self, *, name: str, image: bytes) -> Any:
            del image
            if self.fail:
                raise RuntimeError("upload failed")
            self.uploaded.append(name)
            return SimpleNamespace(name=name, id=222)

    bot_ok = _VoiceUploadBot()
    synced = await sync_voice_emojis(
        bot_ok,
        [existing_edge],
        emoji_dir=tmp_path,
        auto_upload=True,
    )
    assert synced.get("edge") is existing_edge
    assert synced.get("gemini").name == "engine_gemini"  # type: ignore[union-attr]
    assert synced.get("voicevox").name == "engine_voicevox"  # type: ignore[union-attr]
    assert bot_ok.uploaded == ["engine_gemini", "engine_voicevox"]

    bot_disabled = _VoiceUploadBot()
    synced_off = await sync_voice_emojis(
        bot_disabled,
        [existing_edge],
        emoji_dir=tmp_path,
        auto_upload=False,
    )
    assert synced_off.get("edge") is existing_edge
    assert synced_off.get("gemini") is None
    assert synced_off.get("voicevox") is None
    assert bot_disabled.uploaded == []

    bot_err = _VoiceUploadBot(fail=True)
    synced_err = await sync_voice_emojis(
        bot_err,
        [existing_edge],
        emoji_dir=tmp_path,
        auto_upload=True,
    )
    assert synced_err.get("edge") is existing_edge
    assert synced_err.get("gemini") is None
    assert synced_err.get("voicevox") is None

    # Modal & Embeds render Edge/Gemini/VOICEVOX emojis + strip prefixes, leaving GCP intact
    edge_partial = discord.PartialEmoji(name="engine_edge", id=111)
    gemini_partial = discord.PartialEmoji(name="engine_gemini", id=222)
    vv_partial = discord.PartialEmoji(name="engine_voicevox", id=333)
    voice_emojis = VoiceEmojiSet(
        by_engine={"edge": edge_partial, "gemini": gemini_partial, "voicevox": vv_partial}
    )

    registry, voices = _make_full_voice_catalog()
    storage = SQLiteStorage(":memory:", default_engine="edge", default_voice="ja-JP-NanamiNeural")
    bot = SimpleNamespace(
        storage=storage,
        tts_registry=registry,
        ui_emojis=UIEmojiSet(),
        voice_emojis=voice_emojis,
    )
    modal = VoiceSettingsModal(
        bot=bot,
        guild_id=1,
        user_id=10,
        voices=voices,
        current_engine_id="edge",
        current_voice_id="ja-JP-NanamiNeural",
        current_speed=1.0,
        current_pitch=0.0,
    )
    opts_by_val = {
        opt.value: opt
        for select in modal._voice_selects
        for opt in select.options
    }
    assert opts_by_val["edge:ja-JP-NanamiNeural"].label == "ななみ"
    assert opts_by_val["edge:ja-JP-NanamiNeural"].emoji == edge_partial
    assert opts_by_val["gemini:g1"].label == "声1"
    assert opts_by_val["gemini:g1"].emoji == gemini_partial
    assert opts_by_val["voicevox:1"].label == "キャラ1"
    assert opts_by_val["voicevox:1"].emoji == vv_partial
    assert opts_by_val["google_cloud:gcp-1"].label == "[GCP] 音声1"
    assert opts_by_val["google_cloud:gcp-1"].emoji is None

    v_embed = build_voice_settings_embed(
        "[Gemini] 声1",
        1.0,
        0.0,
        engine_id="gemini",
        voice_id="g1",
        voice_emojis=voice_emojis,
    )
    assert v_embed.description == "<:engine_gemini:222> `声1`"

    list_embed = build_voices_embed(voices, voice_emojis=voice_emojis)
    edge_field = next(f for f in list_embed.fields if "Edge" in (f.name or ""))
    assert "<:engine_edge:111> `ななみ`" in (edge_field.value or "")
    vv_field = next(f for f in list_embed.fields if "VOICEVOX" in (f.name or ""))
    assert "<:engine_voicevox:333> `キャラ1`" in (vv_field.value or "")
    gcp_field = next(f for f in list_embed.fields if "Google Cloud" in (f.name or ""))
    assert "`[GCP] 音声1`" in (gcp_field.value or "")

    guild_embed = build_guild_settings_embed(
        GuildSettings(guild_id=1, default_engine="edge", default_voice="ja-JP-NanamiNeural"),
        "[Edge] ななみ",
        auto_join_count=1,
        voice_emojis=voice_emojis,
    )
    assert guild_embed.description == "<:engine_edge:111> `ななみ`"
    storage.close()


def test_bundled_voice_emoji_manifest_and_pngs() -> None:
    manifest_path = Path("assets/voice_emojis.json")
    assert manifest_path.is_file()
    for name in ("engine_edge", "engine_gemini", "engine_voicevox"):
        png_path = Path("assets/voice_emojis") / f"{name}.png"
        assert png_path.is_file(), f"Missing voice emoji PNG: {png_path}"
        data = png_path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert 0 < len(data) < 256 * 1024


def test_build_voice_select_groups_dynamic_labels_without_gemini() -> None:
    voices = [
        VoiceInfo("ja-JP-NanamiNeural", "[Edge] ななみ", "ja-JP", "女性", "edge"),
        VoiceInfo("ja-JP-KeitaNeural", "[Edge] けいた", "ja-JP", "男性", "edge"),
        *[
            VoiceInfo(str(i), f"[VV] キャラ{i}", "ja-JP", "女性", "voicevox")
            for i in range(1, 23)
        ],
        *[
            VoiceInfo(f"gcp-{i}", f"[GCP] 音声{i}", "ja-JP", "男性", "google_cloud")
            for i in range(1, 16)
        ],
    ]
    groups = build_voice_select_groups(voices)
    assert len(groups) == 2
    primary_label, primary_items = groups[0]
    secondary_label, secondary_items = groups[1]
    assert len(primary_items) == 24
    assert len(secondary_items) == 15
    assert "VOICEVOX / Edge" in primary_label
    assert "Gemini" not in primary_label
    assert "GCP" in secondary_label
    assert "AquesTalk" not in secondary_label


