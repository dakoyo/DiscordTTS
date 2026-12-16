"""Slash commands and event listeners for Discord TTS playback and configuration."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import discord
from discord import app_commands
from discord.ext import commands

from discord_tts.audio.player import QueueItem
from discord_tts.audio.reaction import ReactionHandle
from discord_tts.tts.base import TTSError, format_voice_label
from discord_tts.tts.sanitizer import apply_dictionary, extract_urls, sanitize_text
from discord_tts.ui import (
    COLOR_NEUTRAL,
    COLOR_PRIMARY,
    VoiceListView,
    VoiceSessionControlView,
    VoiceSettingsView,
    build_autojoin_list_embed,
    build_dictionary_list_embed,
    build_embed,
    build_error_embed,
    build_guild_settings_embed,
    build_join_embed,
    build_leave_embed,
    build_voice_settings_embed,
    build_voices_embed,
    build_warning_embed,
    get_ui_emojis,
    get_voice_emojis,
)

if TYPE_CHECKING:
    from discord_tts.bot import TTSBot

logger = logging.getLogger(__name__)

AUTO_JOIN_SETTLE_DELAY = 1.0
START_ANNOUNCEMENT = "読み上げを開始します"
END_ANNOUNCEMENT = "読み上げを終了します"


@dataclass(slots=True)
class _ActiveMessageEntry:
    guild_id: int
    author_id: int
    reaction_handle: ReactionHandle | None


def _is_reply_message(message: Any) -> bool:
    """Return True when ``message`` is a Discord reply (excluding forwards)."""
    msg_type = getattr(message, "type", None)
    if msg_type == discord.MessageType.reply:
        return True

    reference = getattr(message, "reference", None)
    if reference is None:
        return False

    ref_type = getattr(reference, "type", discord.MessageReferenceType.default)
    if ref_type == discord.MessageReferenceType.forward:
        return False

    return msg_type in (None, discord.MessageType.default)


def _format_spoken_message(
    text: str,
    *,
    is_reply: bool,
    read_username: bool,
    display_name: str,
) -> str:
    """Apply reply and username prefixes in natural spoken order."""
    formatted = f"リプライ、{text}" if is_reply else text
    if read_username:
        formatted = f"{display_name}、{formatted}"
    return formatted


class TTSCog(commands.Cog):
    """Provides TTS voice connection commands, settings, dictionary, and message reading."""

    settings_group = app_commands.Group(
        name="settings",
        description="サーバー全体の読み上げ設定を表示・変更します",
        guild_only=True,
    )
    dict_group = app_commands.Group(
        name="dict",
        description="サーバー固有の読み上げ辞書を管理します",
        guild_only=True,
    )
    autojoin_group = app_commands.Group(
        name="autojoin",
        description="自動参加するボイスチャンネル設定を管理します",
        guild_only=True,
    )

    def __init__(
        self,
        bot: TTSBot,
        *,
        auto_join_delay: float = AUTO_JOIN_SETTLE_DELAY,
    ) -> None:
        self.bot = bot
        self.auto_join_delay = auto_join_delay
        self._auto_join_locks: dict[int, asyncio.Lock] = {}
        self._active_messages: dict[int, _ActiveMessageEntry] = {}

    def _get_auto_join_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._auto_join_locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._auto_join_locks[guild_id] = lock
        return lock

    def _bot_avatar_url(self) -> str | None:
        user = getattr(self.bot, "user", None)
        avatar = getattr(user, "display_avatar", None)
        return getattr(avatar, "url", None)

    def _make_system_queue_item(self, guild_id: int, text: str) -> QueueItem:
        voice_cfg = self.bot.storage.resolve_guild_voice_config(
            guild_id,
            self.bot.tts_registry,
        )
        return QueueItem(
            text=text,
            engine_id=voice_cfg.engine_id,
            voice_id=voice_cfg.voice_id,
            speed=voice_cfg.speed,
            pitch=voice_cfg.pitch,
            volume=voice_cfg.volume,
        )

    # ------------------------------------------------------------------
    # Autocomplete helpers
    # ------------------------------------------------------------------

    async def _voice_autocomplete(
        self,
        interaction: discord.Interaction,
        current: str,
    ) -> list[app_commands.Choice[str]]:
        if interaction.guild is None:
            return []

        try:
            voices = await self.bot.tts_registry.list_all_voices()
        except TTSError:
            return []

        name_counts: dict[str, int] = {}
        for voice in voices:
            key = voice.name.lower()
            name_counts[key] = name_counts.get(key, 0) + 1

        needle = current.strip().lower()
        choices: list[app_commands.Choice[str]] = []
        for voice in voices:
            label = format_voice_label(voice)
            gender_text = (voice.gender or "").lower()
            if (
                not needle
                or needle in voice.name.lower()
                or needle in gender_text
                or needle in voice.voice_id.lower()
            ):
                value = (
                    voice.name
                    if name_counts.get(voice.name.lower(), 0) == 1
                    else voice.voice_id
                )
                choices.append(app_commands.Choice(name=label[:100], value=value[:100]))
            if len(choices) >= 25:
                break
        return choices

    # ------------------------------------------------------------------
    # Voice connection & queue control commands
    # ------------------------------------------------------------------

    @app_commands.command(
        name="join",
        description="現在のボイスチャンネルに接続して、このチャンネルの読み上げを開始します",
    )
    @app_commands.guild_only()
    async def join(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None or interaction.channel is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "実行不可",
                    "サーバー内のチャンネルで実行してください。",
                ),
                ephemeral=True,
            )
            return

        member = interaction.guild.get_member(interaction.user.id)
        voice_state = member.voice if member else None
        if voice_state is None or voice_state.channel is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "ボイスチャンネル未参加",
                    "先にボイスチャンネルに参加してから `/join` を実行してください。",
                ),
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        try:
            session = await self.bot.voice_manager.connect(
                voice_state.channel,
                interaction.channel.id,
            )
        except Exception as exc:
            logger.exception("Failed to join voice channel in guild %s", interaction.guild.id)
            await interaction.followup.send(
                embed=build_error_embed(
                    "接続失敗",
                    f"ボイスチャンネルへの接続に失敗しました: `{exc}`",
                ),
                ephemeral=True,
            )
            return

        emojis = get_ui_emojis(self.bot)
        session.enqueue(self._make_system_queue_item(interaction.guild.id, START_ANNOUNCEMENT))
        mention = getattr(interaction.channel, "mention", f"<#{interaction.channel.id}>")
        await interaction.followup.send(
            embed=build_join_embed(
                voice_state.channel.name,
                mention,
                auto_joined=False,
                emojis=emojis,
                thumbnail_url=self._bot_avatar_url(),
            ),
            view=VoiceSessionControlView(self.bot),
        )

    @app_commands.command(
        name="leave",
        description="ボイスチャンネルから切断し、読み上げキューをクリアします",
    )
    @app_commands.guild_only()
    async def leave(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        session = self.bot.voice_manager.get_session(interaction.guild.id)
        if session is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "未接続",
                    "現在ボイスチャンネルに接続していません。",
                ),
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        await session.play_now_and_wait(
            self._make_system_queue_item(interaction.guild.id, END_ANNOUNCEMENT)
        )
        await self.bot.voice_manager.disconnect(interaction.guild.id)
        await interaction.followup.send(
            embed=build_leave_embed(auto_left=False, emojis=emojis)
        )

    @app_commands.command(name="skip", description="現在再生中の読み上げをスキップします")
    @app_commands.guild_only()
    async def skip(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        session = self.bot.voice_manager.get_session(interaction.guild.id)
        if session is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "未接続",
                    "現在ボイスチャンネルに接続していません。",
                ),
                ephemeral=True,
            )
            return

        if session.skip():
            await interaction.response.send_message(
                embed=build_embed(f"{emojis.skip} スキップしました")
            )
        else:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "スキップ対象なし",
                    "現在再生中の音声はありません。",
                ),
                ephemeral=True,
            )

    @app_commands.command(
        name="clear",
        description="待機中の読み上げキューをすべて削除して再生を停止します",
    )
    @app_commands.guild_only()
    async def clear(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        session = self.bot.voice_manager.get_session(interaction.guild.id)
        if session is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "未接続",
                    "現在ボイスチャンネルに接続していません。",
                ),
                ephemeral=True,
            )
            return

        cleared = session.clear_queue(stop_current=True)
        await interaction.response.send_message(
            embed=build_embed(
                f"{emojis.clear} キューをクリアしました",
                f"{cleared} 件削除",
                color=COLOR_PRIMARY,
            )
        )

    # ------------------------------------------------------------------
    # Voice selection commands
    # ------------------------------------------------------------------

    @app_commands.command(
        name="voice",
        description="あなた個人の読み上げ音声・速度・高さを設定します",
    )
    @app_commands.guild_only()
    @app_commands.describe(
        voice="使用する音声（例: [Edge] ななみ、[VV] ずんだもん、[GCP] あかり）",
        speed="読み上げ速度 (0.5 〜 2.0)",
        pitch="声の高さ (-1.0 〜 1.0)",
        reset="個人設定をリセットしてサーバー設定に戻す",
    )
    @app_commands.autocomplete(voice=_voice_autocomplete)
    async def voice(
        self,
        interaction: discord.Interaction,
        voice: str | None = None,
        speed: app_commands.Range[float, 0.5, 2.0] | None = None,
        pitch: app_commands.Range[float, -1.0, 1.0] | None = None,
        reset: bool = False,
    ) -> None:
        if interaction.guild is None:
            return

        guild_id = interaction.guild.id
        user_id = interaction.user.id
        emojis = get_ui_emojis(self.bot)
        voice_emojis = get_voice_emojis(self.bot)

        if reset:
            self.bot.storage.reset_user_settings(guild_id, user_id)
            effective = self.bot.storage.resolve_voice_config(
                guild_id, user_id, self.bot.tts_registry
            )
            voice_name = await self.bot.tts_registry.get_voice_display_name(
                effective.engine_id, effective.voice_id
            )
            await interaction.response.send_message(
                embed=build_voice_settings_embed(
                    voice_name,
                    effective.speed,
                    effective.pitch,
                    title=f"{emojis.reset} 個人設定をリセットしました",
                    is_custom=False,
                    emojis=emojis,
                    engine_id=effective.engine_id,
                    voice_id=effective.voice_id,
                    voice_emojis=voice_emojis,
                    user=interaction.user,
                ),
                view=VoiceSettingsView(self.bot),
                ephemeral=False,
            )
            return

        if voice is None and speed is None and pitch is None:
            effective = self.bot.storage.resolve_voice_config(
                guild_id, user_id, self.bot.tts_registry
            )
            voice_name = await self.bot.tts_registry.get_voice_display_name(
                effective.engine_id, effective.voice_id
            )
            has_override = self.bot.storage.get_user_settings(guild_id, user_id) is not None
            await interaction.response.send_message(
                embed=build_voice_settings_embed(
                    voice_name,
                    effective.speed,
                    effective.pitch,
                    is_custom=has_override,
                    emojis=emojis,
                    engine_id=effective.engine_id,
                    voice_id=effective.voice_id,
                    voice_emojis=voice_emojis,
                ),
                view=VoiceSettingsView(self.bot),
                ephemeral=True,
            )
            return

        kwargs: dict[str, object] = {}
        if voice is not None:
            await interaction.response.defer(ephemeral=False, thinking=True)
            try:
                resolved = await self.bot.tts_registry.find_voice(voice)
            except TTSError as exc:
                await interaction.followup.send(
                    embed=build_error_embed("音声リストの取得に失敗しました", str(exc)),
                    ephemeral=True,
                )
                return

            if resolved is None:
                await interaction.followup.send(
                    embed=build_warning_embed(
                        "音声が見つかりません",
                        f"音声 `{voice}` は見つかりませんでした。\n"
                        "`/voices` で利用可能な音声を確認してください。",
                    ),
                    ephemeral=True,
                )
                return

            resolved_engine, resolved_voice = resolved
            kwargs["engine_id"] = resolved_engine.engine_id
            kwargs["voice_id"] = resolved_voice.voice_id

        if speed is not None:
            kwargs["speed"] = float(speed)
        if pitch is not None:
            kwargs["pitch"] = float(pitch)

        self.bot.storage.update_user_settings(guild_id, user_id, **kwargs)
        effective = self.bot.storage.resolve_voice_config(
            guild_id, user_id, self.bot.tts_registry
        )
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            effective.engine_id, effective.voice_id
        )
        embed = build_voice_settings_embed(
            voice_name,
            effective.speed,
            effective.pitch,
            title=f"{emojis.voice} 読み上げ設定を更新しました",
            is_custom=True,
            emojis=emojis,
            engine_id=effective.engine_id,
            voice_id=effective.voice_id,
            voice_emojis=voice_emojis,
            user=interaction.user,
        )
        view = VoiceSettingsView(self.bot)
        if interaction.response.is_done():
            await interaction.followup.send(embed=embed, view=view, ephemeral=False)
        else:
            await interaction.response.send_message(embed=embed, view=view, ephemeral=False)

    @app_commands.command(
        name="voices",
        description="利用可能な読み上げ音声の一覧を表示します",
    )
    async def voices(self, interaction: discord.Interaction) -> None:
        emojis = get_ui_emojis(self.bot)
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            voice_list = await self.bot.tts_registry.list_all_voices()
        except TTSError as exc:
            await interaction.followup.send(
                embed=build_error_embed("音声一覧の取得に失敗しました", str(exc)),
                ephemeral=True,
            )
            return

        if not voice_list:
            await interaction.followup.send(
                embed=build_warning_embed(
                    "利用可能な音声がありません",
                    "利用可能な音声が見つかりませんでした。",
                ),
                ephemeral=True,
            )
            return

        await interaction.followup.send(
            embed=build_voices_embed(
                voice_list,
                emojis=emojis,
                voice_emojis=get_voice_emojis(self.bot),
            ),
            view=VoiceListView(self.bot),
            ephemeral=True,
        )

    # ------------------------------------------------------------------
    # Guild settings command group
    # ------------------------------------------------------------------

    @settings_group.command(name="show", description="現在のサーバー読み上げ設定を表示します")
    async def settings_show(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        emojis = get_ui_emojis(self.bot)
        s = self.bot.storage.get_guild_settings(interaction.guild.id)
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            s.default_engine, s.default_voice
        )
        auto_join_count = len(self.bot.storage.list_auto_join_rules(interaction.guild.id))
        await interaction.response.send_message(
            embed=build_guild_settings_embed(
                s,
                voice_name,
                auto_join_count,
                emojis=emojis,
                voice_emojis=get_voice_emojis(self.bot),
            ),
            ephemeral=True,
        )

    @settings_group.command(
        name="set",
        description="サーバー全体のデフォルト読み上げ設定を変更します",
    )
    @app_commands.describe(
        voice="デフォルト音声（例: [Edge] ななみ、[VV] ずんだもん、[GCP] あかり）",
        speed="読み上げ速度 (0.5 〜 2.0)",
        pitch="声の高さ (-1.0 〜 1.0)",
        volume="再生音量 (0.0 〜 2.0)",
        read_username="メッセージ先頭に投稿者名を読み上げるか",
        read_join_leave="ボイスチャンネルへの入退出を読み上げるか",
        max_length="1メッセージの最大読み上げ文字数 (10 〜 500)",
        summarize_urls="メッセージ内のリンク先を要約して読み上げるか",
    )
    @app_commands.autocomplete(voice=_voice_autocomplete)
    async def settings_set(
        self,
        interaction: discord.Interaction,
        voice: str | None = None,
        speed: app_commands.Range[float, 0.5, 2.0] | None = None,
        pitch: app_commands.Range[float, -1.0, 1.0] | None = None,
        volume: app_commands.Range[float, 0.0, 2.0] | None = None,
        read_username: bool | None = None,
        read_join_leave: bool | None = None,
        max_length: app_commands.Range[int, 10, 500] | None = None,
        summarize_urls: bool | None = None,
    ) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        updates: dict[str, object] = {}
        if voice is not None:
            await interaction.response.defer(ephemeral=True, thinking=True)
            try:
                resolved = await self.bot.tts_registry.find_voice(voice)
            except TTSError as exc:
                await interaction.followup.send(
                    embed=build_error_embed("音声リストの取得に失敗しました", str(exc)),
                    ephemeral=True,
                )
                return

            if resolved is None:
                await interaction.followup.send(
                    embed=build_warning_embed(
                        "音声が見つかりません",
                        f"音声 `{voice}` は見つかりませんでした。\n"
                        "`/voices` で利用可能な音声を確認してください。",
                    ),
                    ephemeral=True,
                )
                return

            resolved_engine, resolved_voice = resolved
            updates["default_engine"] = resolved_engine.engine_id
            updates["default_voice"] = resolved_voice.voice_id

        if speed is not None:
            updates["speed"] = float(speed)
        if pitch is not None:
            updates["pitch"] = float(pitch)
        if volume is not None:
            updates["volume"] = float(volume)
        if read_username is not None:
            updates["read_username"] = read_username
        if read_join_leave is not None:
            updates["read_join_leave"] = read_join_leave
        if max_length is not None:
            updates["max_length"] = int(max_length)
        if summarize_urls is not None:
            updates["summarize_urls"] = summarize_urls

        if not updates:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "項目未指定",
                    "変更する項目を1つ以上指定してください。",
                ),
                ephemeral=True,
            )
            return

        updated = self.bot.storage.update_guild_settings(interaction.guild.id, **updates)
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            updated.default_engine, updated.default_voice
        )
        auto_join_count = len(self.bot.storage.list_auto_join_rules(interaction.guild.id))
        embed = build_guild_settings_embed(
            updated,
            voice_name,
            auto_join_count,
            title=f"{emojis.settings} サーバー設定を更新しました",
            emojis=emojis,
            voice_emojis=get_voice_emojis(self.bot),
        )
        if interaction.response.is_done():
            await interaction.followup.send(embed=embed, ephemeral=True)
        else:
            await interaction.response.send_message(embed=embed, ephemeral=True)

    @settings_group.command(name="reset", description="サーバー設定を初期値に戻します")
    async def settings_reset(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        emojis = get_ui_emojis(self.bot)
        reset_settings = self.bot.storage.reset_guild_settings(interaction.guild.id)
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            reset_settings.default_engine, reset_settings.default_voice
        )
        auto_join_count = len(self.bot.storage.list_auto_join_rules(interaction.guild.id))
        await interaction.response.send_message(
            embed=build_guild_settings_embed(
                reset_settings,
                voice_name,
                auto_join_count,
                title=f"{emojis.reset} サーバー設定をリセットしました",
                emojis=emojis,
                voice_emojis=get_voice_emojis(self.bot),
            ),
            ephemeral=True,
        )

    # ------------------------------------------------------------------
    # Dictionary command group
    # ------------------------------------------------------------------

    @dict_group.command(name="add", description="単語の読み方を辞書に登録・更新します")
    @app_commands.describe(word="置換元の単語", reading="読み上げさせる文字列")
    async def dict_add(
        self,
        interaction: discord.Interaction,
        word: str,
        reading: str,
    ) -> None:
        if interaction.guild is None:
            return
        emojis = get_ui_emojis(self.bot)
        clean_word = word.strip()
        if not clean_word:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "入力エラー",
                    "単語を空にすることはできません。",
                ),
                ephemeral=True,
            )
            return
        self.bot.storage.set_dictionary_entry(interaction.guild.id, clean_word, reading)
        await interaction.response.send_message(
            embed=build_embed(
                f"{emojis.dictionary} 辞書に登録しました",
                f"`{clean_word}` → `{reading}`",
                color=COLOR_PRIMARY,
            )
        )

    @dict_group.command(name="remove", description="辞書から単語を削除します")
    @app_commands.describe(word="削除する単語")
    async def dict_remove(self, interaction: discord.Interaction, word: str) -> None:
        if interaction.guild is None:
            return
        emojis = get_ui_emojis(self.bot)
        clean_word = word.strip()
        removed = self.bot.storage.remove_dictionary_entry(interaction.guild.id, word)
        if removed:
            await interaction.response.send_message(
                embed=build_embed(
                    f"{emojis.dictionary} 辞書から削除しました",
                    f"`{clean_word}`",
                    color=COLOR_PRIMARY,
                )
            )
        else:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "未登録",
                    f"`{clean_word}` は辞書に登録されていません。",
                ),
                ephemeral=True,
            )

    @dict_group.command(name="list", description="登録されている辞書の一覧を表示します")
    async def dict_list(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        emojis = get_ui_emojis(self.bot)
        entries = self.bot.storage.get_dictionary(interaction.guild.id)
        if not entries:
            await interaction.response.send_message(
                embed=build_embed(
                    f"{emojis.dictionary} 辞書",
                    "登録なし",
                    color=COLOR_NEUTRAL,
                ),
                ephemeral=True,
            )
            return

        await interaction.response.send_message(
            embed=build_dictionary_list_embed(entries, emojis=emojis),
            ephemeral=True,
        )

    # ------------------------------------------------------------------
    # Auto-join command group
    # ------------------------------------------------------------------

    @autojoin_group.command(
        name="add",
        description="誰かが参加したときに自動参加するボイスチャンネルを設定します",
    )
    @app_commands.describe(
        voice_channel="対象のボイスチャンネル（未指定時は現在参加中のVC）",
        text_channel="読み上げ対象のテキストチャンネル（未指定時はこのチャンネル）",
    )
    async def autojoin_add(
        self,
        interaction: discord.Interaction,
        voice_channel: discord.VoiceChannel | discord.StageChannel | None = None,
        text_channel: discord.TextChannel | discord.VoiceChannel | None = None,
    ) -> None:
        if interaction.guild is None or interaction.channel is None:
            return

        emojis = get_ui_emojis(self.bot)
        target_vc = voice_channel
        if target_vc is None:
            member = interaction.guild.get_member(interaction.user.id)
            voice_state = member.voice if member else None
            target_vc = voice_state.channel if voice_state else None

        if target_vc is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "チャンネル未指定",
                    "ボイスチャンネルに参加するか、`voice_channel` を指定して実行してください。",
                ),
                ephemeral=True,
            )
            return

        target_text = text_channel or interaction.channel
        self.bot.storage.set_auto_join_rule(
            interaction.guild.id,
            target_vc.id,
            target_text.id,
        )
        await interaction.response.send_message(
            embed=build_embed(
                f"{emojis.autojoin} 自動参加を設定しました",
                f"{target_vc.mention} → {target_text.mention}",
                color=COLOR_PRIMARY,
            )
        )

    @autojoin_group.command(
        name="remove",
        description="指定したボイスチャンネルの自動参加設定を解除します",
    )
    @app_commands.describe(
        voice_channel="解除するボイスチャンネル（未指定時は現在参加中のVC）",
    )
    async def autojoin_remove(
        self,
        interaction: discord.Interaction,
        voice_channel: discord.VoiceChannel | discord.StageChannel | None = None,
    ) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        target_vc = voice_channel
        if target_vc is None:
            member = interaction.guild.get_member(interaction.user.id)
            voice_state = member.voice if member else None
            target_vc = voice_state.channel if voice_state else None

        if target_vc is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "チャンネル未指定",
                    "`voice_channel` を指定するか、ボイスチャンネルに参加した状態で"
                    "実行してください。\n全削除する場合は `/autojoin clear` を使用してください。",
                ),
                ephemeral=True,
            )
            return

        removed = self.bot.storage.remove_auto_join_rule(interaction.guild.id, target_vc.id)
        if removed:
            await interaction.response.send_message(
                embed=build_embed(
                    f"{emojis.autojoin} 自動参加を解除しました",
                    f"{target_vc.mention}",
                    color=COLOR_PRIMARY,
                )
            )
        else:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "未登録",
                    f"{target_vc.mention} には自動参加設定が登録されていません。",
                ),
                ephemeral=True,
            )

    @autojoin_group.command(
        name="list",
        description="自動参加が設定されているボイスチャンネル一覧を表示します",
    )
    async def autojoin_list(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        rules = self.bot.storage.list_auto_join_rules(interaction.guild.id)
        if not rules:
            await interaction.response.send_message(
                embed=build_embed(
                    f"{emojis.autojoin} 自動参加",
                    "登録なし",
                    color=COLOR_NEUTRAL,
                ),
                ephemeral=True,
            )
            return

        await interaction.response.send_message(
            embed=build_autojoin_list_embed(rules, emojis=emojis),
            ephemeral=True,
        )

    @autojoin_group.command(
        name="clear",
        description="このサーバーの自動参加設定をすべて削除します",
    )
    async def autojoin_clear(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return

        emojis = get_ui_emojis(self.bot)
        deleted = self.bot.storage.clear_auto_join_rules(interaction.guild.id)
        if deleted == 0:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "設定なし",
                    "自動参加設定は登録されていません。",
                ),
                ephemeral=True,
            )
            return

        await interaction.response.send_message(
            embed=build_embed(
                f"{emojis.clear} 自動参加をすべて削除しました",
                f"{deleted} 件",
                color=COLOR_PRIMARY,
            )
        )

    # ------------------------------------------------------------------
    # Event listeners
    # ------------------------------------------------------------------

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return

        session = self.bot.voice_manager.get_session(message.guild.id)
        if session is None or session.text_channel_id != message.channel.id:
            return

        guild_settings = self.bot.storage.get_guild_settings(message.guild.id)
        dictionary = self.bot.storage.get_dictionary(message.guild.id)

        raw_text = message.clean_content
        if (
            self.bot.config.skip_prefix
            and raw_text.lstrip().startswith(self.bot.config.skip_prefix)
        ):
            return

        spoken = sanitize_text(
            raw_text,
            max_length=guild_settings.max_length,
            dictionary=dictionary,
            skip_prefix=self.bot.config.skip_prefix,
        )

        if not spoken:
            if message.attachments:
                spoken = "添付ファイル"
            elif message.stickers:
                spoken = message.stickers[0].name
            else:
                return

        is_reply = _is_reply_message(message)
        author_display = message.author.display_name
        spoken = _format_spoken_message(
            spoken,
            is_reply=is_reply,
            read_username=guild_settings.read_username,
            display_name=author_display,
        )

        text_resolver: Callable[[], Awaitable[str]] | None = None
        summarizer = getattr(self.bot, "link_summarizer", None)
        if guild_settings.summarize_urls and summarizer is not None:
            urls = extract_urls(raw_text)
            if urls:
                first_url = urls[0]
                fallback_spoken = spoken
                max_len = guild_settings.max_length
                skip_prefix = self.bot.config.skip_prefix
                read_username = guild_settings.read_username

                async def _resolve_text() -> str:
                    summary = await summarizer.summarize_url(first_url)
                    if not summary:
                        return fallback_spoken
                    resolved = sanitize_text(
                        raw_text,
                        max_length=max_len,
                        dictionary=dictionary,
                        skip_prefix=skip_prefix,
                        url_replacements={first_url: summary},
                    )
                    if not resolved:
                        return fallback_spoken
                    return _format_spoken_message(
                        resolved,
                        is_reply=is_reply,
                        read_username=read_username,
                        display_name=author_display,
                    )

                text_resolver = _resolve_text

        voice_cfg = self.bot.storage.resolve_voice_config(
            message.guild.id,
            message.author.id,
            self.bot.tts_registry,
        )
        loading_emoji = getattr(self.bot, "loading_emoji", None)
        bot_user = getattr(self.bot, "user", None)
        reaction_handle: ReactionHandle | None = None
        if loading_emoji is not None and bot_user is not None:
            reaction_handle = ReactionHandle(
                message=message,
                emoji=loading_emoji,
                bot_user=bot_user,
                on_emoji_invalid=getattr(self.bot, "fallback_loading_emoji", None),
            )

        message_id = message.id

        def _on_finish() -> None:
            self._active_messages.pop(message_id, None)
            if reaction_handle is not None:
                reaction_handle.finish()

        enqueued = session.enqueue(
            QueueItem(
                text=spoken,
                engine_id=voice_cfg.engine_id,
                voice_id=voice_cfg.voice_id,
                speed=voice_cfg.speed,
                pitch=voice_cfg.pitch,
                volume=voice_cfg.volume,
                message_id=message_id,
                on_finish=_on_finish,
                text_resolver=text_resolver,
            )
        )
        if enqueued:
            self._active_messages[message_id] = _ActiveMessageEntry(
                guild_id=message.guild.id,
                author_id=message.author.id,
                reaction_handle=reaction_handle,
            )
            if reaction_handle is not None:
                reaction_handle.start()
        else:
            logger.warning("TTS queue is full in guild %s; dropped message.", message.guild.id)

    @commands.Cog.listener()
    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if self.bot.user is None:
            return

        guild = member.guild
        if member.id == self.bot.user.id:
            if after.channel is None:
                await self.bot.voice_manager.cleanup_session(guild.id)
            elif not getattr(after, "self_deaf", True) and hasattr(guild, "change_voice_state"):
                with contextlib.suppress(Exception):
                    await guild.change_voice_state(channel=after.channel, self_deaf=True)
            return

        if member.bot:
            return

        session = self.bot.voice_manager.get_session(guild.id)
        if session is None:
            if after.channel is None or before.channel == after.channel:
                return

            rule = self.bot.storage.get_auto_join_rule(guild.id, after.channel.id)
            if rule is None:
                return

            async with self._get_auto_join_lock(guild.id):
                if self.auto_join_delay > 0:
                    await asyncio.sleep(self.auto_join_delay)

                if self.bot.voice_manager.get_session(guild.id) is not None:
                    return
                if sum(1 for m in after.channel.members if not m.bot) == 0:
                    return

                target_text_channel = guild.get_channel(rule.text_channel_id)
                text_channel_id = (
                    target_text_channel.id
                    if target_text_channel is not None
                    else after.channel.id
                )

                try:
                    session = await self.bot.voice_manager.connect(
                        after.channel,
                        text_channel_id,
                    )
                except Exception:
                    logger.exception(
                        "Failed to auto-join voice channel %s in guild %s",
                        after.channel.id,
                        guild.id,
                    )
                    return

                notify_channel = guild.get_channel(text_channel_id)
                if isinstance(notify_channel, discord.abc.Messageable):
                    emojis = get_ui_emojis(self.bot)
                    mention = getattr(notify_channel, "mention", f"<#{text_channel_id}>")
                    with contextlib.suppress(discord.HTTPException):
                        await notify_channel.send(
                            embed=build_join_embed(
                                after.channel.name,
                                mention,
                                auto_joined=True,
                                emojis=emojis,
                                thumbnail_url=self._bot_avatar_url(),
                            ),
                            view=VoiceSessionControlView(self.bot),
                        )

                session.enqueue(self._make_system_queue_item(guild.id, START_ANNOUNCEMENT))
            return

        bot_channel = session.voice_client.channel
        if bot_channel is None:
            return

        human_members = sum(1 for m in bot_channel.members if not m.bot)
        if human_members == 0:
            await self.bot.voice_manager.disconnect(guild.id)
            text_channel = guild.get_channel(session.text_channel_id)
            if isinstance(text_channel, discord.abc.Messageable):
                with contextlib.suppress(discord.HTTPException):
                    await text_channel.send(
                        embed=build_leave_embed(
                            auto_left=True,
                            emojis=get_ui_emojis(self.bot),
                        )
                    )
            return

        guild_settings = self.bot.storage.get_guild_settings(guild.id)
        if not guild_settings.read_join_leave:
            return

        announcement: str | None = None
        if before.channel != bot_channel and after.channel == bot_channel:
            announcement = apply_dictionary(
                f"{member.display_name}さんが参加しました",
                self.bot.storage.get_dictionary(guild.id),
            )
        elif before.channel == bot_channel and after.channel != bot_channel:
            announcement = f"{member.display_name}さんが退出しました"

        if announcement:
            voice_cfg = self.bot.storage.resolve_voice_config(
                guild.id,
                member.id,
                self.bot.tts_registry,
            )
            session.enqueue(
                QueueItem(
                    text=announcement,
                    engine_id=voice_cfg.engine_id,
                    voice_id=voice_cfg.voice_id,
                    speed=voice_cfg.speed,
                    pitch=voice_cfg.pitch,
                    volume=voice_cfg.volume,
                )
            )

    def _cancel_deleted_message(self, message_id: int) -> None:
        entry = self._active_messages.pop(message_id, None)
        if entry is None:
            return
        if entry.reaction_handle is not None:
            entry.reaction_handle.cancel_without_remove()
        session = self.bot.voice_manager.get_session(entry.guild_id)
        if session is not None:
            session.cancel_message(message_id)

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        if self.bot.user is not None and payload.user_id == self.bot.user.id:
            return

        entry = self._active_messages.get(payload.message_id)
        if entry is None or payload.user_id != entry.author_id:
            return
        if entry.reaction_handle is None or not entry.reaction_handle.matches_emoji(payload.emoji):
            return

        self._active_messages.pop(payload.message_id, None)
        entry.reaction_handle.finish(extra_remove_user=discord.Object(id=payload.user_id))
        session = self.bot.voice_manager.get_session(entry.guild_id)
        if session is not None:
            session.cancel_message(payload.message_id)

    @commands.Cog.listener()
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        self._cancel_deleted_message(payload.message_id)

    @commands.Cog.listener()
    async def on_raw_bulk_message_delete(
        self,
        payload: discord.RawBulkMessageDeleteEvent,
    ) -> None:
        for message_id in payload.message_ids:
            self._cancel_deleted_message(message_id)
