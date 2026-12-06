"""Unified Discord Embeds, interactive Views, and Modals for the TTS bot."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discord

from discord_tts.audio.player import QueueItem
from discord_tts.audio.reaction import EmojiLike
from discord_tts.tts.base import TTSError, VoiceInfo

if TYPE_CHECKING:
    from discord_tts.storage.sqlite import AutoJoinRule, GuildSettings

logger = logging.getLogger(__name__)

COLOR_PRIMARY = discord.Color(0x775CFF)
COLOR_NEUTRAL = discord.Color(0x6E6A86)
COLOR_WARNING = discord.Color(0xF5A623)
COLOR_ERROR = discord.Color(0xEF476F)

END_ANNOUNCEMENT = "読み上げを終了します"
DEFAULT_UI_EMOJIS_DIR = "assets/emojis"
DEFAULT_VOICE_EMOJIS_DIR = "assets/voice_emojis"
_UI_EMOJI_EXTS = (".png", ".gif", ".webp")
_VOICE_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")

VOICE_ENGINE_EMOJI_NAMES: dict[str, str] = {
    "edge": "engine_edge",
    "gemini": "engine_gemini",
    "voicevox": "engine_voicevox",
}

_FULLWIDTH_FLOAT_TRANS = str.maketrans("０１２３４５６７８９．。＋－ー−，", "0123456789..+---.")
_MAX_EMBED_FIELD_VALUE = 1024
_MAX_EMBED_DESC = 3600

_UI_EMOJI_ATTRS: dict[str, str] = {
    "tts_voice": "voice",
    "tts_connect": "connect",
    "tts_disconnect": "disconnect",
    "tts_settings": "settings",
    "tts_voices": "voices",
    "tts_skip": "skip",
    "tts_clear": "clear",
    "tts_dict": "dictionary",
    "tts_autojoin": "autojoin",
    "tts_reset": "reset",
}

_GROUP_DISPLAY_NAMES: dict[str, str] = {
    "[VV]": "VOICEVOX ([VV])",
    "[Edge]": "Edge TTS ([Edge])",
    "[GCP]": "Google Cloud ([GCP])",
    "[Gemini]": "Gemini ([Gemini])",
    "[AqTk]": "AquesTalk ([AqTk])",
}


@dataclass(frozen=True, slots=True)
class UIEmojiSet:
    """Resolved UI emojis (custom Application Emojis with Unicode fallbacks)."""

    voice: EmojiLike = "🗣️"
    connect: EmojiLike = "🔊"
    disconnect: EmojiLike = "🔇"
    settings: EmojiLike = "⚙️"
    voices: EmojiLike = "🎙️"
    skip: EmojiLike = "⏭️"
    clear: EmojiLike = "🧹"
    dictionary: EmojiLike = "📖"
    autojoin: EmojiLike = "✨"
    reset: EmojiLike = "🔄"


def resolve_ui_emojis(app_emojis: Sequence[Any]) -> UIEmojiSet:
    """Map Developer Portal Application Emojis (``tts_*``) onto UIEmojiSet fields."""
    by_name: dict[str, Any] = {}
    for emoji in app_emojis:
        name = getattr(emoji, "name", None)
        if isinstance(name, str) and name:
            by_name[name.lower()] = emoji

    overrides: dict[str, EmojiLike] = {}
    for portal_name, attr_name in _UI_EMOJI_ATTRS.items():
        if portal_name in by_name:
            overrides[attr_name] = by_name[portal_name]
    return UIEmojiSet(**overrides)


async def _resolve_or_upload_emojis(
    bot: Any,
    app_emojis: Sequence[Any],
    mapping: Mapping[str, str],
    *,
    emoji_dir: str | Path,
    auto_upload: bool,
) -> dict[str, EmojiLike]:
    """Match ``portal_name -> key`` from ``app_emojis`` and upload missing assets."""
    by_name: dict[str, Any] = {}
    for emoji in app_emojis:
        name = getattr(emoji, "name", None)
        if isinstance(name, str) and name:
            by_name[name.lower()] = emoji

    base_dir = Path(emoji_dir) if emoji_dir else None
    resolved: dict[str, EmojiLike] = {}
    for portal_name, target_key in mapping.items():
        if portal_name in by_name:
            resolved[target_key] = by_name[portal_name]
            continue

        if not auto_upload or base_dir is None:
            continue

        asset_path: Path | None = None
        for ext in _UI_EMOJI_EXTS:
            candidate = base_dir / f"{portal_name}{ext}"
            if candidate.is_file():
                asset_path = candidate
                break

        if asset_path is None:
            continue

        try:
            data = asset_path.read_bytes()
            created = await bot.create_application_emoji(name=portal_name, image=data)
            resolved[target_key] = created
            logger.info(
                "Uploaded application emoji %s (id=%s) from %s",
                created.name,
                created.id,
                asset_path,
            )
        except Exception as exc:
            logger.warning(
                "Failed to upload application emoji %s from %s: %s",
                portal_name,
                asset_path,
                exc,
            )
    return resolved


async def sync_ui_emojis(
    bot: Any,
    app_emojis: Sequence[Any],
    *,
    emoji_dir: str | Path = DEFAULT_UI_EMOJIS_DIR,
    auto_upload: bool = True,
) -> UIEmojiSet:
    """Resolve UI emojis and auto-upload missing ``tts_*`` PNG/GIF assets when enabled."""
    overrides = await _resolve_or_upload_emojis(
        bot,
        app_emojis,
        _UI_EMOJI_ATTRS,
        emoji_dir=emoji_dir,
        auto_upload=auto_upload,
    )
    return UIEmojiSet(**overrides)


@dataclass(frozen=True, slots=True)
class VoiceEmojiSet:
    """Resolved engine and per-character voice emojis."""

    by_engine: Mapping[str, EmojiLike] = field(default_factory=dict)
    by_voice: Mapping[str, EmojiLike] = field(default_factory=dict)

    def get(self, engine_id: str, voice_id: str = "") -> EmojiLike | None:
        """Return character emoji if registered, else engine emoji, else None."""
        if engine_id and voice_id:
            voice_emoji = self.by_voice.get(f"{engine_id}:{voice_id}")
            if voice_emoji is not None:
                return voice_emoji
        return self.by_engine.get(engine_id) if engine_id else None


def strip_engine_prefix(name: str) -> str:
    """Remove leading ``[Engine] `` prefix from a voice display name."""
    return _VOICE_PREFIX_RE.sub("", name).strip()


def format_voice_with_emoji(
    voice_name: str,
    *,
    engine_id: str = "",
    voice_id: str = "",
    voice_emojis: VoiceEmojiSet | None = None,
) -> str:
    """Format a voice name with custom emoji when available, else backticked label."""
    if voice_emojis is not None:
        emoji = voice_emojis.get(engine_id, voice_id)
        if emoji is not None:
            return f"{emoji} `{strip_engine_prefix(voice_name)}`"
    return f"`{voice_name}`"


async def sync_voice_emojis(
    bot: Any,
    app_emojis: Sequence[Any],
    *,
    emoji_dir: str | Path = DEFAULT_VOICE_EMOJIS_DIR,
    auto_upload: bool = True,
) -> VoiceEmojiSet:
    """Resolve voice engine emojis and auto-upload missing ``engine_*`` assets."""
    portal_to_engine = {
        portal_name: engine_id for engine_id, portal_name in VOICE_ENGINE_EMOJI_NAMES.items()
    }
    by_engine = await _resolve_or_upload_emojis(
        bot,
        app_emojis,
        portal_to_engine,
        emoji_dir=emoji_dir,
        auto_upload=auto_upload,
    )
    return VoiceEmojiSet(by_engine=by_engine)


def get_voice_emojis(bot: Any) -> VoiceEmojiSet:
    """Return resolved VoiceEmojiSet from ``bot`` or an empty set."""
    emojis = getattr(bot, "voice_emojis", None)
    if isinstance(emojis, VoiceEmojiSet):
        return emojis
    return VoiceEmojiSet()


def get_ui_emojis(bot: Any) -> UIEmojiSet:
    """Return resolved UIEmojiSet from ``bot`` or default Unicode icons."""
    emojis = getattr(bot, "ui_emojis", None)
    if isinstance(emojis, UIEmojiSet):
        return emojis
    return UIEmojiSet()


# ------------------------------------------------------------------
# Embed builders
# ------------------------------------------------------------------


def build_embed(
    title: str,
    description: str | None = None,
    *,
    color: discord.Color = COLOR_PRIMARY,
    footer: str | None = None,
    thumbnail_url: str | None = None,
    fields: Sequence[tuple[str, str, bool]] = (),
) -> discord.Embed:
    """Create a consistently styled Embed with primary accent color."""
    embed = discord.Embed(title=title, description=description, color=color)
    for name, value, inline in fields:
        embed.add_field(name=name, value=value, inline=inline)
    if footer:
        embed.set_footer(text=footer)
    if thumbnail_url:
        embed.set_thumbnail(url=thumbnail_url)
    return embed


def build_warning_embed(title: str, description: str) -> discord.Embed:
    """Create a warning Embed for validation or state issues."""
    return build_embed(f"⚠️ {title}", description, color=COLOR_WARNING)


def build_error_embed(title: str, description: str) -> discord.Embed:
    """Create an error Embed for unexpected failures."""
    return build_embed(f"❌ {title}", description, color=COLOR_ERROR)


def build_join_embed(
    vc_name: str,
    text_channel_mention: str,
    default_voice_name: str | None = None,
    *,
    auto_joined: bool = False,
    emojis: UIEmojiSet | None = None,
    thumbnail_url: str | None = None,
) -> discord.Embed:
    """Create a concise VC join / auto-join announcement Embed."""
    del default_voice_name, auto_joined
    ui = emojis or UIEmojiSet()
    return build_embed(
        title=f"{ui.connect} {vc_name} に接続しました",
        description=f"読み上げ対象: {text_channel_mention}",
        color=COLOR_PRIMARY,
        thumbnail_url=thumbnail_url,
    )


def build_leave_embed(
    *,
    auto_left: bool = False,
    emojis: UIEmojiSet | None = None,
) -> discord.Embed:
    """Create a concise VC disconnect / auto-leave Embed."""
    ui = emojis or UIEmojiSet()
    title = f"{ui.disconnect} 自動退出しました" if auto_left else f"{ui.disconnect} 切断しました"
    return build_embed(title, color=COLOR_NEUTRAL)


def _apply_user_author(embed: discord.Embed, user: Any | None) -> None:
    """Attach the acting user's display name and avatar to ``embed`` when available."""
    if user is None:
        return
    name = getattr(user, "display_name", None) or getattr(user, "name", None)
    if not isinstance(name, str) or not name.strip():
        return
    avatar = getattr(user, "display_avatar", None)
    icon_url = getattr(avatar, "url", None) if avatar is not None else None
    if not isinstance(icon_url, str) or not icon_url:
        icon_url = None
    embed.set_author(name=name.strip(), icon_url=icon_url)


def build_voice_settings_embed(
    voice_name: str,
    speed: float,
    pitch: float,
    *,
    title: str | None = None,
    description: str | None = None,
    is_custom: bool | None = None,
    emojis: UIEmojiSet | None = None,
    engine_id: str = "",
    voice_id: str = "",
    voice_emojis: VoiceEmojiSet | None = None,
    user: Any | None = None,
) -> discord.Embed:
    """Create a compact user voice settings Embed without exposing engine IDs."""
    del is_custom
    ui = emojis or UIEmojiSet()
    resolved_title = title or f"{ui.voice} 読み上げ設定"
    voice_label = format_voice_with_emoji(
        voice_name,
        engine_id=engine_id,
        voice_id=voice_id,
        voice_emojis=voice_emojis,
    )
    resolved_desc = f"{description}\n{voice_label}" if description else voice_label
    embed = build_embed(
        title=resolved_title,
        description=resolved_desc,
        color=COLOR_PRIMARY,
        fields=(
            ("速度", f"`{speed:.2f}`", True),
            ("高さ", f"`{pitch:+.2f}`", True),
        ),
    )
    _apply_user_author(embed, user)
    return embed


def _extract_voice_group_label(name: str) -> str:
    if name.startswith("[") and "]" in name:
        prefix = name[: name.index("]") + 1]
        return _GROUP_DISPLAY_NAMES.get(prefix, prefix)
    return "その他"


def build_voices_embed(
    voices: Sequence[VoiceInfo],
    *,
    emojis: UIEmojiSet | None = None,
    voice_emojis: VoiceEmojiSet | None = None,
) -> discord.Embed:
    """Create a grouped voice catalog Embed staying under Discord limits."""
    ui = emojis or UIEmojiSet()
    grouped: dict[str, list[str]] = {}
    for voice in voices:
        group = _extract_voice_group_label(voice.name)
        gender_part = f" ({voice.gender})" if voice.gender else ""
        formatted_name = format_voice_with_emoji(
            voice.name,
            engine_id=voice.engine_id,
            voice_id=voice.voice_id,
            voice_emojis=voice_emojis,
        )
        grouped.setdefault(group, []).append(f"{formatted_name}{gender_part}")

    embed = build_embed(
        title=f"{ui.voices} 音声一覧",
        color=COLOR_PRIMARY,
        footer=f"全 {len(voices)} 種類",
    )

    total_chars = len(embed.title or "")
    for group_name, entries in grouped.items():
        if len(embed.fields) >= 24 or total_chars >= 5200:
            break
        lines: list[str] = []
        used = 0
        for entry in entries:
            added = len(entry) + (1 if lines else 0)
            if used + added > _MAX_EMBED_FIELD_VALUE - 40:
                lines.append("...ほか")
                break
            lines.append(entry)
            used += added
        value = "\n".join(lines)
        total_chars += len(group_name) + len(value)
        embed.add_field(name=group_name, value=value, inline=False)

    return embed


def build_guild_settings_embed(
    settings: GuildSettings,
    voice_name: str,
    auto_join_count: int,
    *,
    title: str | None = None,
    description: str | None = None,
    emojis: UIEmojiSet | None = None,
    voice_emojis: VoiceEmojiSet | None = None,
) -> discord.Embed:
    """Create a compact guild default TTS settings Embed."""
    ui = emojis or UIEmojiSet()
    resolved_title = title or f"{ui.settings} サーバー設定"
    voice_label = format_voice_with_emoji(
        voice_name,
        engine_id=settings.default_engine,
        voice_id=settings.default_voice,
        voice_emojis=voice_emojis,
    )
    resolved_desc = f"{description}\n{voice_label}" if description else voice_label
    return build_embed(
        title=resolved_title,
        description=resolved_desc,
        color=COLOR_PRIMARY,
        fields=(
            ("速度", f"`{settings.speed:.2f}`", True),
            ("高さ", f"`{settings.pitch:+.2f}`", True),
            ("音量", f"`{settings.volume:.2f}`", True),
            ("名前読み上げ", f"`{'ON' if settings.read_username else 'OFF'}`", True),
            ("入退出通知", f"`{'ON' if settings.read_join_leave else 'OFF'}`", True),
            ("最大文字数", f"`{settings.max_length}`", True),
            ("リンク要約", f"`{'ON' if settings.summarize_urls else 'OFF'}`", True),
            ("自動参加", f"`{auto_join_count} 件`", True),
        ),
    )


def build_dictionary_list_embed(
    entries: Mapping[str, str],
    *,
    emojis: UIEmojiSet | None = None,
) -> discord.Embed:
    """Create an Embed listing registered server dictionary entries."""
    ui = emojis or UIEmojiSet()
    lines: list[str] = []
    total_len = 0
    shown = 0
    for word, reading in entries.items():
        line = f"• `{word}` → `{reading}`"
        if total_len + len(line) + 1 > _MAX_EMBED_DESC:
            break
        lines.append(line)
        total_len += len(line) + 1
        shown += 1

    footer = f"{shown} / {len(entries)} 件" if shown < len(entries) else f"全 {len(entries)} 件"
    return build_embed(
        title=f"{ui.dictionary} 辞書",
        description="\n".join(lines),
        color=COLOR_PRIMARY,
        footer=footer,
    )


def build_autojoin_list_embed(
    rules: Sequence[AutoJoinRule],
    *,
    emojis: UIEmojiSet | None = None,
) -> discord.Embed:
    """Create an Embed listing configured VC -> text channel auto-join rules."""
    ui = emojis or UIEmojiSet()
    lines: list[str] = []
    total_len = 0
    shown = 0
    for rule in rules:
        line = f"• <#{rule.voice_channel_id}> → <#{rule.text_channel_id}>"
        if total_len + len(line) + 1 > _MAX_EMBED_DESC:
            break
        lines.append(line)
        total_len += len(line) + 1
        shown += 1

    footer = f"{shown} / {len(rules)} 件" if shown < len(rules) else f"全 {len(rules)} 件"
    return build_embed(
        title=f"{ui.autojoin} 自動参加",
        description="\n".join(lines),
        color=COLOR_PRIMARY,
        footer=footer,
    )


# ------------------------------------------------------------------
# Input helpers & interactive Modal / Views
# ------------------------------------------------------------------


def parse_float_input(
    raw: str,
    *,
    min_value: float,
    max_value: float,
    label: str,
) -> float:
    """Parse a possibly full-width numeric input and validate bounds."""
    normalized = raw.translate(_FULLWIDTH_FLOAT_TRANS).strip()
    if not normalized:
        raise ValueError(f"{label} を入力してください。")
    try:
        value = float(normalized)
    except ValueError as exc:
        raise ValueError(f"{label} は数値で入力してください（入力値: `{raw.strip()}`）。") from exc

    if math.isnan(value) or math.isinf(value) or not (min_value <= value <= max_value):
        raise ValueError(
            f"{label} は `{min_value:g}` 〜 `{max_value:g}` の範囲で入力してください。"
        )
    return value


_SELECT_ENGINE_LABELS: tuple[tuple[str, str], ...] = (
    ("voicevox", "VOICEVOX"),
    ("gemini", "Gemini"),
    ("edge", "Edge"),
    ("google_cloud", "GCP"),
    ("aquestalk", "AquesTalk"),
)


def _format_select_group_label(prefix: str, items: Sequence[VoiceInfo]) -> str:
    present = {v.engine_id for v in items}
    names = [label for engine_id, label in _SELECT_ENGINE_LABELS if engine_id in present]
    if not names:
        return prefix
    return f"{prefix} ({' / '.join(names)})"


def build_voice_select_groups(voices: Sequence[VoiceInfo]) -> list[tuple[str, list[VoiceInfo]]]:
    """Split available voices into up to 3 Select groups of <= 25 options each."""
    if len(voices) <= 25:
        return [("キャラクター / 音声", list(voices))] if voices else []

    primary_engines = {"voicevox", "gemini", "edge"}
    primary = [v for v in voices if v.engine_id in primary_engines]
    secondary = [v for v in voices if v.engine_id not in primary_engines]

    groups: list[tuple[str, list[VoiceInfo]]] = []
    for prefix, items in (
        ("キャラクター音声", primary),
        ("ナチュラル・その他音声", secondary),
    ):
        base_label = _format_select_group_label(prefix, items)
        for chunk_idx, start in enumerate(range(0, len(items), 25), start=1):
            label = base_label if chunk_idx == 1 else f"{base_label} ({chunk_idx})"
            groups.append((label[:45], items[start : start + 25]))
            if len(groups) >= 3:
                return groups
    return groups


class VoiceSettingsModal(discord.ui.Modal, title="読み上げ音声の設定"):
    """Modal allowing intuitive selection of character voice, speed, and pitch."""

    def __init__(
        self,
        *,
        bot: Any,
        guild_id: int,
        user_id: int,
        voices: Sequence[VoiceInfo],
        current_engine_id: str,
        current_voice_id: str,
        current_speed: float,
        current_pitch: float,
    ) -> None:
        super().__init__(timeout=300.0)
        self.bot = bot
        self.guild_id = guild_id
        self.user_id = user_id
        self._original_key = f"{current_engine_id}:{current_voice_id}"
        self._voice_selects: list[discord.ui.Select[Any]] = []
        voice_emojis = get_voice_emojis(bot)

        for idx, (group_label, group_voices) in enumerate(build_voice_select_groups(voices)):
            options: list[discord.SelectOption] = []
            for voice in group_voices[:25]:
                option_key = f"{voice.engine_id}:{voice.voice_id}"[:100]
                voice_emoji = voice_emojis.get(voice.engine_id, voice.voice_id)
                option_label = (
                    strip_engine_prefix(voice.name) if voice_emoji is not None else voice.name
                )
                options.append(
                    discord.SelectOption(
                        label=option_label[:100],
                        value=option_key,
                        description=voice.gender[:100] if voice.gender else None,
                        emoji=voice_emoji,
                        default=(option_key == self._original_key),
                    )
                )
            select: discord.ui.Select[Any] = discord.ui.Select(
                custom_id=f"tts:modal:voice:{idx}",
                placeholder="変更したい音声を選択...",
                options=options,
                required=False,
            )
            self._voice_selects.append(select)
            self.add_item(
                discord.ui.Label(
                    text=group_label[:45],
                    component=select,
                )
            )

        self.speed_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
            custom_id="tts:modal:speed",
            default=f"{current_speed:.2f}",
            placeholder="1.00",
            max_length=6,
            required=True,
        )
        self.add_item(
            discord.ui.Label(
                text="読み上げ速度 (0.5 〜 2.0)",
                component=self.speed_input,
            )
        )

        self.pitch_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
            custom_id="tts:modal:pitch",
            default=f"{current_pitch:+.2f}",
            placeholder="0.00",
            max_length=6,
            required=True,
        )
        self.add_item(
            discord.ui.Label(
                text="声の高さ (-1.0 〜 1.0)",
                component=self.pitch_input,
            )
        )

    async def on_submit(self, interaction: discord.Interaction) -> None:
        emojis = get_ui_emojis(self.bot)
        try:
            speed = parse_float_input(
                self.speed_input.value,
                min_value=0.5,
                max_value=2.0,
                label="読み上げ速度",
            )
            pitch = parse_float_input(
                self.pitch_input.value,
                min_value=-1.0,
                max_value=1.0,
                label="声の高さ",
            )
        except ValueError as exc:
            await interaction.response.send_message(
                embed=build_warning_embed("入力エラー", str(exc)),
                ephemeral=True,
            )
            return

        updates: dict[str, object] = {"speed": speed, "pitch": pitch}
        changed_keys = [
            select.values[0]
            for select in self._voice_selects
            if select.values and select.values[0] != self._original_key
        ]
        if changed_keys:
            selected_key = changed_keys[0]
            try:
                resolved = await self.bot.tts_registry.find_voice(selected_key)
            except TTSError as exc:
                await interaction.response.send_message(
                    embed=build_error_embed("音声リストの取得に失敗しました", str(exc)),
                    ephemeral=True,
                )
                return

            if resolved is None:
                await interaction.response.send_message(
                    embed=build_warning_embed(
                        "音声が見つかりません",
                        "選択された音声は現在利用できません。",
                    ),
                    ephemeral=True,
                )
                return

            resolved_engine, resolved_voice = resolved
            updates["engine_id"] = resolved_engine.engine_id
            updates["voice_id"] = resolved_voice.voice_id

        self.bot.storage.update_user_settings(self.guild_id, self.user_id, **updates)
        effective = self.bot.storage.resolve_voice_config(
            self.guild_id,
            self.user_id,
            self.bot.tts_registry,
        )
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            effective.engine_id,
            effective.voice_id,
        )
        await interaction.response.send_message(
            embed=build_voice_settings_embed(
                voice_name,
                effective.speed,
                effective.pitch,
                title=f"{emojis.voice} 読み上げ設定を更新しました",
                is_custom=True,
                emojis=emojis,
                engine_id=effective.engine_id,
                voice_id=effective.voice_id,
                voice_emojis=get_voice_emojis(self.bot),
                user=interaction.user,
            ),
            view=VoiceSettingsView(self.bot),
            ephemeral=False,
        )


async def open_voice_settings_modal(bot: Any, interaction: discord.Interaction) -> None:
    """Resolve current user voice config + catalog and present VoiceSettingsModal."""
    if interaction.guild is None:
        await interaction.response.send_message(
            embed=build_warning_embed(
                "サーバー内で実行してください",
                "この操作はサーバー内のチャンネルでのみ利用できます。",
            ),
            ephemeral=True,
        )
        return

    try:
        voices = await bot.tts_registry.list_all_voices()
    except TTSError as exc:
        await interaction.response.send_message(
            embed=build_error_embed("音声一覧の取得に失敗しました", str(exc)),
            ephemeral=True,
        )
        return

    if not voices:
        await interaction.response.send_message(
            embed=build_warning_embed(
                "利用可能な音声がありません",
                "現在利用可能な読み上げ音声が見つかりませんでした。",
            ),
            ephemeral=True,
        )
        return

    effective = bot.storage.resolve_voice_config(
        interaction.guild.id,
        interaction.user.id,
        bot.tts_registry,
    )
    modal = VoiceSettingsModal(
        bot=bot,
        guild_id=interaction.guild.id,
        user_id=interaction.user.id,
        voices=voices,
        current_engine_id=effective.engine_id,
        current_voice_id=effective.voice_id,
        current_speed=effective.speed,
        current_pitch=effective.pitch,
    )
    await interaction.response.send_modal(modal)


async def _send_voices_list_ephemeral(bot: Any, interaction: discord.Interaction) -> None:
    emojis = get_ui_emojis(bot)
    try:
        voice_list = await bot.tts_registry.list_all_voices()
    except TTSError as exc:
        await interaction.response.send_message(
            embed=build_error_embed("音声一覧の取得に失敗しました", str(exc)),
            ephemeral=True,
        )
        return

    if not voice_list:
        await interaction.response.send_message(
            embed=build_warning_embed(
                "利用可能な音声がありません",
                "利用可能な音声が見つかりませんでした。",
            ),
            ephemeral=True,
        )
        return

    await interaction.response.send_message(
        embed=build_voices_embed(
            voice_list,
            emojis=emojis,
            voice_emojis=get_voice_emojis(bot),
        ),
        view=VoiceListView(bot),
        ephemeral=True,
    )


class VoiceSettingsView(discord.ui.View):
    """Persistent action buttons attached to /voice responses."""

    def __init__(self, bot: Any) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        emojis = get_ui_emojis(bot)

        open_btn: discord.ui.Button[VoiceSettingsView] = discord.ui.Button(
            label="設定を変更",
            style=discord.ButtonStyle.primary,
            custom_id="tts:voice:open_modal",
            emoji=emojis.settings,
        )
        open_btn.callback = self._on_open_modal
        self.add_item(open_btn)

        list_btn: discord.ui.Button[VoiceSettingsView] = discord.ui.Button(
            label="音声一覧",
            style=discord.ButtonStyle.secondary,
            custom_id="tts:voice:list",
            emoji=emojis.voices,
        )
        list_btn.callback = self._on_list_voices
        self.add_item(list_btn)

        reset_btn: discord.ui.Button[VoiceSettingsView] = discord.ui.Button(
            label="リセット",
            style=discord.ButtonStyle.secondary,
            custom_id="tts:voice:reset",
            emoji=emojis.reset,
        )
        reset_btn.callback = self._on_reset
        self.add_item(reset_btn)

    async def _on_open_modal(self, interaction: discord.Interaction) -> None:
        await open_voice_settings_modal(self.bot, interaction)

    async def _on_list_voices(self, interaction: discord.Interaction) -> None:
        await _send_voices_list_ephemeral(self.bot, interaction)

    async def _on_reset(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                embed=build_warning_embed(
                    "サーバー内で実行してください",
                    "この操作はサーバー内のチャンネルでのみ利用できます。",
                ),
                ephemeral=True,
            )
            return

        emojis = get_ui_emojis(self.bot)
        self.bot.storage.reset_user_settings(interaction.guild.id, interaction.user.id)
        effective = self.bot.storage.resolve_voice_config(
            interaction.guild.id,
            interaction.user.id,
            self.bot.tts_registry,
        )
        voice_name = await self.bot.tts_registry.get_voice_display_name(
            effective.engine_id,
            effective.voice_id,
        )
        embed = build_voice_settings_embed(
            voice_name,
            effective.speed,
            effective.pitch,
            title=f"{emojis.reset} 個人設定をリセットしました",
            is_custom=False,
            emojis=emojis,
            engine_id=effective.engine_id,
            voice_id=effective.voice_id,
            voice_emojis=get_voice_emojis(self.bot),
            user=interaction.user,
        )
        await interaction.response.send_message(
            embed=embed,
            view=VoiceSettingsView(self.bot),
            ephemeral=False,
        )


class VoiceListView(discord.ui.View):
    """Persistent quick-edit button attached to /voices embeds."""

    def __init__(self, bot: Any) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        emojis = get_ui_emojis(bot)

        open_btn: discord.ui.Button[VoiceListView] = discord.ui.Button(
            label="音声設定を変更",
            style=discord.ButtonStyle.primary,
            custom_id="tts:voices:open_modal",
            emoji=emojis.settings,
        )
        open_btn.callback = self._on_open_modal
        self.add_item(open_btn)

    async def _on_open_modal(self, interaction: discord.Interaction) -> None:
        await open_voice_settings_modal(self.bot, interaction)


class VoiceSessionControlView(discord.ui.View):
    """Persistent quick-control buttons attached to VC join & auto-join messages."""

    def __init__(self, bot: Any) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        emojis = get_ui_emojis(bot)

        settings_btn: discord.ui.Button[VoiceSessionControlView] = discord.ui.Button(
            label="音声設定",
            style=discord.ButtonStyle.primary,
            custom_id="tts:panel:voice_settings",
            emoji=emojis.settings,
        )
        settings_btn.callback = self._on_voice_settings
        self.add_item(settings_btn)

        voices_btn: discord.ui.Button[VoiceSessionControlView] = discord.ui.Button(
            label="音声一覧",
            style=discord.ButtonStyle.secondary,
            custom_id="tts:panel:voices",
            emoji=emojis.voices,
        )
        voices_btn.callback = self._on_voices
        self.add_item(voices_btn)

        skip_btn: discord.ui.Button[VoiceSessionControlView] = discord.ui.Button(
            label="スキップ",
            style=discord.ButtonStyle.secondary,
            custom_id="tts:panel:skip",
            emoji=emojis.skip,
        )
        skip_btn.callback = self._on_skip
        self.add_item(skip_btn)

        leave_btn: discord.ui.Button[VoiceSessionControlView] = discord.ui.Button(
            label="退出",
            style=discord.ButtonStyle.danger,
            custom_id="tts:panel:leave",
            emoji=emojis.disconnect,
        )
        leave_btn.callback = self._on_leave
        self.add_item(leave_btn)

    async def _on_voice_settings(self, interaction: discord.Interaction) -> None:
        await open_voice_settings_modal(self.bot, interaction)

    async def _on_voices(self, interaction: discord.Interaction) -> None:
        await _send_voices_list_ephemeral(self.bot, interaction)

    async def _on_skip(self, interaction: discord.Interaction) -> None:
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

    async def _on_leave(self, interaction: discord.Interaction) -> None:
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
        voice_cfg = self.bot.storage.resolve_guild_voice_config(
            interaction.guild.id,
            self.bot.tts_registry,
        )
        await session.play_now_and_wait(
            QueueItem(
                text=END_ANNOUNCEMENT,
                engine_id=voice_cfg.engine_id,
                voice_id=voice_cfg.voice_id,
                speed=voice_cfg.speed,
                pitch=voice_cfg.pitch,
                volume=voice_cfg.volume,
            )
        )
        await self.bot.voice_manager.disconnect(interaction.guild.id)
        await interaction.followup.send(embed=build_leave_embed(auto_left=False, emojis=emojis))
