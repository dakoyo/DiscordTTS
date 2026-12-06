"""Discord bot class, intents setup, and Opus library loader."""

from __future__ import annotations

import logging

import discord
from discord.ext import commands

from discord_tts.audio.player import VoiceManager
from discord_tts.audio.reaction import (
    FALLBACK_LOADING_EMOJI,
    EmojiLike,
    resolve_loading_emoji,
)
from discord_tts.cogs.tts_cog import TTSCog
from discord_tts.config import AppConfig
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.link_summarizer import LinkSummarizer
from discord_tts.tts.registry import TTSRegistry, create_default_registry
from discord_tts.ui import (
    UIEmojiSet,
    VoiceEmojiSet,
    VoiceListView,
    VoiceSessionControlView,
    VoiceSettingsView,
    sync_ui_emojis,
    sync_voice_emojis,
)

logger = logging.getLogger(__name__)

_OPUS_CANDIDATES = (
    "/opt/homebrew/lib/libopus.dylib",
    "/usr/local/lib/libopus.dylib",
    "libopus.so.0",
    "opus",
)


def ensure_opus_loaded() -> bool:
    """Attempt to load libopus if discord.py has not loaded it automatically."""
    if discord.opus.is_loaded():
        return True

    for candidate in _OPUS_CANDIDATES:
        try:
            discord.opus.load_opus(candidate)
            if discord.opus.is_loaded():
                logger.info("Loaded Opus library from %s", candidate)
                return True
        except OSError:
            continue

    logger.warning("Could not load libopus; voice playback may not work.")
    return False


class TTSBot(commands.Bot):
    """Discord bot coordinating voice sessions, TTS engines, and persistent settings."""

    def __init__(
        self,
        config: AppConfig,
        *,
        registry: TTSRegistry | None = None,
        storage: SQLiteStorage | None = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        intents.guilds = True

        super().__init__(command_prefix=commands.when_mentioned, intents=intents)

        self.config = config
        self.storage = storage or SQLiteStorage(
            config.database_path,
            default_engine=config.default_tts_engine,
            default_voice=config.default_edge_voice,
        )
        self.tts_registry = registry or create_default_registry(
            config,
            usage_tracker=self.storage,
        )
        self.voice_manager = VoiceManager(self.tts_registry)
        self.link_summarizer: LinkSummarizer | None = (
            LinkSummarizer(
                groq_api_key=config.groq_api_key,
                groq_model=config.groq_model,
            )
            if config.link_summary_enabled
            else None
        )
        self.loading_emoji: EmojiLike | None = None
        self.ui_emojis: UIEmojiSet = UIEmojiSet()
        self.voice_emojis: VoiceEmojiSet = VoiceEmojiSet()
        self._loading_emoji_spec = config.loading_emoji

    def fallback_loading_emoji(self) -> None:
        """Fallback to the default Unicode loading emoji if the custom one fails."""
        self.loading_emoji = FALLBACK_LOADING_EMOJI

    async def setup_hook(self) -> None:
        try:
            app_emojis = await self.fetch_application_emojis()
        except Exception as exc:
            logger.warning("Failed to fetch application emojis: %s", exc)
            app_emojis = []
        self.ui_emojis = await sync_ui_emojis(
            self,
            app_emojis,
            emoji_dir=self.config.ui_emojis_dir,
            auto_upload=self.config.ui_emojis_auto_upload,
        )
        self.voice_emojis = await sync_voice_emojis(
            self,
            app_emojis,
            emoji_dir=self.config.voice_emojis_dir,
            auto_upload=self.config.ui_emojis_auto_upload,
        )

        self.loading_emoji = await resolve_loading_emoji(
            self,
            self.config.loading_emoji,
            emoji_file=self.config.loading_emoji_file,
        )
        await self.add_cog(TTSCog(self))
        self.add_view(VoiceSettingsView(self))
        self.add_view(VoiceListView(self))
        self.add_view(VoiceSessionControlView(self))

        if self.config.discord_guild_id is not None:
            guild = discord.Object(id=self.config.discord_guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info(
                "Synced %d slash command(s) to guild %s",
                len(synced),
                self.config.discord_guild_id,
            )
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s)", len(synced))

    async def on_ready(self) -> None:
        if (
            self.config.loading_emoji.strip().isdigit()
            and self.loading_emoji == FALLBACK_LOADING_EMOJI
        ):
            guild_emoji = self.get_emoji(int(self.config.loading_emoji.strip()))
            if guild_emoji is not None:
                self.loading_emoji = guild_emoji
        if self.user is not None:
            logger.info("Logged in as %s (id=%s)", self.user, self.user.id)

    async def close(self) -> None:
        await self.voice_manager.disconnect_all()
        if self.link_summarizer is not None:
            await self.link_summarizer.close()
        await self.tts_registry.close_all()
        self.storage.close()
        await super().close()
