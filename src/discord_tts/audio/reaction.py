"""Message loading reaction lifecycle and application emoji resolution."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import discord

logger = logging.getLogger(__name__)

DEFAULT_LOADING_EMOJI_NAME = "tts_loading"
DEFAULT_LOADING_EMOJI_FILE = "assets/tts_loading.gif"
FALLBACK_LOADING_EMOJI = "⏳"

_APP_EMOJI_NAME_RE = re.compile(r"^[A-Za-z0-9_]{2,32}$")
_DISABLED_EMOJI_VALUES = frozenset({"off", "none", "false", "0"})

EmojiLike = discord.Emoji | discord.PartialEmoji | str


def _normalize_unicode_emoji(text: str) -> str:
    return text.replace("\ufe0f", "").strip()


def emojis_match(
    expected: EmojiLike,
    incoming: discord.PartialEmoji | discord.Emoji | str,
) -> bool:
    """Return True if two emoji representations refer to the same emoji."""
    expected_id = getattr(expected, "id", None)
    incoming_id = getattr(incoming, "id", None)
    if expected_id is not None or incoming_id is not None:
        return expected_id is not None and expected_id == incoming_id

    expected_name = expected if isinstance(expected, str) else (expected.name or "")
    incoming_name = incoming if isinstance(incoming, str) else (incoming.name or "")
    return _normalize_unicode_emoji(expected_name) == _normalize_unicode_emoji(incoming_name)


class ReactionHandle:
    """Manages adding a loading reaction and removing it when playback ends."""

    def __init__(
        self,
        message: discord.Message,
        emoji: EmojiLike,
        bot_user: discord.abc.Snowflake,
        *,
        fallback_emoji: str | None = FALLBACK_LOADING_EMOJI,
        on_emoji_invalid: Callable[[], None] | None = None,
    ) -> None:
        self._message = message
        self._emoji: EmojiLike = emoji
        self._bot_user = bot_user
        self._fallback_emoji = fallback_emoji
        self._on_emoji_invalid = on_emoji_invalid
        self._tasks: set[asyncio.Task[Any]] = set()
        self._add_task: asyncio.Task[bool] | None = None
        self._remove_task: asyncio.Task[None] | None = None
        self._finished = False
        self._removed = False

    def matches_emoji(self, incoming: discord.PartialEmoji | discord.Emoji | str) -> bool:
        """Return True if ``incoming`` matches the loading reaction emoji."""
        return emojis_match(self._emoji, incoming)

    def start(self) -> None:
        """Start adding the loading reaction asynchronously."""
        if self._finished or self._add_task is not None:
            return
        task = asyncio.create_task(self._add())
        self._add_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def finish(self, *, extra_remove_user: discord.abc.Snowflake | None = None) -> None:
        """Schedule removal of the loading reaction after any pending add completes."""
        if self._finished:
            return
        self._finished = True
        task = asyncio.create_task(self._remove(extra_remove_user=extra_remove_user))
        self._remove_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def cancel_without_remove(self) -> None:
        """Abort reaction tracking when the target message has already been deleted."""
        self._finished = True
        self._removed = True
        if self._add_task is not None and not self._add_task.done():
            self._add_task.cancel()

    async def _add(self) -> bool:
        try:
            await self._message.add_reaction(self._emoji)
            return True
        except discord.HTTPException as exc:
            if (
                getattr(exc, "code", None) == 10014
                and self._fallback_emoji
                and self._emoji != self._fallback_emoji
            ):
                logger.warning(
                    "Loading emoji %r is invalid (code 10014); falling back to %s.",
                    self._emoji,
                    self._fallback_emoji,
                )
                if self._on_emoji_invalid is not None:
                    self._on_emoji_invalid()
                self._emoji = self._fallback_emoji
                try:
                    await self._message.add_reaction(self._emoji)
                    return True
                except Exception as fallback_exc:
                    logger.debug(
                        "Failed to add fallback reaction on message %s: %s",
                        getattr(self._message, "id", "?"),
                        fallback_exc,
                    )
                    return False
            logger.debug(
                "Failed to add loading reaction on message %s: %s",
                getattr(self._message, "id", "?"),
                exc,
            )
            return False
        except Exception as exc:
            logger.debug(
                "Unexpected error adding loading reaction on message %s: %s",
                getattr(self._message, "id", "?"),
                exc,
            )
            return False

    async def _remove(
        self,
        *,
        extra_remove_user: discord.abc.Snowflake | None = None,
    ) -> None:
        if self._removed:
            return
        self._removed = True

        added = False
        if self._add_task is not None:
            try:
                added = await self._add_task
            except asyncio.CancelledError:
                added = False
            except Exception:
                added = False

        if added:
            try:
                await self._message.remove_reaction(self._emoji, self._bot_user)
            except discord.HTTPException as exc:
                logger.debug(
                    "Failed to remove loading reaction on message %s: %s",
                    getattr(self._message, "id", "?"),
                    exc,
                )
            except Exception as exc:
                logger.debug(
                    "Unexpected error removing loading reaction on message %s: %s",
                    getattr(self._message, "id", "?"),
                    exc,
                )

        if extra_remove_user is not None:
            try:
                await self._message.remove_reaction(self._emoji, extra_remove_user)
            except Exception as exc:
                logger.debug(
                    "Failed to remove user reaction on message %s: %s",
                    getattr(self._message, "id", "?"),
                    exc,
                )


async def resolve_loading_emoji(
    bot: Any,
    emoji_spec: str,
    *,
    emoji_file: str = DEFAULT_LOADING_EMOJI_FILE,
    fallback: str = FALLBACK_LOADING_EMOJI,
) -> EmojiLike | None:
    """Resolve the configured loading reaction emoji from Discord or fall back safely."""
    spec = emoji_spec.strip()
    if spec.lower() in _DISABLED_EMOJI_VALUES:
        return None
    if not spec:
        spec = DEFAULT_LOADING_EMOJI_NAME

    if spec.startswith("<") and spec.endswith(">"):
        partial = discord.PartialEmoji.from_str(spec)
        if partial.is_custom_emoji():
            return partial

    if ":" in spec:
        name, id_str = spec.split(":", 1)
        if _APP_EMOJI_NAME_RE.match(name) and id_str.isdigit():
            return discord.PartialEmoji(name=name, id=int(id_str))

    if spec.isdigit():
        emoji_id = int(spec)
        try:
            app_emojis = await bot.fetch_application_emojis()
            for emoji in app_emojis:
                if emoji.id == emoji_id:
                    return emoji
        except Exception as exc:
            logger.warning("Failed to fetch application emojis: %s", exc)

        guild_emoji = bot.get_emoji(emoji_id)
        if guild_emoji is not None:
            return guild_emoji

        logger.warning(
            "Loading emoji ID %s was not found; falling back to %s.",
            spec,
            fallback,
        )
        return fallback

    if _APP_EMOJI_NAME_RE.match(spec):
        app_emojis: list[Any] = []
        try:
            app_emojis = list(await bot.fetch_application_emojis())
        except Exception as exc:
            logger.warning("Failed to fetch application emojis: %s", exc)

        for emoji in app_emojis:
            if emoji.name == spec:
                logger.info("Using application emoji %s (id=%s)", emoji.name, emoji.id)
                return emoji

        spec_lower = spec.lower()
        for emoji in app_emojis:
            if emoji.name.lower() == spec_lower:
                logger.info("Using application emoji %s (id=%s)", emoji.name, emoji.id)
                return emoji

        if emoji_file:
            path = Path(emoji_file)
            if path.is_file():
                try:
                    data = path.read_bytes()
                    created = await bot.create_application_emoji(name=spec, image=data)
                    logger.info(
                        "Uploaded application emoji %s (id=%s) from %s",
                        created.name,
                        created.id,
                        emoji_file,
                    )
                    return created
                except Exception as exc:
                    logger.warning(
                        "Failed to upload application emoji %s from %s: %s",
                        spec,
                        emoji_file,
                        exc,
                    )

        logger.info(
            "Application emoji %r not found (and %s not present); falling back to %s. "
            "Upload it in the Discord Developer Portal or place the GIF at %s.",
            spec,
            emoji_file or "no local emoji file configured",
            fallback,
            emoji_file or DEFAULT_LOADING_EMOJI_FILE,
        )
        return fallback

    return spec
