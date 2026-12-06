"""Per-guild audio queue worker and Discord VoiceClient lifecycle management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import discord

from discord_tts.tts.base import QuotaExceededError, SynthesisRequest, TTSEngine, TTSError
from discord_tts.tts.registry import TTSRegistry

logger = logging.getLogger(__name__)

MAX_QUEUE_SIZE = 50


@dataclass(frozen=True, slots=True)
class QueueItem:
    """Single queued TTS utterance."""

    text: str
    engine_id: str
    voice_id: str
    speed: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0
    message_id: int | None = None
    on_finish: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    text_resolver: Callable[[], Awaitable[str]] | None = field(
        default=None, compare=False, repr=False
    )


def _invoke_finish(item: QueueItem) -> None:
    if item.on_finish is None:
        return
    try:
        item.on_finish()
    except Exception:
        logger.debug("Loading reaction finish callback failed.", exc_info=True)


class GuildAudioSession:
    """Sequential TTS synthesizer and voice playback session for a single guild."""

    def __init__(
        self,
        *,
        guild_id: int,
        text_channel_id: int,
        voice_client: discord.VoiceClient,
        registry: TTSRegistry,
        max_queue_size: int = MAX_QUEUE_SIZE,
    ) -> None:
        self.guild_id = guild_id
        self.text_channel_id = text_channel_id
        self.voice_client = voice_client
        self.registry = registry
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=max_queue_size)
        self._worker_task: asyncio.Task[None] | None = None
        self._stopped = False
        self._current_item: QueueItem | None = None
        self._current_play_task: asyncio.Task[None] | None = None
        self._current_cancelled = False
        self._queued_message_ids: set[int] = set()
        self._cancelled_message_ids: set[int] = set()

    def start(self) -> None:
        """Start the background playback worker if it is not already running."""
        if self._worker_task is None or self._worker_task.done():
            self._stopped = False
            self._worker_task = asyncio.create_task(
                self._worker_loop(),
                name=f"tts-worker-{self.guild_id}",
            )

    def enqueue(self, item: QueueItem) -> bool:
        """Add an utterance to the playback queue. Returns False if full or stopped."""
        if self._stopped or not item.text.strip():
            return False
        self.start()
        try:
            self._queue.put_nowait(item)
            if item.message_id is not None:
                self._queued_message_ids.add(item.message_id)
            return True
        except asyncio.QueueFull:
            return False

    def cancel_message(self, message_id: int) -> bool:
        """Cancel synthesis, playback, or queued utterance for ``message_id``."""
        if self._current_item is not None and self._current_item.message_id == message_id:
            self._current_cancelled = True
            self.skip()
            if self._current_play_task is not None and not self._current_play_task.done():
                self._current_play_task.cancel()
            return True

        if message_id in self._queued_message_ids:
            self._cancelled_message_ids.add(message_id)
            return True

        return False

    def skip(self) -> bool:
        """Stop currently playing audio so the queue advances to the next item."""
        if self.voice_client.is_playing() or self.voice_client.is_paused():
            self.voice_client.stop()
            return True
        return False

    def clear_queue(self, *, stop_current: bool = True) -> int:
        """Remove all pending items from the queue and optionally stop current playback."""
        cleared = 0
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                if item.message_id is not None:
                    self._queued_message_ids.discard(item.message_id)
                    self._cancelled_message_ids.discard(item.message_id)
                self._queue.task_done()
                _invoke_finish(item)
                cleared += 1
            except asyncio.QueueEmpty:
                break

        if stop_current:
            self.skip()

        return cleared

    async def play_now_and_wait(self, item: QueueItem, *, timeout: float = 8.0) -> None:
        """Clear pending queue, play ``item`` immediately, and wait until finished."""
        if self._stopped or not self.voice_client.is_connected() or not item.text.strip():
            return

        self.clear_queue(stop_current=True)
        if not self.enqueue(item):
            return

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout=timeout)

    async def stop(self) -> None:
        """Stop playback, drain queue, and cancel the background worker."""
        self._stopped = True
        self.clear_queue(stop_current=True)
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None

    async def _worker_loop(self) -> None:
        while not self._stopped:
            item = await self._queue.get()
            if item.message_id is not None:
                self._queued_message_ids.discard(item.message_id)
                if item.message_id in self._cancelled_message_ids:
                    self._cancelled_message_ids.discard(item.message_id)
                    self._queue.task_done()
                    _invoke_finish(item)
                    continue

            self._current_item = item
            self._current_cancelled = False
            play_task = asyncio.create_task(self._play_item(item))
            self._current_play_task = play_task
            try:
                await play_task
            except asyncio.CancelledError:
                if self._current_cancelled and not self._stopped:
                    self.skip()
                else:
                    if not play_task.done():
                        play_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await play_task
                    raise
            except Exception:
                logger.exception("Unexpected error playing TTS item in guild %s", self.guild_id)
            finally:
                self._current_play_task = None
                self._current_item = None
                self._current_cancelled = False
                if item.message_id is not None:
                    self._cancelled_message_ids.discard(item.message_id)
                self._queue.task_done()
                _invoke_finish(item)

    def _resolve_fallback_engine(self, failed_engine_id: str) -> TTSEngine | None:
        default_engine = self.registry.get_default()
        if default_engine.engine_id != failed_engine_id and default_engine.is_available:
            return default_engine
        if failed_engine_id != "edge" and self.registry.has("edge"):
            edge_engine = self.registry.get("edge")
            if edge_engine.is_available:
                return edge_engine
        for engine in self.registry.list_engines():
            if engine.engine_id != failed_engine_id and engine.is_available:
                return engine
        return None

    async def _play_item(self, item: QueueItem) -> None:
        if not self.voice_client.is_connected():
            return

        spoken_text = item.text
        if item.text_resolver is not None:
            try:
                resolved_text = await item.text_resolver()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to resolve dynamic text in guild %s: %s",
                    self.guild_id,
                    exc,
                )
            else:
                if resolved_text and resolved_text.strip():
                    spoken_text = resolved_text.strip()

        if not self.voice_client.is_connected():
            return

        try:
            engine = self.registry.get(item.engine_id)
            result = await engine.synthesize(
                SynthesisRequest(
                    text=spoken_text,
                    voice_id=item.voice_id,
                    speed=item.speed,
                    pitch=item.pitch,
                )
            )
        except QuotaExceededError as exc:
            logger.warning(
                "TTS quota guard triggered in guild %s (engine=%s, voice=%s): %s",
                self.guild_id,
                item.engine_id,
                item.voice_id,
                exc,
            )
            fallback = self._resolve_fallback_engine(item.engine_id)
            if fallback is None:
                logger.warning(
                    "No fallback TTS engine available in guild %s after %s quota/rate limit.",
                    self.guild_id,
                    item.engine_id,
                )
                return
            logger.info(
                "Falling back from %s to %s (%s) in guild %s",
                item.engine_id,
                fallback.engine_id,
                fallback.default_voice_id,
                self.guild_id,
            )
            try:
                result = await fallback.synthesize(
                    SynthesisRequest(
                        text=spoken_text,
                        voice_id=fallback.default_voice_id,
                        speed=item.speed,
                        pitch=item.pitch,
                    )
                )
            except TTSError as fallback_exc:
                logger.warning(
                    "Fallback TTS synthesis failed in guild %s (engine=%s): %s",
                    self.guild_id,
                    fallback.engine_id,
                    fallback_exc,
                )
                return
        except TTSError as exc:
            logger.warning(
                "TTS synthesis failed in guild %s (engine=%s, voice=%s): %s",
                self.guild_id,
                item.engine_id,
                item.voice_id,
                exc,
            )
            return

        if not self.voice_client.is_connected():
            return

        suffix = f".{result.audio_format.lstrip('.') or 'mp3'}"
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(result.audio_bytes)
                temp_path = tmp.name

            source = discord.FFmpegPCMAudio(temp_path, options="-loglevel error")
            volume = max(0.0, min(2.0, item.volume))
            transformer = discord.PCMVolumeTransformer(source, volume=volume)

            loop = asyncio.get_running_loop()
            done_event = asyncio.Event()
            playback_error: list[BaseException] = []

            def _after(error: Exception | None) -> None:
                if error is not None:
                    playback_error.append(error)
                loop.call_soon_threadsafe(done_event.set)

            self.voice_client.play(transformer, after=_after)
            try:
                await done_event.wait()
            except asyncio.CancelledError:
                if self.voice_client.is_playing() or self.voice_client.is_paused():
                    self.voice_client.stop()
                raise

            if playback_error:
                logger.warning(
                    "Audio playback error in guild %s: %s",
                    self.guild_id,
                    playback_error[0],
                )
        finally:
            if temp_path and os.path.exists(temp_path):
                with contextlib.suppress(OSError):
                    os.unlink(temp_path)


class VoiceManager:
    """Tracks active GuildAudioSession instances across guilds."""

    def __init__(self, registry: TTSRegistry) -> None:
        self._registry = registry
        self._sessions: dict[int, GuildAudioSession] = {}

    def get_session(self, guild_id: int) -> GuildAudioSession | None:
        """Return the active audio session for a guild, if connected."""
        return self._sessions.get(guild_id)

    async def connect(
        self,
        voice_channel: discord.VoiceChannel | discord.StageChannel,
        text_channel_id: int,
    ) -> GuildAudioSession:
        """Connect or move the bot into ``voice_channel`` and bind ``text_channel_id``."""
        guild = voice_channel.guild
        existing_vc: Any = guild.voice_client

        if existing_vc is not None and existing_vc.is_connected():
            if existing_vc.channel != voice_channel:
                await existing_vc.move_to(voice_channel)
            if hasattr(guild, "change_voice_state"):
                with contextlib.suppress(Exception):
                    await guild.change_voice_state(channel=voice_channel, self_deaf=True)
            voice_client = existing_vc
        else:
            if existing_vc is not None:
                with contextlib.suppress(Exception):
                    await existing_vc.disconnect(force=True)
            voice_client = await voice_channel.connect(self_deaf=True)

        session = self._sessions.get(guild.id)
        if session is not None:
            session.voice_client = voice_client
            session.text_channel_id = text_channel_id
            session.start()
            return session

        session = GuildAudioSession(
            guild_id=guild.id,
            text_channel_id=text_channel_id,
            voice_client=voice_client,
            registry=self._registry,
        )
        session.start()
        self._sessions[guild.id] = session
        return session

    async def disconnect(self, guild_id: int) -> bool:
        """Stop the guild session and disconnect from voice if present."""
        session = self._sessions.pop(guild_id, None)
        if session is None:
            return False

        await session.stop()
        with contextlib.suppress(Exception):
            await session.voice_client.disconnect(force=True)
        return True

    async def cleanup_session(self, guild_id: int) -> None:
        """Stop and remove a session after an external disconnect."""
        session = self._sessions.pop(guild_id, None)
        if session is not None:
            await session.stop()

    async def disconnect_all(self) -> None:
        """Disconnect from all active voice sessions."""
        for guild_id in list(self._sessions):
            await self.disconnect(guild_id)
