"""Registry for managing and discovering available TTS engines."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from discord_tts.tts.base import (
    EngineNotFoundError,
    MonthlyUsageTracker,
    TTSEngine,
    TTSError,
    VoiceInfo,
    format_voice_label,
)
from discord_tts.tts.engines.aquestalk import AquesTalk10Engine
from discord_tts.tts.engines.edge import EdgeTTSEngine
from discord_tts.tts.engines.gemini import GeminiTTSEngine
from discord_tts.tts.engines.google_cloud import GoogleCloudTTSEngine
from discord_tts.tts.engines.voicevox import VoicevoxWebEngine

if TYPE_CHECKING:
    from discord_tts.config import AppConfig

logger = logging.getLogger(__name__)

_ENGINE_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")


def _strip_engine_prefix(name: str) -> str:
    return _ENGINE_PREFIX_RE.sub("", name).strip()


class TTSRegistry:
    """In-memory registry mapping engine IDs to TTSEngine instances."""

    def __init__(self, default_engine_id: str | None = None) -> None:
        self._engines: dict[str, TTSEngine] = {}
        self._default_engine_id = default_engine_id

    @property
    def default_engine_id(self) -> str:
        """Return the configured default engine ID, or raise if no engine is registered."""
        if self._default_engine_id and self._default_engine_id in self._engines:
            return self._default_engine_id
        if self._engines:
            return next(iter(self._engines))
        raise EngineNotFoundError("No TTS engines are registered.")

    def set_default(self, engine_id: str) -> None:
        """Set the default engine ID to an already registered engine."""
        if engine_id not in self._engines:
            raise EngineNotFoundError(f"TTS engine {engine_id!r} is not registered.")
        self._default_engine_id = engine_id

    def register(self, engine: TTSEngine, *, default: bool = False) -> None:
        """Register a TTSEngine instance."""
        if not engine.engine_id:
            raise TTSError("TTSEngine.engine_id must not be empty.")
        self._engines[engine.engine_id] = engine
        if default or self._default_engine_id is None:
            self._default_engine_id = engine.engine_id

    def get(self, engine_id: str) -> TTSEngine:
        """Retrieve a registered engine by ID."""
        try:
            return self._engines[engine_id]
        except KeyError as exc:
            raise EngineNotFoundError(f"TTS engine {engine_id!r} is not registered.") from exc

    def get_default(self) -> TTSEngine:
        """Retrieve the default registered engine."""
        return self.get(self.default_engine_id)

    def has(self, engine_id: str) -> bool:
        """Return True if an engine ID is registered."""
        return engine_id in self._engines

    def list_engines(self) -> list[TTSEngine]:
        """Return all registered engines in insertion order."""
        return list(self._engines.values())

    async def list_all_voices(self, language: str | None = None) -> list[VoiceInfo]:
        """Collect available voices across all ready engines."""
        voices: list[VoiceInfo] = []
        last_error: TTSError | None = None
        any_succeeded = False

        for engine in self._engines.values():
            if not engine.is_available:
                continue
            try:
                engine_voices = await engine.list_voices(language=language)
            except TTSError as exc:
                logger.warning(
                    "Failed to list voices from engine %s: %s",
                    engine.engine_id,
                    exc,
                )
                last_error = exc
                continue

            any_succeeded = True
            for voice in engine_voices:
                if voice.engine_id == engine.engine_id:
                    voices.append(voice)
                else:
                    voices.append(
                        VoiceInfo(
                            voice_id=voice.voice_id,
                            name=voice.name,
                            language=voice.language,
                            gender=voice.gender,
                            engine_id=engine.engine_id,
                        )
                    )

        if not any_succeeded and last_error is not None:
            raise last_error
        return voices

    async def find_voice(self, identifier: str) -> tuple[TTSEngine, VoiceInfo] | None:
        """Resolve a voice by display name, formatted label, or voice ID across engines."""
        needle = identifier.strip().lower()
        if not needle:
            return None

        candidates: list[tuple[TTSEngine, VoiceInfo]] = []
        last_error: TTSError | None = None
        any_succeeded = False

        for engine in self._engines.values():
            if not engine.is_available:
                continue
            try:
                engine_voices = await engine.list_voices()
            except TTSError as exc:
                logger.warning(
                    "Failed to list voices from engine %s: %s",
                    engine.engine_id,
                    exc,
                )
                last_error = exc
                continue

            any_succeeded = True
            for voice in engine_voices:
                normalized = (
                    voice
                    if voice.engine_id == engine.engine_id
                    else VoiceInfo(
                        voice_id=voice.voice_id,
                        name=voice.name,
                        language=voice.language,
                        gender=voice.gender,
                        engine_id=engine.engine_id,
                    )
                )
                candidates.append((engine, normalized))

        if not any_succeeded and last_error is not None:
            raise last_error

        matchers = (
            lambda e, v: v.name.lower() == needle,
            lambda e, v: format_voice_label(v).lower() == needle,
            lambda e, v: _strip_engine_prefix(v.name).lower() == needle,
            lambda e, v: v.voice_id.lower() == needle,
            lambda e, v: f"{e.engine_id}:{v.voice_id}".lower() == needle,
        )
        for matcher in matchers:
            for engine, voice in candidates:
                if matcher(engine, voice):
                    return engine, voice
        return None

    async def get_voice_display_name(self, engine_id: str, voice_id: str) -> str:
        """Return a friendly display name for a stored (engine_id, voice_id) pair."""
        if self.has(engine_id):
            engine = self.get(engine_id)
            label = engine.resolve_voice_label(voice_id)
            if label is not None:
                return label
            try:
                for voice in await engine.list_voices():
                    if voice.voice_id == voice_id:
                        return voice.name
            except TTSError:
                pass
        return voice_id

    async def close_all(self) -> None:
        """Close all registered engines."""
        for engine in self._engines.values():
            await engine.close()


def create_default_registry(
    config: AppConfig,
    *,
    usage_tracker: MonthlyUsageTracker | None = None,
) -> TTSRegistry:
    """Create the default TTSRegistry populated with built-in engines."""
    registry = TTSRegistry()
    registry.register(EdgeTTSEngine(default_voice_id=config.default_edge_voice), default=True)

    if config.aquestalk_lib_path:
        aq_engine = AquesTalk10Engine(
            lib_path=config.aquestalk_lib_path,
            dev_key=config.aquestalk_dev_key,
            usr_key=config.aquestalk_usr_key,
            kanji2koe_path=config.aquestalk_kanji2koe_path,
            dic_dir=config.aquestalk_dic_dir,
            kanji2koe_dev_key=config.aquestalk_kanji2koe_dev_key,
        )
        if aq_engine.is_available:
            registry.register(aq_engine)
        else:
            logger.warning(
                "AQUESTALK_LIB_PATH is set but library was not found at %s",
                config.aquestalk_lib_path,
            )

    if config.google_tts_api_key:
        registry.register(
            GoogleCloudTTSEngine(
                api_key=config.google_tts_api_key,
                usage_tracker=usage_tracker,
                quota_ratio=config.google_tts_quota_ratio,
            )
        )

    if config.gemini_api_key:
        registry.register(
            GeminiTTSEngine(
                api_key=config.gemini_api_key,
                model=config.gemini_tts_model,
            )
        )

    if config.voicevox_enabled:
        registry.register(
            VoicevoxWebEngine(
                api_keys=config.voicevox_api_keys,
                include_extra_voices=not registry.has("gemini"),
            )
        )

    if registry.has(config.default_tts_engine):
        registry.set_default(config.default_tts_engine)

    return registry
