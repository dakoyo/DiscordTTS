"""Abstract base classes and data models for TTS backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol


class TTSError(Exception):
    """Base exception raised by TTS engines and registry operations."""


class EngineNotFoundError(TTSError):
    """Raised when a requested TTS engine ID is not registered."""


class QuotaExceededError(TTSError):
    """Raised when a TTS engine's safety quota limit is reached."""


class MonthlyUsageTracker(Protocol):
    """Protocol for persisting and reading monthly character synthesis usage."""

    def get_monthly_usage(
        self,
        engine_id: str,
        tier: str,
        *,
        month: str | None = None,
    ) -> int: ...

    def add_monthly_usage(
        self,
        engine_id: str,
        tier: str,
        characters: int,
        *,
        month: str | None = None,
    ) -> int: ...


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    """Metadata describing a selectable speaker/voice from a TTS engine."""

    voice_id: str
    name: str
    language: str
    gender: str | None = None
    engine_id: str = ""


def format_voice_label(voice: VoiceInfo) -> str:
    """Return a user-friendly voice label with optional gender suffix."""
    if voice.gender:
        return f"{voice.name}（{voice.gender}）"
    return voice.name


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    """Normalized synthesis parameters passed to any TTSEngine implementation."""

    text: str
    voice_id: str
    speed: float = 1.0
    pitch: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Audio output produced by a TTS engine."""

    audio_bytes: bytes
    audio_format: str


class TTSEngine(ABC):
    """Contract that every TTS backend (Edge TTS, VOICEVOX, OpenAI, etc.) implements."""

    @property
    @abstractmethod
    def engine_id(self) -> str:
        """Stable identifier used in config, commands, and persistence."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-friendly name shown in UI/command responses."""

    @property
    @abstractmethod
    def default_voice_id(self) -> str:
        """Fallback voice ID when no user or guild voice is specified."""

    @property
    def is_available(self) -> bool:
        """Whether the engine is currently configured and ready to synthesize."""
        return True

    @abstractmethod
    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        """Synthesize text into audio bytes."""

    @abstractmethod
    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        """Return available voices, optionally filtered by language prefix."""

    async def validate_voice(self, voice_id: str) -> bool:
        """Check whether a voice ID is valid for this engine."""
        voices = await self.list_voices()
        return any(voice.voice_id == voice_id for voice in voices)

    def resolve_voice_label(self, voice_id: str) -> str | None:
        """Synchronously resolve a friendly display name for a known voice ID, if available."""
        del voice_id
        return None

    async def close(self) -> None:
        """Release any resources (e.g. HTTP clients) held by this engine."""
        return None
