"""Extensible text-to-speech engine abstractions and registry."""

from discord_tts.tts.base import (
    EngineNotFoundError,
    MonthlyUsageTracker,
    QuotaExceededError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
    format_voice_label,
)
from discord_tts.tts.registry import TTSRegistry, create_default_registry
from discord_tts.tts.sanitizer import sanitize_text

__all__ = [
    "EngineNotFoundError",
    "MonthlyUsageTracker",
    "QuotaExceededError",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSEngine",
    "TTSError",
    "TTSRegistry",
    "VoiceInfo",
    "create_default_registry",
    "format_voice_label",
    "sanitize_text",
]
