"""Unofficial Microsoft Edge TTS engine implementation using edge-tts."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import edge_tts

from discord_tts.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)

MIN_SPEED = 0.5
MAX_SPEED = 2.0
MIN_PITCH = -1.0
MAX_PITCH = 1.0

EDGE_JAPANESE_VOICE_NAMES: dict[str, str] = {
    "ja-JP-NanamiNeural": "[Edge] ななみ",
    "ja-JP-KeitaNeural": "[Edge] けいた",
    "ja-JP-AoiNeural": "[Edge] あおい",
    "ja-JP-DaichiNeural": "[Edge] だいち",
    "ja-JP-MayuNeural": "[Edge] まゆ",
    "ja-JP-NaokiNeural": "[Edge] なおき",
    "ja-JP-ShioriNeural": "[Edge] しおり",
    "ja-JP-MasaruMultilingualNeural": "[Edge] まさる",
}

_GENDER_LABELS: dict[str, str] = {
    "female": "女性",
    "male": "男性",
}


def format_rate(speed: float) -> str:
    """Convert a speed multiplier (0.5..2.0) to an Edge TTS rate string (e.g. '+25%')."""
    clamped = max(MIN_SPEED, min(MAX_SPEED, speed))
    percent = round((clamped - 1.0) * 100)
    return f"{percent:+d}%"


def format_pitch(pitch: float) -> str:
    """Convert a normalized pitch offset (-1.0..1.0) to an Edge TTS Hz string (e.g. '+25Hz')."""
    clamped = max(MIN_PITCH, min(MAX_PITCH, pitch))
    hz = round(clamped * 50)
    return f"{hz:+d}Hz"


class EdgeTTSEngine(TTSEngine):
    """TTS engine backed by Microsoft Edge's online read-aloud service."""

    def __init__(
        self,
        *,
        default_voice_id: str = "ja-JP-NanamiNeural",
        voice_cache_ttl: float = 3600.0,
    ) -> None:
        self._default_voice_id = default_voice_id
        self._voice_cache_ttl = voice_cache_ttl
        self._voices_cache: list[VoiceInfo] | None = None
        self._voices_cached_at: float = 0.0
        self._voices_lock = asyncio.Lock()

    @property
    def engine_id(self) -> str:
        return "edge"

    @property
    def display_name(self) -> str:
        return "Edge TTS (Unofficial)"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise TTSError("Synthesis text must not be empty.")

        voice = request.voice_id.strip() or self._default_voice_id
        rate = format_rate(request.speed)
        pitch = format_pitch(request.pitch)

        audio_chunks = bytearray()
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
                pitch=pitch,
            )
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    data = chunk.get("data")
                    if data:
                        audio_chunks.extend(data)
        except Exception as exc:
            raise TTSError(f"Edge TTS synthesis failed: {exc}") from exc

        if not audio_chunks:
            raise TTSError("Edge TTS returned empty audio.")

        return SynthesisResult(audio_bytes=bytes(audio_chunks), audio_format="mp3")

    def resolve_voice_label(self, voice_id: str) -> str | None:
        if voice_id in EDGE_JAPANESE_VOICE_NAMES:
            return EDGE_JAPANESE_VOICE_NAMES[voice_id]
        if self._voices_cache is not None:
            for voice in self._voices_cache:
                if voice.voice_id == voice_id:
                    return voice.name
        return None

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        voices = await self._get_cached_voices()
        if language:
            prefix = language.strip().lower()
            filtered = [v for v in voices if v.language.lower().startswith(prefix)]
        else:
            filtered = list(voices)

        return sorted(
            filtered,
            key=lambda v: (0 if v.voice_id == self._default_voice_id else 1, v.name, v.voice_id),
        )

    async def _get_cached_voices(self) -> list[VoiceInfo]:
        now = time.monotonic()
        if (
            self._voices_cache is not None
            and (now - self._voices_cached_at) < self._voice_cache_ttl
        ):
            return self._voices_cache

        async with self._voices_lock:
            now = time.monotonic()
            if (
                self._voices_cache is not None
                and (now - self._voices_cached_at) < self._voice_cache_ttl
            ):
                return self._voices_cache

            try:
                raw_voices: list[dict[str, Any]] = await edge_tts.list_voices()
            except Exception as exc:
                if self._voices_cache is not None:
                    return self._voices_cache
                raise TTSError(f"Failed to list Edge TTS voices: {exc}") from exc

            parsed: list[VoiceInfo] = []
            for item in raw_voices:
                locale = str(item.get("Locale", "")).strip()
                if not locale.lower().startswith("ja"):
                    continue

                short_name = str(item.get("ShortName", "")).strip()
                if not short_name:
                    continue

                fallback_name = str(
                    item.get("LocalName") or item.get("FriendlyName") or short_name
                ).strip()
                name = EDGE_JAPANESE_VOICE_NAMES.get(short_name, f"[Edge] {fallback_name}")

                gender_raw = item.get("Gender")
                gender: str | None = None
                if gender_raw:
                    gender_str = str(gender_raw).strip()
                    gender = _GENDER_LABELS.get(gender_str.lower(), gender_str)

                parsed.append(
                    VoiceInfo(
                        voice_id=short_name,
                        name=name,
                        language=locale,
                        gender=gender,
                        engine_id=self.engine_id,
                    )
                )

            self._voices_cache = parsed
            self._voices_cached_at = time.monotonic()
            return parsed
