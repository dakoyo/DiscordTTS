"""Gemini TTS engine using the official google-genai SDK (Interactions API v1beta)."""

from __future__ import annotations

import base64
import binascii
import contextlib
import time
from typing import Any

from google import genai

from discord_tts.tts.base import (
    QuotaExceededError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)

GEMINI_JAPANESE_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("Zephyr", "[Gemini] Zephyr", "ja-JP", "女性", "gemini"),
    VoiceInfo("Achernar", "[Gemini] Achernar", "ja-JP", "女性", "gemini"),
    VoiceInfo("Vindemiatrix", "[Gemini] Vindemiatrix", "ja-JP", "女性", "gemini"),
    VoiceInfo("Sulafat", "[Gemini] Sulafat", "ja-JP", "女性", "gemini"),
    VoiceInfo("Achird", "[Gemini] Achird", "ja-JP", "男性", "gemini"),
    VoiceInfo("Algieba", "[Gemini] Algieba", "ja-JP", "男性", "gemini"),
    VoiceInfo("Iapetus", "[Gemini] Iapetus", "ja-JP", "男性", "gemini"),
    VoiceInfo("Sadachbia", "[Gemini] Sadachbia", "ja-JP", "男性", "gemini"),
)

_VOICE_NAME_MAP: dict[str, str] = {v.voice_id: v.name for v in GEMINI_JAPANESE_VOICES}


def build_style_hint(speed: float, pitch: float) -> str | None:
    """Convert normalized speed/pitch offsets into a concise Gemini TTS style directive."""
    parts: list[str] = []
    if speed >= 1.25:
        parts.append("speaking briskly")
    elif speed <= 0.8:
        parts.append("speaking slowly")

    if pitch >= 0.35:
        parts.append("higher-pitched tone")
    elif pitch <= -0.35:
        parts.append("deeper tone")

    return ", ".join(parts) if parts else None


_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "429",
    "resource_exhausted",
    "too many requests",
    "too_many_requests",
    "rate limit",
    "rate_limit",
    "quota",
)


def _text_indicates_rate_limit(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _RATE_LIMIT_MARKERS)


def _is_rate_limit_error(exc: BaseException) -> bool:
    visited: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        if type(cur).__name__ == "RateLimitError":
            return True

        for attr in ("code", "status_code", "http_status"):
            if getattr(cur, attr, None) == 429:
                return True

        for resp_attr in ("response", "raw_response"):
            resp = getattr(cur, resp_attr, None)
            if resp is not None and getattr(resp, "status_code", None) == 429:
                return True

        if _text_indicates_rate_limit(str(cur)):
            return True

        body = getattr(cur, "body", None)
        if body is not None and _text_indicates_rate_limit(repr(body)):
            return True

        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)

    return False


class GeminiTTSEngine(TTSEngine):
    """TTS engine using Gemini 3.8 Flash-Lite TTS / Flash TTS prebuilt voices (Free Tier)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.8-flash-lite-tts",
        default_voice_id: str = "Zephyr",
        rate_limit_cooldown: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model.strip() or "gemini-3.8-flash-lite-tts"
        self._default_voice_id = default_voice_id
        self._rate_limit_cooldown = rate_limit_cooldown
        self._client = client
        self._owns_client = client is None
        self._cooldown_until = 0.0

    @property
    def engine_id(self) -> str:
        return "gemini"

    @property
    def display_name(self) -> str:
        return "Gemini TTS"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def resolve_voice_label(self, voice_id: str) -> str | None:
        return _VOICE_NAME_MAP.get(voice_id)

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        if language:
            prefix = language.strip().lower()
            return [v for v in GEMINI_JAPANESE_VOICES if v.language.lower().startswith(prefix)]
        return list(GEMINI_JAPANESE_VOICES)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options={
                    "api_version": "v1beta",
                    "timeout": 15000,
                    "retry_options": {"attempts": 1},
                },
            )
            self._owns_client = True
        return self._client

    def _activate_cooldown(self) -> None:
        if self._rate_limit_cooldown > 0:
            self._cooldown_until = time.monotonic() + self._rate_limit_cooldown

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise TTSError("Synthesis text must not be empty.")

        if not self._api_key:
            raise TTSError("Gemini API key is not configured.")

        if time.monotonic() < self._cooldown_until:
            raise QuotaExceededError("Gemini TTS is in rate-limit cooldown.")

        voice_id = request.voice_id.strip() or self._default_voice_id
        text_part: dict[str, Any] = {"type": "text", "text": text}
        style = build_style_hint(request.speed, request.pitch)
        if style is not None:
            text_part["annotations"] = [{"type": "speech_metadata", "style": style}]

        client = self._get_client()
        try:
            interaction = await client.aio.interactions.create(
                model=self._model,
                input=[{"type": "user_input", "content": [text_part]}],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": voice_id}]},
                store=False,
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                self._activate_cooldown()
                raise QuotaExceededError(f"Gemini TTS rate limited: {exc}") from exc
            raise TTSError(f"Gemini TTS synthesis failed: {exc}") from exc

        output_audio = getattr(interaction, "output_audio", None)
        errors = getattr(interaction, "errors", None)
        status = getattr(interaction, "status", None)
        if errors and (output_audio is None or status == "failed"):
            err_text = repr(errors)
            if _text_indicates_rate_limit(err_text):
                self._activate_cooldown()
                raise QuotaExceededError(f"Gemini TTS rate limited: {err_text}")
            raise TTSError(f"Gemini TTS interaction failed: {err_text}")

        raw_data = getattr(output_audio, "data", None)
        if raw_data is None:
            raise TTSError("Gemini TTS returned empty audio.")

        if isinstance(raw_data, bytes):
            audio_bytes = raw_data
        elif isinstance(raw_data, str):
            try:
                audio_bytes = base64.b64decode(raw_data)
            except (binascii.Error, ValueError) as exc:
                raise TTSError(f"Failed to decode Gemini TTS audio: {exc}") from exc
        else:
            raise TTSError(f"Unsupported Gemini TTS audio payload type: {type(raw_data).__name__}")

        if not audio_bytes:
            raise TTSError("Gemini TTS decoded to empty audio bytes.")

        return SynthesisResult(audio_bytes=audio_bytes, audio_format="wav")

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aio.aclose()
            with contextlib.suppress(Exception):
                self._client.close()
            self._client = None
