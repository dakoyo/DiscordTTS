"""Google Cloud Text-to-Speech engine using REST API key authentication."""

from __future__ import annotations

import asyncio
import base64
import binascii
from typing import Any

import aiohttp

from discord_tts.tts.base import (
    MonthlyUsageTracker,
    QuotaExceededError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)

GOOGLE_TTS_SYNTHESIZE_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"

GOOGLE_FREE_TIER_CHARS: dict[str, int] = {
    "wavenet": 4_000_000,
    "neural2": 1_000_000,
    "chirp3_hd": 1_000_000,
    "standard": 4_000_000,
}

GOOGLE_CLOUD_JAPANESE_VOICES: tuple[VoiceInfo, ...] = (
    # WaveNet (4)
    VoiceInfo("ja-JP-Wavenet-A", "[GCP] あかり", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Wavenet-B", "[GCP] ゆい", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Wavenet-C", "[GCP] れん", "ja-JP", "男性", "google_cloud"),
    VoiceInfo("ja-JP-Wavenet-D", "[GCP] たくみ", "ja-JP", "男性", "google_cloud"),
    # Neural2 (3)
    VoiceInfo("ja-JP-Neural2-B", "[GCP] はるか", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Neural2-C", "[GCP] そうた", "ja-JP", "男性", "google_cloud"),
    VoiceInfo("ja-JP-Neural2-D", "[GCP] だいき", "ja-JP", "男性", "google_cloud"),
    # Curated Chirp 3: HD (8)
    VoiceInfo("ja-JP-Chirp3-HD-Aoede", "[GCP] こころ", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Kore", "[GCP] さくら", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Leda", "[GCP] ひまり", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Callirrhoe", "[GCP] めい", "ja-JP", "女性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Puck", "[GCP] ゆうと", "ja-JP", "男性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Charon", "[GCP] かいと", "ja-JP", "男性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Fenrir", "[GCP] りく", "ja-JP", "男性", "google_cloud"),
    VoiceInfo("ja-JP-Chirp3-HD-Orus", "[GCP] はやと", "ja-JP", "男性", "google_cloud"),
)

_VOICE_NAME_MAP: dict[str, str] = {v.voice_id: v.name for v in GOOGLE_CLOUD_JAPANESE_VOICES}


def tier_for_voice(voice_id: str) -> str:
    """Return the Google Cloud TTS pricing/free-tier bucket for a voice ID."""
    lowered = voice_id.lower()
    if "chirp3-hd" in lowered:
        return "chirp3_hd"
    if "neural2" in lowered:
        return "neural2"
    if "wavenet" in lowered:
        return "wavenet"
    return "standard"


class GoogleCloudTTSEngine(TTSEngine):
    """TTS engine calling Google Cloud Text-to-Speech REST API with a monthly safety guard."""

    def __init__(
        self,
        *,
        api_key: str,
        usage_tracker: MonthlyUsageTracker | None = None,
        quota_ratio: float = 0.8,
        default_voice_id: str = "ja-JP-Wavenet-A",
        request_timeout: float = 15.0,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._usage_tracker = usage_tracker
        self._quota_ratio = quota_ratio
        self._default_voice_id = default_voice_id
        self._request_timeout = request_timeout
        self._session = session
        self._owns_session = session is None
        self._quota_lock = asyncio.Lock()

    @property
    def engine_id(self) -> str:
        return "google_cloud"

    @property
    def display_name(self) -> str:
        return "Google Cloud TTS"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def monthly_limit_for_tier(self, tier: str) -> int:
        """Return the configured monthly character guard limit for a model tier."""
        base = GOOGLE_FREE_TIER_CHARS.get(tier, 1_000_000)
        return int(base * self._quota_ratio)

    def resolve_voice_label(self, voice_id: str) -> str | None:
        return _VOICE_NAME_MAP.get(voice_id)

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        if language:
            prefix = language.strip().lower()
            return [
                v
                for v in GOOGLE_CLOUD_JAPANESE_VOICES
                if v.language.lower().startswith(prefix)
            ]
        return list(GOOGLE_CLOUD_JAPANESE_VOICES)

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self._request_timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise TTSError("Synthesis text must not be empty.")

        if not self._api_key:
            raise TTSError("Google Cloud TTS API key is not configured.")

        voice_id = request.voice_id.strip() or self._default_voice_id
        tier = tier_for_voice(voice_id)
        char_count = len(text)

        async with self._quota_lock:
            if self._usage_tracker is not None:
                used = self._usage_tracker.get_monthly_usage(self.engine_id, tier)
                limit = self.monthly_limit_for_tier(tier)
                if used + char_count > limit:
                    raise QuotaExceededError(
                        f"Google Cloud TTS monthly safety limit reached for tier={tier} "
                        f"({used}/{limit} chars)."
                    )

            audio_config: dict[str, Any] = {
                "audioEncoding": "MP3",
                "speakingRate": max(0.5, min(2.0, request.speed)),
            }
            if tier != "chirp3_hd":
                clamped_pitch = max(-1.0, min(1.0, request.pitch))
                audio_config["pitch"] = round(clamped_pitch * 6.0, 2)

            payload = {
                "input": {"text": text},
                "voice": {
                    "languageCode": "ja-JP",
                    "name": voice_id,
                },
                "audioConfig": audio_config,
            }

            session = self._get_session()
            try:
                async with session.post(
                    GOOGLE_TTS_SYNTHESIZE_URL,
                    headers={"X-Goog-Api-Key": self._api_key},
                    json=payload,
                ) as response:
                    if response.status != 200:
                        body = await response.text()
                        raise TTSError(
                            f"Google Cloud TTS API error (status={response.status}): {body[:300]}"
                        )
                    data: dict[str, Any] = await response.json()
            except TTSError:
                raise
            except Exception as exc:
                raise TTSError(f"Google Cloud TTS request failed: {exc}") from exc

            audio_b64 = data.get("audioContent")
            if not isinstance(audio_b64, str) or not audio_b64:
                raise TTSError("Google Cloud TTS returned empty audioContent.")

            try:
                audio_bytes = base64.b64decode(audio_b64)
            except (binascii.Error, ValueError) as exc:
                raise TTSError(f"Failed to decode Google Cloud TTS audio: {exc}") from exc

            if not audio_bytes:
                raise TTSError("Google Cloud TTS decoded to empty audio bytes.")

            if self._usage_tracker is not None:
                self._usage_tracker.add_monthly_usage(self.engine_id, tier, char_count)

            return SynthesisResult(audio_bytes=audio_bytes, audio_format="mp3")

    async def close(self) -> None:
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
