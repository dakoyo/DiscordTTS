"""VOICEVOX Web API (su-shiki / tts.quest) TTS engine with fast-to-slow fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import aiohttp

from discord_tts.tts.base import (
    QuotaExceededError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)

logger = logging.getLogger(__name__)

VOICEVOX_FAST_AUDIO_URL = "https://deprecatedapis.tts.quest/v2/voicevox/audio/"
VOICEVOX_SLOW_SYNTHESIS_URL = "https://api.tts.quest/v3/voicevox/synthesis"
JST = timezone(timedelta(hours=9))

VOICEVOX_JAPANESE_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("3", "[VV] ずんだもん", "ja-JP", "女性", "voicevox"),
    VoiceInfo("1", "[VV] ずんだもん (あまあま)", "ja-JP", "女性", "voicevox"),
    VoiceInfo("2", "[VV] 四国めたん", "ja-JP", "女性", "voicevox"),
    VoiceInfo("8", "[VV] 春日部つむぎ", "ja-JP", "女性", "voicevox"),
    VoiceInfo("10", "[VV] 雨晴はう", "ja-JP", "女性", "voicevox"),
    VoiceInfo("9", "[VV] 波音リツ", "ja-JP", "女性", "voicevox"),
    VoiceInfo("14", "[VV] 冥鳴ひまり", "ja-JP", "女性", "voicevox"),
    VoiceInfo("20", "[VV] もち子さん", "ja-JP", "女性", "voicevox"),
    VoiceInfo("16", "[VV] 九州そら", "ja-JP", "女性", "voicevox"),
    VoiceInfo("47", "[VV] ナースロボ_タイプT", "ja-JP", "女性", "voicevox"),
    VoiceInfo("11", "[VV] 玄野武宏", "ja-JP", "男性", "voicevox"),
    VoiceInfo("12", "[VV] 白上虎太郎", "ja-JP", "男性", "voicevox"),
    VoiceInfo("13", "[VV] 青山龍星", "ja-JP", "男性", "voicevox"),
    VoiceInfo("21", "[VV] 剣崎雌雄", "ja-JP", "男性", "voicevox"),
)

VOICEVOX_EXTRA_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("23", "[VV] WhiteCUL", "ja-JP", "女性", "voicevox"),
    VoiceInfo("29", "[VV] No.7", "ja-JP", "女性", "voicevox"),
    VoiceInfo("46", "[VV] 小夜/SAYO", "ja-JP", "女性", "voicevox"),
    VoiceInfo("54", "[VV] 春歌ナナ", "ja-JP", "女性", "voicevox"),
    VoiceInfo("55", "[VV] 猫使アル", "ja-JP", "女性", "voicevox"),
    VoiceInfo("51", "[VV] †聖騎士 紅桜†", "ja-JP", "男性", "voicevox"),
    VoiceInfo("52", "[VV] 雀松朱司", "ja-JP", "男性", "voicevox"),
    VoiceInfo("67", "[VV] 栗田まろん", "ja-JP", "男性", "voicevox"),
)

_VOICE_NAME_MAP: dict[str, str] = {
    v.voice_id: v.name for v in (*VOICEVOX_JAPANESE_VOICES, *VOICEVOX_EXTRA_VOICES)
}


def next_jst_reset_timestamp(now: float) -> float:
    """Return the Unix timestamp of the next 09:00 JST daily point reset."""
    dt = datetime.fromtimestamp(now, tz=JST)
    reset_dt = dt.replace(hour=9, minute=0, second=0, microsecond=0)
    if dt.hour >= 9:
        reset_dt += timedelta(days=1)
    return reset_dt.timestamp()


def map_voicevox_pitch(pitch: float) -> float:
    """Map normalized pitch [-1.0, 1.0] to VOICEVOX pitch offset [-0.15, 0.15]."""
    clamped = max(-1.0, min(1.0, pitch))
    return round(clamped * 0.15, 3)


def _extract_error_message(raw_bytes: bytes) -> str:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if isinstance(data, dict):
        for key in ("errorMessage", "error", "message"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return text


@dataclass(slots=True)
class _FastKeyState:
    api_key: str
    exhausted_until: float = 0.0
    invalid: bool = False

    def is_usable(self, now: float) -> bool:
        return not self.invalid and now >= self.exhausted_until


class VoicevoxWebEngine(TTSEngine):
    """TTS engine calling su-shiki fast API v2 with automatic fallback to tts.quest v3."""

    def __init__(
        self,
        *,
        api_keys: Sequence[str] = (),
        default_voice_id: str = "3",
        include_extra_voices: bool = False,
        request_timeout: float = 15.0,
        slow_max_retry_wait: float = 5.0,
        slow_poll_interval: float = 0.5,
        slow_poll_timeout: float = 20.0,
        session: aiohttp.ClientSession | None = None,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        cleaned_keys = dict.fromkeys(k.strip() for k in api_keys if k and k.strip())
        self._key_states = [_FastKeyState(api_key=key) for key in cleaned_keys]
        self._default_voice_id = default_voice_id
        self._voices: tuple[VoiceInfo, ...] = (
            (*VOICEVOX_JAPANESE_VOICES, *VOICEVOX_EXTRA_VOICES)
            if include_extra_voices
            else VOICEVOX_JAPANESE_VOICES
        )
        self._request_timeout = request_timeout
        self._slow_max_retry_wait = slow_max_retry_wait
        self._slow_poll_interval = slow_poll_interval
        self._slow_poll_timeout = slow_poll_timeout
        self._session = session
        self._owns_session = session is None
        self._now_fn = now_fn
        self._slow_cooldown_until = 0.0

    @property
    def engine_id(self) -> str:
        return "voicevox"

    @property
    def display_name(self) -> str:
        return "VOICEVOX Web API"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    @property
    def is_available(self) -> bool:
        return True

    def resolve_voice_label(self, voice_id: str) -> str | None:
        return _VOICE_NAME_MAP.get(voice_id)

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        if language:
            prefix = language.strip().lower()
            return [
                voice
                for voice in self._voices
                if voice.language.lower().startswith(prefix)
            ]
        return list(self._voices)

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self._request_timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise TTSError("Cannot synthesize empty text.")

        speaker = (request.voice_id or self._default_voice_id).strip() or self._default_voice_id
        clamped_speed = max(0.5, min(2.0, request.speed))
        mapped_pitch = map_voicevox_pitch(request.pitch)

        now = self._now_fn()
        for key_state in self._key_states:
            if not key_state.is_usable(now):
                continue
            result, try_next_key = await self._try_synthesize_fast(
                key_state=key_state,
                text=text,
                speaker=speaker,
                speed=clamped_speed,
                pitch=mapped_pitch,
            )
            if result is not None:
                return result
            if not try_next_key:
                break

        return await self._synthesize_slow(text=text, speaker=speaker)

    async def _try_synthesize_fast(
        self,
        *,
        key_state: _FastKeyState,
        text: str,
        speaker: str,
        speed: float,
        pitch: float,
    ) -> tuple[SynthesisResult | None, bool]:
        session = self._get_session()
        query_params = {
            "speaker": speaker,
            "speed": f"{speed:g}",
            "pitch": f"{pitch:g}",
            "intonationScale": "1",
        }
        form_data = {
            "key": key_state.api_key,
            "text": text,
        }
        try:
            async with session.post(
                VOICEVOX_FAST_AUDIO_URL,
                params=query_params,
                data=form_data,
            ) as response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                body = await response.read()
        except (aiohttp.ClientError, TimeoutError) as exc:
            logger.warning(
                "VOICEVOX fast API request failed (%s); falling back to slow API.",
                exc,
            )
            return None, False

        if (
            response.status == 200
            and body
            and ("audio" in content_type or body.startswith(b"RIFF"))
        ):
            return SynthesisResult(audio_bytes=body, audio_format="wav"), False

        err_msg = _extract_error_message(body)
        err_lower = err_msg.lower()
        if "notenoughpoints" in err_lower:
            key_state.exhausted_until = next_jst_reset_timestamp(self._now_fn())
            logger.warning(
                "VOICEVOX fast API key exhausted points (status=%s); pausing until next JST 09:00.",
                response.status,
            )
            return None, True

        if "invalidapikey" in err_lower:
            key_state.invalid = True
            logger.warning(
                "VOICEVOX fast API key rejected as invalid (status=%s); disabling key.",
                response.status,
            )
            return None, True

        logger.warning(
            "VOICEVOX fast API returned error (status=%s, detail=%s); falling back to slow API.",
            response.status,
            err_msg[:200],
        )
        return None, False

    async def _synthesize_slow(self, *, text: str, speaker: str) -> SynthesisResult:
        remaining = self._slow_cooldown_until - self._now_fn()
        if remaining > 0:
            if remaining <= self._slow_max_retry_wait:
                await asyncio.sleep(remaining)
            else:
                raise QuotaExceededError(
                    f"VOICEVOX slow API is cooling down ({remaining:.1f}s remaining)."
                )

        session = self._get_session()
        data = await self._request_slow_synthesis(session=session, text=text, speaker=speaker)

        mp3_url = data.get("mp3DownloadUrl")
        wav_url = data.get("wavDownloadUrl")
        if isinstance(mp3_url, str) and mp3_url:
            download_url, audio_format = mp3_url, "mp3"
        elif isinstance(wav_url, str) and wav_url:
            download_url, audio_format = wav_url, "wav"
        else:
            raise QuotaExceededError("VOICEVOX slow API response missing download URL.")

        status_url = data.get("audioStatusUrl")
        if isinstance(status_url, str) and status_url:
            await self._poll_slow_status(session=session, status_url=status_url)

        try:
            async with session.get(download_url) as response:
                if response.status != 200:
                    raise QuotaExceededError(
                        f"VOICEVOX slow API download failed (status={response.status})."
                    )
                audio_bytes = await response.read()
        except QuotaExceededError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise QuotaExceededError(f"VOICEVOX slow API download error: {exc}") from exc

        if not audio_bytes:
            raise QuotaExceededError("VOICEVOX slow API returned empty audio bytes.")

        return SynthesisResult(audio_bytes=audio_bytes, audio_format=audio_format)

    async def _request_slow_synthesis(
        self,
        *,
        session: aiohttp.ClientSession,
        text: str,
        speaker: str,
    ) -> dict[str, Any]:
        params = {"text": text, "speaker": speaker}
        for attempt in range(2):
            try:
                async with session.get(VOICEVOX_SLOW_SYNTHESIS_URL, params=params) as response:
                    data = await response.json(content_type=None)
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                raise QuotaExceededError(f"VOICEVOX slow API request failed: {exc}") from exc

            if not isinstance(data, dict):
                raise QuotaExceededError("VOICEVOX slow API returned malformed JSON.")

            if data.get("success"):
                return data

            retry_after = data.get("retryAfter")
            if isinstance(retry_after, (int, float)) and retry_after > 0:
                retry_wait = float(retry_after)
                if attempt == 0 and retry_wait <= self._slow_max_retry_wait:
                    await asyncio.sleep(retry_wait)
                    continue
                self._slow_cooldown_until = self._now_fn() + retry_wait
                raise QuotaExceededError(
                    f"VOICEVOX slow API rate-limited (retryAfter={retry_wait:g}s)."
                )

            raise QuotaExceededError(f"VOICEVOX slow API rejected synthesis: {data}")

        raise QuotaExceededError("VOICEVOX slow API synthesis retries exhausted.")

    async def _poll_slow_status(self, *, session: aiohttp.ClientSession, status_url: str) -> None:
        deadline = self._now_fn() + self._slow_poll_timeout
        while True:
            try:
                async with session.get(status_url) as response:
                    if response.status != 200:
                        raise QuotaExceededError(
                            f"VOICEVOX slow API status check failed (status={response.status})."
                        )
                    status_data = await response.json(content_type=None)
            except QuotaExceededError:
                raise
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                raise QuotaExceededError(f"VOICEVOX slow API status error: {exc}") from exc

            if isinstance(status_data, dict):
                if status_data.get("isAudioError"):
                    raise QuotaExceededError("VOICEVOX slow API reported synthesis error.")
                if status_data.get("isAudioReady"):
                    return

            if self._now_fn() >= deadline:
                raise QuotaExceededError("VOICEVOX slow API status polling timed out.")

            await asyncio.sleep(self._slow_poll_interval)

    async def close(self) -> None:
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
