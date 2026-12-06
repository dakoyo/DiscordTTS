"""AquesTalk10 local TTS engine via ctypes with AqKanji2Koe / pyopenjtalk frontend."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import re
import threading
from pathlib import Path
from typing import Any, Protocol

from discord_tts.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    TTSError,
    VoiceInfo,
)

logger = logging.getLogger(__name__)


class AQTK_VOICE(ctypes.Structure):
    """C structure matching AquesTalk10's AQTK_VOICE parameter layout."""

    _fields_ = [
        ("bas", ctypes.c_int),
        ("spd", ctypes.c_int),
        ("vol", ctypes.c_int),
        ("pit", ctypes.c_int),
        ("acc", ctypes.c_int),
        ("lmd", ctypes.c_int),
        ("fsc", ctypes.c_int),
    ]


AQUESTALK10_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("f1", "[AqTk] 女声1", "ja-JP", "女性", "aquestalk"),
    VoiceInfo("f2", "[AqTk] 女声2", "ja-JP", "女性", "aquestalk"),
    VoiceInfo("f3", "[AqTk] 女声3", "ja-JP", "女性", "aquestalk"),
    VoiceInfo("m1", "[AqTk] 男声1", "ja-JP", "男性", "aquestalk"),
    VoiceInfo("m2", "[AqTk] 男声2", "ja-JP", "男性", "aquestalk"),
    VoiceInfo("r1", "[AqTk] ロボット1", "ja-JP", "中性", "aquestalk"),
    VoiceInfo("r2", "[AqTk] ロボット2", "ja-JP", "中性", "aquestalk"),
)

_VOICE_PRESETS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "f1": (0, 100, 100, 100, 100, 100, 100),
    "f2": (1, 100, 100, 77, 150, 100, 100),
    "f3": (0, 80, 100, 100, 100, 61, 148),
    "m1": (2, 100, 100, 30, 100, 100, 100),
    "m2": (2, 105, 100, 45, 130, 120, 100),
    "r1": (2, 100, 100, 30, 20, 190, 100),
    "r2": (1, 70, 100, 50, 50, 50, 180),
}

_VOICE_NAME_MAP: dict[str, str] = {v.voice_id: v.name for v in AQUESTALK10_VOICES}
_SMALL_KANA = frozenset("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")
_NO_ACCENT_AFTER = frozenset("っー")
_KOE_ALLOWED_RE = re.compile(r"[^ぁ-んー'/,、。？]")
_MULTI_SLASH_RE = re.compile(r"/+")
_MULTI_APOS_RE = re.compile(r"'+")
_MULTI_COMMA_RE = re.compile(r"、+")
_MULTI_PERIOD_RE = re.compile(r"。+")
_MULTI_Q_RE = re.compile(r"？+")
_PUNCT_MAP: dict[str, str] = {
    "、": "、",
    ",": "、",
    "，": "、",
    "？": "？",
    "?": "？",
    "。": "。",
    ".": "。",
    "！": "。",
    "!": "。",
}


def resolve_library_path(raw_path: str) -> Path:
    """Resolve a shared library or macOS .framework directory to its loadable binary."""
    path = Path(raw_path.strip())
    if path.suffix == ".framework" and path.is_dir():
        return path / path.stem
    return path


def build_voice_struct(voice_id: str, speed: float = 1.0, pitch: float = 0.0) -> AQTK_VOICE:
    """Build an AQTK_VOICE struct applying speed and pitch adjustments to a preset."""
    bas, base_spd, vol, base_pit, acc, lmd, fsc = _VOICE_PRESETS.get(
        voice_id, _VOICE_PRESETS["f1"]
    )
    clamped_speed = max(0.5, min(2.0, speed))
    clamped_pitch = max(-1.0, min(1.0, pitch))
    spd = max(50, min(300, round(base_spd * clamped_speed)))
    pit = max(20, min(200, round(base_pit * (1.0 + clamped_pitch * 0.4))))
    return AQTK_VOICE(bas, spd, vol, pit, acc, lmd, fsc)


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana characters to hiragana suitable for AquesTalk phonetic input."""
    chars: list[str] = []
    for ch in text:
        if ch == "ヴ":
            chars.append("ぶ")
        elif ch == "’":
            continue
        elif "ァ" <= ch <= "ヶ":
            chars.append(chr(ord(ch) - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def sanitize_koe(koe: str) -> str:
    """Strip unsupported symbols and normalize AquesTalk phonetic separators."""
    cleaned = _KOE_ALLOWED_RE.sub("", koe)
    cleaned = _MULTI_APOS_RE.sub("'", cleaned)
    cleaned = _MULTI_SLASH_RE.sub("/", cleaned)
    cleaned = _MULTI_COMMA_RE.sub("、", cleaned)
    cleaned = _MULTI_PERIOD_RE.sub("。", cleaned)
    cleaned = _MULTI_Q_RE.sub("？", cleaned)
    cleaned = cleaned.replace("/、", "、").replace("/。", "。").replace("/？", "？")
    cleaned = cleaned.replace("、/", "、").replace("。/", "。").replace("？/", "？")
    return cleaned.strip("/'")


def _split_moras(hiragana: str) -> list[str]:
    moras: list[str] = []
    for ch in hiragana:
        if ch in _SMALL_KANA and moras:
            moras[-1] += ch
        else:
            moras.append(ch)
    return moras


def _format_accent_phrase(readings: list[str], acc: int) -> str:
    phrase = "".join(readings)
    if not phrase:
        return ""
    moras = _split_moras(phrase)
    if 1 <= acc <= len(moras):
        target_mora = moras[acc - 1]
        if target_mora[-1] not in _NO_ACCENT_AFTER:
            moras[acc - 1] = f"{target_mora}'"
    return "".join(moras)


def njd_to_koe(features: list[dict[str, Any]]) -> str:
    """Convert pyopenjtalk NJD feature dicts into an AquesTalk phonetic string."""
    parts: list[str] = []
    phrase_readings: list[str] = []
    phrase_acc = 0

    def _flush_phrase() -> None:
        nonlocal phrase_readings, phrase_acc
        if phrase_readings:
            formatted = _format_accent_phrase(phrase_readings, phrase_acc)
            if formatted:
                if parts and parts[-1] not in ("、", "。", "？"):
                    parts.append("/")
                parts.append(formatted)
        phrase_readings = []
        phrase_acc = 0

    for feat in features:
        pos = str(feat.get("pos", ""))
        surface = str(feat.get("string", ""))
        chain_flag = int(feat.get("chain_flag", 0) or 0)

        if pos == "記号":
            _flush_phrase()
            mapped = _PUNCT_MAP.get(surface)
            if mapped:
                parts.append(mapped)
            continue

        raw_read = str(feat.get("pron") or feat.get("read") or "")
        if not raw_read or raw_read == "*":
            continue

        hiragana = katakana_to_hiragana(raw_read)
        if not hiragana:
            continue

        if chain_flag == 1 and phrase_readings:
            phrase_readings.append(hiragana)
        else:
            _flush_phrase()
            phrase_readings = [hiragana]
            phrase_acc = int(feat.get("acc", 0) or 0)

    _flush_phrase()
    return sanitize_koe("".join(parts))


class KoeConverter(Protocol):
    """Protocol for converting Japanese text into AquesTalk phonetic notation."""

    def convert(self, text: str) -> str: ...

    def close(self) -> None: ...


class PyOpenJTalkKoeConverter:
    """Free local kanji-to-koe converter using pyopenjtalk-plus."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._module: Any | None = None

    def convert(self, text: str) -> str:
        with self._lock:
            if self._module is None:
                import pyopenjtalk

                self._module = pyopenjtalk
            features = self._module.run_frontend(text)
            return njd_to_koe(features)

    def close(self) -> None:
        return None


class AqKanji2KoeConverter:
    """Official AqKanji2Koe C-library wrapper via ctypes."""

    def __init__(self, lib_path: str, dic_dir: str, *, dev_key: str = "") -> None:
        resolved = resolve_library_path(lib_path)
        if not resolved.is_file():
            raise TTSError(f"AqKanji2Koe library not found: {resolved}")
        dic_path = Path(dic_dir.strip())
        if not dic_path.exists():
            raise TTSError(f"AqKanji2Koe dictionary directory not found: {dic_path}")

        self._lock = threading.Lock()
        self._lib = ctypes.CDLL(str(resolved))
        self._lib.AqKanji2Koe_Create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        self._lib.AqKanji2Koe_Create.restype = ctypes.c_void_p
        self._lib.AqKanji2Koe_Convert_utf8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.AqKanji2Koe_Convert_utf8.restype = ctypes.c_int
        self._lib.AqKanji2Koe_Release.argtypes = [ctypes.c_void_p]
        self._lib.AqKanji2Koe_Release.restype = None

        if dev_key.strip() and hasattr(self._lib, "AqKanji2Koe_SetDevKey"):
            self._lib.AqKanji2Koe_SetDevKey.argtypes = [ctypes.c_char_p]
            self._lib.AqKanji2Koe_SetDevKey.restype = ctypes.c_int
            self._lib.AqKanji2Koe_SetDevKey(dev_key.strip().encode("utf-8"))

        err = ctypes.c_int(0)
        handle = self._lib.AqKanji2Koe_Create(str(dic_path).encode("utf-8"), ctypes.byref(err))
        if not handle:
            raise TTSError(f"AqKanji2Koe_Create failed (code={err.value})")
        self._handle: int | None = int(handle)

    def convert(self, text: str) -> str:
        with self._lock:
            if not self._handle:
                raise TTSError("AqKanji2Koe converter is closed.")
            encoded = text.encode("utf-8")
            buf_size = max(1024, len(encoded) * 8)
            out_buf = ctypes.create_string_buffer(buf_size)
            ret = self._lib.AqKanji2Koe_Convert_utf8(
                ctypes.c_void_p(self._handle),
                encoded,
                out_buf,
                buf_size,
            )
            if ret != 0:
                raise TTSError(f"AqKanji2Koe_Convert_utf8 failed (code={ret})")
            return out_buf.value.decode("utf-8", errors="ignore").strip()

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.AqKanji2Koe_Release(ctypes.c_void_p(self._handle))
                self._handle = None


class AquesTalk10Engine(TTSEngine):
    """Local AquesTalk10 TTS engine backed by a user-supplied native SDK library."""

    def __init__(
        self,
        *,
        lib_path: str,
        dev_key: str = "",
        usr_key: str = "",
        kanji2koe_path: str = "",
        dic_dir: str = "",
        kanji2koe_dev_key: str = "",
        default_voice_id: str = "f1",
        lib: Any | None = None,
        koe_converter: KoeConverter | None = None,
    ) -> None:
        self._lib_path = lib_path.strip()
        self._dev_key = dev_key.strip()
        self._usr_key = usr_key.strip()
        self._kanji2koe_path = kanji2koe_path.strip()
        self._dic_dir = dic_dir.strip()
        self._kanji2koe_dev_key = kanji2koe_dev_key.strip()
        self._default_voice_id = default_voice_id
        self._lib = lib
        self._koe_converter = koe_converter
        self._owns_converter = koe_converter is None
        self._synth_lock = threading.Lock()

    @property
    def engine_id(self) -> str:
        return "aquestalk"

    @property
    def display_name(self) -> str:
        return "AquesTalk10"

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    @property
    def is_available(self) -> bool:
        if self._lib is not None:
            return True
        if not self._lib_path:
            return False
        return resolve_library_path(self._lib_path).is_file()

    def resolve_voice_label(self, voice_id: str) -> str | None:
        return _VOICE_NAME_MAP.get(voice_id)

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        if language:
            prefix = language.strip().lower()
            return [v for v in AQUESTALK10_VOICES if v.language.lower().startswith(prefix)]
        return list(AQUESTALK10_VOICES)

    def _get_lib(self) -> Any:
        if self._lib is not None:
            return self._lib

        if not self._lib_path:
            raise TTSError("AquesTalk10 library path is not configured.")

        resolved = resolve_library_path(self._lib_path)
        if not resolved.is_file():
            raise TTSError(f"AquesTalk10 library not found: {resolved}")

        try:
            lib = ctypes.CDLL(str(resolved))
            lib.AquesTalk_Synthe_Utf8.argtypes = [
                ctypes.POINTER(AQTK_VOICE),
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.AquesTalk_Synthe_Utf8.restype = ctypes.c_void_p
            lib.AquesTalk_FreeWave.argtypes = [ctypes.c_void_p]
            lib.AquesTalk_FreeWave.restype = None

            if self._dev_key and hasattr(lib, "AquesTalk_SetDevKey"):
                lib.AquesTalk_SetDevKey.argtypes = [ctypes.c_char_p]
                lib.AquesTalk_SetDevKey.restype = ctypes.c_int
                lib.AquesTalk_SetDevKey(self._dev_key.encode("utf-8"))

            if self._usr_key and hasattr(lib, "AquesTalk_SetUsrKey"):
                lib.AquesTalk_SetUsrKey.argtypes = [ctypes.c_char_p]
                lib.AquesTalk_SetUsrKey.restype = ctypes.c_int
                lib.AquesTalk_SetUsrKey(self._usr_key.encode("utf-8"))
        except Exception as exc:
            raise TTSError(f"Failed to load AquesTalk10 library: {exc}") from exc

        self._lib = lib
        return lib

    def _get_koe_converter(self) -> KoeConverter:
        if self._koe_converter is not None:
            return self._koe_converter

        if self._kanji2koe_path and self._dic_dir:
            try:
                self._koe_converter = AqKanji2KoeConverter(
                    self._kanji2koe_path,
                    self._dic_dir,
                    dev_key=self._kanji2koe_dev_key,
                )
                self._owns_converter = True
                return self._koe_converter
            except Exception as exc:
                logger.warning(
                    "Failed to initialize AqKanji2Koe (%s); falling back to pyopenjtalk.",
                    exc,
                )

        self._koe_converter = PyOpenJTalkKoeConverter()
        self._owns_converter = True
        return self._koe_converter

    def _synthesize_sync(
        self,
        text: str,
        voice_id: str,
        speed: float,
        pitch: float,
    ) -> SynthesisResult:
        with self._synth_lock:
            converter = self._get_koe_converter()
            koe = converter.convert(text)
            if not koe:
                raise TTSError("Failed to convert text to AquesTalk phonetic notation.")

            lib = self._get_lib()
            voice_param = build_voice_struct(voice_id, speed=speed, pitch=pitch)
            size = ctypes.c_int(0)
            wav_ptr = lib.AquesTalk_Synthe_Utf8(
                ctypes.byref(voice_param),
                koe.encode("utf-8"),
                ctypes.byref(size),
            )
            if not wav_ptr:
                raise TTSError(f"AquesTalk10 synthesis failed (code={size.value})")

            try:
                if size.value <= 0:
                    raise TTSError(f"AquesTalk10 returned invalid audio size ({size.value})")
                wav_bytes = ctypes.string_at(wav_ptr, size.value)
            finally:
                lib.AquesTalk_FreeWave(wav_ptr)

            return SynthesisResult(audio_bytes=wav_bytes, audio_format="wav")

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = request.text.strip()
        if not text:
            raise TTSError("Synthesis text must not be empty.")

        voice_id = request.voice_id.strip() or self._default_voice_id
        return await asyncio.to_thread(
            self._synthesize_sync,
            text,
            voice_id,
            request.speed,
            request.pitch,
        )

    async def close(self) -> None:
        if self._owns_converter and self._koe_converter is not None:
            self._koe_converter.close()
            self._koe_converter = None
