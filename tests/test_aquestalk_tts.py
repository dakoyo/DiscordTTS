"""Tests for AquesTalk10Engine, koe conversion, and registry wiring."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import pytest

from discord_tts.config import AppConfig
from discord_tts.tts.base import SynthesisRequest, TTSError
from discord_tts.tts.engines.aquestalk import (
    AQUESTALK10_VOICES,
    AquesTalk10Engine,
    build_voice_struct,
    katakana_to_hiragana,
    njd_to_koe,
    resolve_library_path,
    sanitize_koe,
)
from discord_tts.tts.engines.edge import EDGE_JAPANESE_VOICE_NAMES
from discord_tts.tts.engines.gemini import GEMINI_JAPANESE_VOICES
from discord_tts.tts.engines.google_cloud import GOOGLE_CLOUD_JAPANESE_VOICES
from discord_tts.tts.registry import create_default_registry


class _StubKoeConverter:
    def __init__(self, output: str = "こんに'ちわ") -> None:
        self.output = output
        self.inputs: list[str] = []
        self.closed = False

    def convert(self, text: str) -> str:
        self.inputs.append(text)
        return self.output

    def close(self) -> None:
        self.closed = True


class _FakeAquesTalkLib:
    def __init__(self, *, wav_bytes: bytes = b"RIFF-aqtk", error_code: int = 0) -> None:
        self.wav_bytes = wav_bytes
        self.error_code = error_code
        self.calls: list[tuple[tuple[int, ...], bytes]] = []
        self.freed_ptrs: list[int] = []
        self._allocated_buffers: list[Any] = []

    def AquesTalk_Synthe_Utf8(self, voice_ptr: Any, koe_bytes: bytes, size_ptr: Any) -> int:
        voice = voice_ptr._obj
        params = (voice.bas, voice.spd, voice.vol, voice.pit, voice.acc, voice.lmd, voice.fsc)
        self.calls.append((params, koe_bytes))
        size_obj = size_ptr._obj
        if self.error_code != 0:
            size_obj.value = self.error_code
            return 0
        buf = ctypes.create_string_buffer(self.wav_bytes, len(self.wav_bytes))
        self._allocated_buffers.append(buf)
        size_obj.value = len(self.wav_bytes)
        return ctypes.addressof(buf)

    def AquesTalk_FreeWave(self, wav_ptr: int) -> None:
        self.freed_ptrs.append(wav_ptr)


def test_aquestalk_voices_unique_and_disjoint() -> None:
    assert len(AQUESTALK10_VOICES) == 7
    aq_names = [v.name for v in AQUESTALK10_VOICES]
    assert all(name.startswith("[AqTk] ") for name in aq_names)
    assert len(aq_names) == len(set(aq_names))

    other_names = (
        set(EDGE_JAPANESE_VOICE_NAMES.values())
        | {v.name for v in GOOGLE_CLOUD_JAPANESE_VOICES}
        | {v.name for v in GEMINI_JAPANESE_VOICES}
    )
    assert set(aq_names).isdisjoint(other_names)


def test_resolve_library_path_and_build_voice_struct(tmp_path: Path) -> None:
    fw_dir = tmp_path / "AquesTalk.framework"
    fw_dir.mkdir()
    assert resolve_library_path(str(fw_dir)) == fw_dir / "AquesTalk"

    dylib = tmp_path / "libAquesTalk10.so"
    assert resolve_library_path(str(dylib)) == dylib

    default_f1 = build_voice_struct("f1", speed=1.0, pitch=0.0)
    assert (default_f1.bas, default_f1.spd, default_f1.pit) == (0, 100, 100)

    clamped_f2 = build_voice_struct("f2", speed=5.0, pitch=-3.0)
    assert clamped_f2.bas == 1
    assert clamped_f2.spd == 200
    assert clamped_f2.pit == 46

    clamped_m1 = build_voice_struct("m1", speed=0.1, pitch=-1.0)
    assert clamped_m1.spd == 50
    assert clamped_m1.pit == 20


def test_koe_conversion_helpers() -> None:
    assert katakana_to_hiragana("コンニチハ・ヴ") == "こんにちは・ぶ"
    assert sanitize_koe("///こんに'ちわ😀///") == "こんに'ちわ"

    features = [
        {"string": "今日", "pos": "名詞", "pron": "キョー", "acc": 1, "chain_flag": -1},
        {"string": "は", "pos": "助詞", "pron": "ワ", "acc": 1, "chain_flag": 1},
        {"string": "、", "pos": "記号", "pron": "、", "acc": 0, "chain_flag": -1},
        {"string": "晴れ", "pos": "名詞", "pron": "ハレ", "acc": 2, "chain_flag": -1},
        {"string": "です", "pos": "助動詞", "pron": "デス", "acc": 1, "chain_flag": 1},
        {"string": "！", "pos": "記号", "pron": "！", "acc": 0, "chain_flag": -1},
    ]
    assert njd_to_koe(features) == "きょ'ーわ、はれ'です。"


async def test_aquestalk_synthesize_and_memory_cleanup() -> None:
    fake_lib = _FakeAquesTalkLib(wav_bytes=b"RIFF-hello")
    converter = _StubKoeConverter("こんに'ちわ")
    engine = AquesTalk10Engine(
        lib_path="unused",
        lib=fake_lib,
        koe_converter=converter,
    )
    assert engine.is_available is True
    assert engine.resolve_voice_label("f1") == "[AqTk] 女声1"
    assert len(await engine.list_voices("ja")) == 7

    result = await engine.synthesize(
        SynthesisRequest(text="今日は晴れ", voice_id="m1", speed=1.2, pitch=0.5)
    )
    assert result.audio_bytes == b"RIFF-hello"
    assert result.audio_format == "wav"
    assert converter.inputs == ["今日は晴れ"]
    assert len(fake_lib.calls) == 1
    params, koe_bytes = fake_lib.calls[0]
    assert params[0] == 2  # m1 bas
    assert params[1] == 120  # 100 * 1.2
    assert koe_bytes == "こんに'ちわ".encode()
    assert len(fake_lib.freed_ptrs) == 1

    # Error code from AquesTalk raises TTSError
    err_lib = _FakeAquesTalkLib(error_code=100)
    err_engine = AquesTalk10Engine(lib_path="unused", lib=err_lib, koe_converter=converter)
    with pytest.raises(TTSError, match="code=100"):
        await err_engine.synthesize(SynthesisRequest(text="エラー", voice_id="f1"))

    await engine.close()
    assert converter.closed is False  # externally injected converter is not closed by engine


def test_registry_registers_aquestalk_only_when_library_exists(tmp_path: Path) -> None:
    without_aq = create_default_registry(AppConfig(discord_token="t"))
    assert not without_aq.has("aquestalk")

    missing_aq = create_default_registry(
        AppConfig(discord_token="t", aquestalk_lib_path=str(tmp_path / "missing.dylib"))
    )
    assert not missing_aq.has("aquestalk")

    dummy_lib = tmp_path / "AquesTalk"
    dummy_lib.write_bytes(b"stub")
    with_aq = create_default_registry(
        AppConfig(discord_token="t", aquestalk_lib_path=str(dummy_lib))
    )
    assert with_aq.has("aquestalk")
