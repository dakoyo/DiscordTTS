"""Tests for SQLiteStorage persistence and voice config resolution."""

from __future__ import annotations

from pathlib import Path

from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.registry import TTSRegistry


class _StubEngine(TTSEngine):
    def __init__(self, engine_id: str, default_voice_id: str) -> None:
        self._engine_id = engine_id
        self._default_voice_id = default_voice_id

    @property
    def engine_id(self) -> str:
        return self._engine_id

    @property
    def display_name(self) -> str:
        return self._engine_id

    @property
    def default_voice_id(self) -> str:
        return self._default_voice_id

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        return SynthesisResult(audio_bytes=b"", audio_format="wav")

    async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
        return []


def test_guild_and_user_persistence_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "tts.db"
    storage = SQLiteStorage(
        db_file,
        default_engine="edge",
        default_voice="ja-JP-NanamiNeural",
    )
    storage.update_guild_settings(
        100,
        speed=1.3,
        volume=0.8,
        read_username=True,
        max_length=200,
    )
    storage.update_user_settings(100, 42, voice_id="ja-JP-KeitaNeural", speed=1.5)
    storage.set_dictionary_entry(100, "w", "わら")
    storage.close()

    reopened = SQLiteStorage(db_file)
    guild_cfg = reopened.get_guild_settings(100)
    assert guild_cfg.speed == 1.3
    assert guild_cfg.volume == 0.8
    assert guild_cfg.read_username is True
    assert guild_cfg.max_length == 200

    user_cfg = reopened.get_user_settings(100, 42)
    assert user_cfg is not None
    assert user_cfg.voice_id == "ja-JP-KeitaNeural"
    assert user_cfg.speed == 1.5
    assert reopened.get_dictionary(100) == {"w": "わら"}

    assert reopened.remove_dictionary_entry(100, "w") is True
    assert reopened.remove_dictionary_entry(100, "w") is False

    reopened.reset_user_settings(100, 42)
    assert reopened.get_user_settings(100, 42) is None

    reset_guild = reopened.reset_guild_settings(100)
    assert reset_guild.speed == 1.0
    assert reset_guild.read_username is False
    reopened.close()


def test_resolve_voice_config_inheritance_and_engine_fallback() -> None:
    registry = TTSRegistry()
    registry.register(_StubEngine("edge", "ja-JP-NanamiNeural"), default=True)
    registry.register(_StubEngine("voicevox", "zundamon-normal"))

    storage = SQLiteStorage(
        ":memory:",
        default_engine="edge",
        default_voice="ja-JP-NanamiNeural",
    )
    storage.update_guild_settings(1, speed=1.1, pitch=0.2, volume=0.9)

    # User has no overrides -> inherits guild defaults
    eff1 = storage.resolve_voice_config(1, 10, registry)
    assert eff1.engine_id == "edge"
    assert eff1.voice_id == "ja-JP-NanamiNeural"
    assert eff1.speed == 1.1
    assert eff1.pitch == 0.2
    assert eff1.volume == 0.9

    # User overrides engine only -> uses target engine's default voice, not guild's Edge voice
    storage.update_user_settings(1, 10, engine_id="voicevox", speed=1.4)
    eff2 = storage.resolve_voice_config(1, 10, registry)
    assert eff2.engine_id == "voicevox"
    assert eff2.voice_id == "zundamon-normal"
    assert eff2.speed == 1.4
    assert eff2.pitch == 0.2

    # Explicitly clear speed back to guild default
    storage.update_user_settings(1, 10, speed=None)
    eff3 = storage.resolve_voice_config(1, 10, registry)
    assert eff3.speed == 1.1

    # Unregistered stored engine falls back to registry default
    storage.update_user_settings(1, 20, engine_id="removed_engine")
    eff4 = storage.resolve_voice_config(1, 20, registry)
    assert eff4.engine_id == "edge"
    assert eff4.voice_id == "ja-JP-NanamiNeural"
    storage.close()


def test_auto_join_rules_crud_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "auto_join.db"
    storage = SQLiteStorage(db_file)

    rule1 = storage.set_auto_join_rule(100, 1001, 2001)
    assert rule1.voice_channel_id == 1001
    assert rule1.text_channel_id == 2001

    # Upsert updates text_channel_id for existing voice_channel_id
    updated = storage.set_auto_join_rule(100, 1001, 2002)
    assert updated.text_channel_id == 2002
    storage.set_auto_join_rule(100, 1002, 2003)
    storage.close()

    reopened = SQLiteStorage(db_file)
    got = reopened.get_auto_join_rule(100, 1001)
    assert got is not None
    assert got.text_channel_id == 2002
    assert reopened.get_auto_join_rule(100, 9999) is None

    listed = reopened.list_auto_join_rules(100)
    assert [(r.voice_channel_id, r.text_channel_id) for r in listed] == [
        (1001, 2002),
        (1002, 2003),
    ]

    assert reopened.remove_auto_join_rule(100, 1001) is True
    assert reopened.remove_auto_join_rule(100, 1001) is False
    assert len(reopened.list_auto_join_rules(100)) == 1

    assert reopened.clear_auto_join_rules(100) == 1
    assert reopened.list_auto_join_rules(100) == []
    reopened.close()


def test_monthly_usage_tracking_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "usage.db"
    storage = SQLiteStorage(db_file)

    assert storage.get_monthly_usage("google_cloud", "wavenet", month="2026-12") == 0
    assert storage.add_monthly_usage("google_cloud", "wavenet", 120, month="2026-12") == 120
    assert storage.add_monthly_usage("google_cloud", "wavenet", 80, month="2026-12") == 200
    assert storage.add_monthly_usage("google_cloud", "neural2", 50, month="2026-12") == 50
    assert storage.add_monthly_usage("google_cloud", "wavenet", 30, month="2027-01") == 30
    storage.close()

    reopened = SQLiteStorage(db_file)
    assert reopened.get_monthly_usage("google_cloud", "wavenet", month="2026-12") == 200
    assert reopened.get_monthly_usage("google_cloud", "neural2", month="2026-12") == 50
    assert reopened.get_monthly_usage("google_cloud", "wavenet", month="2027-01") == 30
    reopened.close()
