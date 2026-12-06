"""SQLite persistence for guild settings, user voice overrides, and dictionaries."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from discord_tts.tts.registry import TTSRegistry

_UNSET = object()

_GUILD_SETTINGS_FIELDS = frozenset(
    {
        "default_engine",
        "default_voice",
        "speed",
        "pitch",
        "volume",
        "read_username",
        "read_join_leave",
        "max_length",
        "summarize_urls",
    }
)


@dataclass(frozen=True, slots=True)
class GuildSettings:
    """Server-wide TTS defaults and behavior toggles."""

    guild_id: int
    default_engine: str
    default_voice: str
    speed: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0
    read_username: bool = False
    read_join_leave: bool = True
    max_length: int = 120
    summarize_urls: bool = True


@dataclass(frozen=True, slots=True)
class UserVoiceSettings:
    """Per-user overrides within a guild; None values inherit from guild defaults."""

    guild_id: int
    user_id: int
    engine_id: str | None = None
    voice_id: str | None = None
    speed: float | None = None
    pitch: float | None = None


@dataclass(frozen=True, slots=True)
class EffectiveVoiceConfig:
    """Resolved synthesis settings for a specific user in a guild."""

    engine_id: str
    voice_id: str
    speed: float
    pitch: float
    volume: float


@dataclass(frozen=True, slots=True)
class AutoJoinRule:
    """Configured voice channel -> bound text channel mapping for auto-join."""

    guild_id: int
    voice_channel_id: int
    text_channel_id: int


class SQLiteStorage:
    """Lightweight synchronous SQLite store for bot settings and dictionaries."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        default_engine: str = "edge",
        default_voice: str = "ja-JP-NanamiNeural",
    ) -> None:
        self._db_path = Path(db_path) if str(db_path) != ":memory:" else ":memory:"
        self._default_engine = default_engine
        self._default_voice = default_voice

        if isinstance(self._db_path, Path):
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self._db_path)
        else:
            self._conn = sqlite3.connect(":memory:")

        self._conn.row_factory = sqlite3.Row
        if isinstance(self._db_path, Path):
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS guild_settings (
                    guild_id INTEGER PRIMARY KEY,
                    default_engine TEXT NOT NULL,
                    default_voice TEXT NOT NULL,
                    speed REAL NOT NULL DEFAULT 1.0,
                    pitch REAL NOT NULL DEFAULT 0.0,
                    volume REAL NOT NULL DEFAULT 1.0,
                    read_username INTEGER NOT NULL DEFAULT 0,
                    read_join_leave INTEGER NOT NULL DEFAULT 1,
                    max_length INTEGER NOT NULL DEFAULT 120,
                    summarize_urls INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS user_voice_settings (
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    engine_id TEXT,
                    voice_id TEXT,
                    speed REAL,
                    pitch REAL,
                    PRIMARY KEY (guild_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS guild_dictionary (
                    guild_id INTEGER NOT NULL,
                    word TEXT NOT NULL,
                    reading TEXT NOT NULL,
                    PRIMARY KEY (guild_id, word)
                );

                CREATE TABLE IF NOT EXISTS guild_auto_join (
                    guild_id INTEGER NOT NULL,
                    voice_channel_id INTEGER NOT NULL,
                    text_channel_id INTEGER NOT NULL,
                    PRIMARY KEY (guild_id, voice_channel_id)
                );

                CREATE TABLE IF NOT EXISTS tts_monthly_usage (
                    month TEXT NOT NULL,
                    engine_id TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    characters INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (month, engine_id, tier)
                );
                """
            )
            cols = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(guild_settings)").fetchall()
            }
            if "summarize_urls" not in cols:
                self._conn.execute(
                    "ALTER TABLE guild_settings "
                    "ADD COLUMN summarize_urls INTEGER NOT NULL DEFAULT 1"
                )

    def _default_guild_settings(self, guild_id: int) -> GuildSettings:
        return GuildSettings(
            guild_id=guild_id,
            default_engine=self._default_engine,
            default_voice=self._default_voice,
        )

    @staticmethod
    def _row_to_guild_settings(row: sqlite3.Row) -> GuildSettings:
        return GuildSettings(
            guild_id=int(row["guild_id"]),
            default_engine=str(row["default_engine"]),
            default_voice=str(row["default_voice"]),
            speed=float(row["speed"]),
            pitch=float(row["pitch"]),
            volume=float(row["volume"]),
            read_username=bool(row["read_username"]),
            read_join_leave=bool(row["read_join_leave"]),
            max_length=int(row["max_length"]),
            summarize_urls=bool(row["summarize_urls"]),
        )

    @staticmethod
    def _row_to_user_settings(row: sqlite3.Row) -> UserVoiceSettings:
        return UserVoiceSettings(
            guild_id=int(row["guild_id"]),
            user_id=int(row["user_id"]),
            engine_id=str(row["engine_id"]) if row["engine_id"] is not None else None,
            voice_id=str(row["voice_id"]) if row["voice_id"] is not None else None,
            speed=float(row["speed"]) if row["speed"] is not None else None,
            pitch=float(row["pitch"]) if row["pitch"] is not None else None,
        )

    def get_guild_settings(self, guild_id: int) -> GuildSettings:
        """Return guild settings, falling back to configured defaults if not stored."""
        row = self._conn.execute(
            "SELECT * FROM guild_settings WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        if row is None:
            return self._default_guild_settings(guild_id)
        return self._row_to_guild_settings(row)

    def update_guild_settings(self, guild_id: int, **fields: Any) -> GuildSettings:
        """Update one or more guild settings fields and return the updated record."""
        unknown = set(fields) - _GUILD_SETTINGS_FIELDS
        if unknown:
            raise ValueError(f"Unknown guild setting fields: {sorted(unknown)}")

        current = self.get_guild_settings(guild_id)
        updated = GuildSettings(
            guild_id=guild_id,
            default_engine=fields.get("default_engine", current.default_engine),
            default_voice=fields.get("default_voice", current.default_voice),
            speed=float(fields.get("speed", current.speed)),
            pitch=float(fields.get("pitch", current.pitch)),
            volume=float(fields.get("volume", current.volume)),
            read_username=bool(fields.get("read_username", current.read_username)),
            read_join_leave=bool(fields.get("read_join_leave", current.read_join_leave)),
            max_length=int(fields.get("max_length", current.max_length)),
            summarize_urls=bool(fields.get("summarize_urls", current.summarize_urls)),
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO guild_settings (
                    guild_id, default_engine, default_voice, speed, pitch,
                    volume, read_username, read_join_leave, max_length, summarize_urls
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(guild_id) DO UPDATE SET
                    default_engine = excluded.default_engine,
                    default_voice = excluded.default_voice,
                    speed = excluded.speed,
                    pitch = excluded.pitch,
                    volume = excluded.volume,
                    read_username = excluded.read_username,
                    read_join_leave = excluded.read_join_leave,
                    max_length = excluded.max_length,
                    summarize_urls = excluded.summarize_urls
                """,
                (
                    updated.guild_id,
                    updated.default_engine,
                    updated.default_voice,
                    updated.speed,
                    updated.pitch,
                    updated.volume,
                    int(updated.read_username),
                    int(updated.read_join_leave),
                    updated.max_length,
                    int(updated.summarize_urls),
                ),
            )
        return updated

    def reset_guild_settings(self, guild_id: int) -> GuildSettings:
        """Delete stored guild settings and return the default settings."""
        with self._conn:
            self._conn.execute("DELETE FROM guild_settings WHERE guild_id = ?", (guild_id,))
        return self._default_guild_settings(guild_id)

    def get_user_settings(self, guild_id: int, user_id: int) -> UserVoiceSettings | None:
        """Return stored user overrides for a guild, or None if none exist."""
        row = self._conn.execute(
            "SELECT * FROM user_voice_settings WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_user_settings(row)

    def update_user_settings(
        self,
        guild_id: int,
        user_id: int,
        *,
        engine_id: str | None | object = _UNSET,
        voice_id: str | None | object = _UNSET,
        speed: float | None | object = _UNSET,
        pitch: float | None | object = _UNSET,
    ) -> UserVoiceSettings:
        """Upsert per-user voice overrides. Pass None to explicitly clear a field."""
        current = self.get_user_settings(guild_id, user_id) or UserVoiceSettings(
            guild_id=guild_id,
            user_id=user_id,
        )

        new_engine_id = current.engine_id if engine_id is _UNSET else engine_id
        new_voice_id = current.voice_id if voice_id is _UNSET else voice_id
        new_speed = current.speed if speed is _UNSET else speed
        new_pitch = current.pitch if pitch is _UNSET else pitch

        updated = UserVoiceSettings(
            guild_id=guild_id,
            user_id=user_id,
            engine_id=str(new_engine_id) if new_engine_id is not None else None,
            voice_id=str(new_voice_id) if new_voice_id is not None else None,
            speed=float(new_speed) if new_speed is not None else None,
            pitch=float(new_pitch) if new_pitch is not None else None,
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_voice_settings (
                    guild_id, user_id, engine_id, voice_id, speed, pitch
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(guild_id, user_id) DO UPDATE SET
                    engine_id = excluded.engine_id,
                    voice_id = excluded.voice_id,
                    speed = excluded.speed,
                    pitch = excluded.pitch
                """,
                (
                    updated.guild_id,
                    updated.user_id,
                    updated.engine_id,
                    updated.voice_id,
                    updated.speed,
                    updated.pitch,
                ),
            )
        return updated

    def reset_user_settings(self, guild_id: int, user_id: int) -> None:
        """Remove all per-user overrides for a guild."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM user_voice_settings WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            )

    def resolve_voice_config(
        self,
        guild_id: int,
        user_id: int,
        registry: TTSRegistry,
    ) -> EffectiveVoiceConfig:
        """Resolve effective voice config by combining guild defaults and user overrides."""
        guild = self.get_guild_settings(guild_id)
        user = self.get_user_settings(guild_id, user_id)

        guild_engine_id = (
            guild.default_engine
            if registry.has(guild.default_engine)
            else registry.default_engine_id
        )

        user_engine_id = (
            user.engine_id if (user and user.engine_id and registry.has(user.engine_id)) else None
        )
        effective_engine_id = user_engine_id or guild_engine_id
        engine = registry.get(effective_engine_id)

        if user and user.voice_id:
            effective_voice_id = user.voice_id
        elif effective_engine_id != guild.default_engine:
            effective_voice_id = engine.default_voice_id
        else:
            effective_voice_id = guild.default_voice or engine.default_voice_id

        effective_speed = user.speed if (user and user.speed is not None) else guild.speed
        effective_pitch = user.pitch if (user and user.pitch is not None) else guild.pitch

        return EffectiveVoiceConfig(
            engine_id=effective_engine_id,
            voice_id=effective_voice_id,
            speed=effective_speed,
            pitch=effective_pitch,
            volume=guild.volume,
        )

    def resolve_guild_voice_config(
        self,
        guild_id: int,
        registry: TTSRegistry,
    ) -> EffectiveVoiceConfig:
        """Resolve guild-default voice settings for bot system announcements."""
        guild = self.get_guild_settings(guild_id)
        engine_id = (
            guild.default_engine
            if registry.has(guild.default_engine)
            else registry.default_engine_id
        )
        engine = registry.get(engine_id)
        voice_id = (
            guild.default_voice
            if (engine_id == guild.default_engine and guild.default_voice)
            else engine.default_voice_id
        )
        return EffectiveVoiceConfig(
            engine_id=engine_id,
            voice_id=voice_id,
            speed=guild.speed,
            pitch=guild.pitch,
            volume=guild.volume,
        )

    def get_dictionary(self, guild_id: int) -> dict[str, str]:
        """Return all word -> reading dictionary entries for a guild."""
        rows = self._conn.execute(
            "SELECT word, reading FROM guild_dictionary WHERE guild_id = ? ORDER BY word",
            (guild_id,),
        ).fetchall()
        return {str(row["word"]): str(row["reading"]) for row in rows}

    def set_dictionary_entry(self, guild_id: int, word: str, reading: str) -> None:
        """Add or update a guild dictionary replacement."""
        clean_word = word.strip()
        if not clean_word:
            raise ValueError("Dictionary word must not be empty.")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO guild_dictionary (guild_id, word, reading)
                VALUES (?, ?, ?)
                ON CONFLICT(guild_id, word) DO UPDATE SET
                    reading = excluded.reading
                """,
                (guild_id, clean_word, reading),
            )

    def remove_dictionary_entry(self, guild_id: int, word: str) -> bool:
        """Delete a guild dictionary entry. Returns True if a row was removed."""
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM guild_dictionary WHERE guild_id = ? AND word = ?",
                (guild_id, word.strip()),
            )
        return cursor.rowcount > 0

    def set_auto_join_rule(
        self,
        guild_id: int,
        voice_channel_id: int,
        text_channel_id: int,
    ) -> AutoJoinRule:
        """Create or update an auto-join rule for a voice channel in a guild."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO guild_auto_join (guild_id, voice_channel_id, text_channel_id)
                VALUES (?, ?, ?)
                ON CONFLICT(guild_id, voice_channel_id) DO UPDATE SET
                    text_channel_id = excluded.text_channel_id
                """,
                (guild_id, voice_channel_id, text_channel_id),
            )
        return AutoJoinRule(
            guild_id=guild_id,
            voice_channel_id=voice_channel_id,
            text_channel_id=text_channel_id,
        )

    def get_auto_join_rule(
        self,
        guild_id: int,
        voice_channel_id: int,
    ) -> AutoJoinRule | None:
        """Return the auto-join rule for a voice channel, or None if not configured."""
        row = self._conn.execute(
            """
            SELECT guild_id, voice_channel_id, text_channel_id
            FROM guild_auto_join
            WHERE guild_id = ? AND voice_channel_id = ?
            """,
            (guild_id, voice_channel_id),
        ).fetchone()
        if row is None:
            return None
        return AutoJoinRule(
            guild_id=int(row["guild_id"]),
            voice_channel_id=int(row["voice_channel_id"]),
            text_channel_id=int(row["text_channel_id"]),
        )

    def list_auto_join_rules(self, guild_id: int) -> list[AutoJoinRule]:
        """Return all auto-join rules for a guild ordered by voice_channel_id."""
        rows = self._conn.execute(
            """
            SELECT guild_id, voice_channel_id, text_channel_id
            FROM guild_auto_join
            WHERE guild_id = ?
            ORDER BY voice_channel_id
            """,
            (guild_id,),
        ).fetchall()
        return [
            AutoJoinRule(
                guild_id=int(row["guild_id"]),
                voice_channel_id=int(row["voice_channel_id"]),
                text_channel_id=int(row["text_channel_id"]),
            )
            for row in rows
        ]

    def remove_auto_join_rule(self, guild_id: int, voice_channel_id: int) -> bool:
        """Delete an auto-join rule. Returns True if a row was removed."""
        with self._conn:
            cursor = self._conn.execute(
                """
                DELETE FROM guild_auto_join
                WHERE guild_id = ? AND voice_channel_id = ?
                """,
                (guild_id, voice_channel_id),
            )
        return cursor.rowcount > 0

    def clear_auto_join_rules(self, guild_id: int) -> int:
        """Delete all auto-join rules for a guild and return the number deleted."""
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM guild_auto_join WHERE guild_id = ?",
                (guild_id,),
            )
        return cursor.rowcount

    @staticmethod
    def _current_month_key() -> str:
        return datetime.now(UTC).strftime("%Y-%m")

    def get_monthly_usage(
        self,
        engine_id: str,
        tier: str,
        *,
        month: str | None = None,
    ) -> int:
        """Return total synthesized characters recorded for (month, engine_id, tier)."""
        month_key = month or self._current_month_key()
        row = self._conn.execute(
            """
            SELECT characters FROM tts_monthly_usage
            WHERE month = ? AND engine_id = ? AND tier = ?
            """,
            (month_key, engine_id, tier),
        ).fetchone()
        return int(row["characters"]) if row is not None else 0

    def add_monthly_usage(
        self,
        engine_id: str,
        tier: str,
        characters: int,
        *,
        month: str | None = None,
    ) -> int:
        """Increment synthesized character count and return the updated monthly total."""
        if characters < 0:
            raise ValueError("characters must be non-negative")
        month_key = month or self._current_month_key()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tts_monthly_usage (month, engine_id, tier, characters)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(month, engine_id, tier) DO UPDATE SET
                    characters = tts_monthly_usage.characters + excluded.characters
                """,
                (month_key, engine_id, tier, characters),
            )
        return self.get_monthly_usage(engine_id, tier, month=month_key)

    def close(self) -> None:
        """Close the SQLite database connection."""
        self._conn.close()
