"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Immutable runtime configuration for the Discord TTS bot."""

    discord_token: str
    discord_guild_id: int | None = None
    database_path: Path = Path("data/discord_tts.db")
    default_tts_engine: str = "edge"
    default_edge_voice: str = "ja-JP-NanamiNeural"
    google_tts_api_key: str = ""
    google_tts_quota_ratio: float = 0.8
    gemini_api_key: str = ""
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    voicevox_enabled: bool = True
    voicevox_api_keys: tuple[str, ...] = ()
    aquestalk_lib_path: str = ""
    aquestalk_dev_key: str = ""
    aquestalk_usr_key: str = ""
    aquestalk_kanji2koe_path: str = ""
    aquestalk_dic_dir: str = ""
    aquestalk_kanji2koe_dev_key: str = ""
    skip_prefix: str = ";"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    link_summary_enabled: bool = True
    loading_emoji: str = "tts_loading"
    loading_emoji_file: str = "assets/tts_loading.gif"
    ui_emojis_dir: str = "assets/emojis"
    voice_emojis_dir: str = "assets/voice_emojis"
    ui_emojis_auto_upload: bool = True
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, *, load_env_file: bool = True) -> AppConfig:
        """Build configuration from environment variables (and optional .env file)."""
        if load_env_file:
            load_dotenv()

        guild_id_raw = os.getenv("DISCORD_GUILD_ID", "").strip()
        guild_id: int | None = None
        if guild_id_raw:
            try:
                guild_id = int(guild_id_raw)
            except ValueError as exc:
                raise ValueError(f"Invalid DISCORD_GUILD_ID: {guild_id_raw!r}") from exc

        quota_ratio_raw = os.getenv("GOOGLE_TTS_QUOTA_RATIO", "0.8").strip() or "0.8"
        try:
            quota_ratio = float(quota_ratio_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid GOOGLE_TTS_QUOTA_RATIO: {quota_ratio_raw!r}") from exc
        if not (0.0 < quota_ratio <= 1.0):
            raise ValueError(
                f"GOOGLE_TTS_QUOTA_RATIO must be in (0.0, 1.0], got {quota_ratio!r}"
            )

        db_path_raw = os.getenv("DATABASE_PATH", "data/discord_tts.db").strip()
        voicevox_enabled_raw = os.getenv("VOICEVOX_ENABLED", "true").strip().lower()
        voicevox_enabled = voicevox_enabled_raw not in {"0", "false", "no", "off"}
        voicevox_keys_raw = os.getenv("VOICEVOX_API_KEY", "")
        voicevox_api_keys = tuple(
            k.strip() for k in voicevox_keys_raw.split(",") if k.strip()
        )
        ui_auto_raw = os.getenv("TTS_UI_EMOJIS_AUTO_UPLOAD", "true").strip().lower()
        ui_emojis_auto_upload = ui_auto_raw not in {"0", "false", "no", "off"}
        link_summary_raw = os.getenv("LINK_SUMMARY_ENABLED", "true").strip().lower()
        link_summary_enabled = link_summary_raw not in {"0", "false", "no", "off"}
        return cls(
            discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
            discord_guild_id=guild_id,
            database_path=Path(db_path_raw or "data/discord_tts.db"),
            default_tts_engine=os.getenv("DEFAULT_TTS_ENGINE", "edge").strip() or "edge",
            default_edge_voice=(
                os.getenv("DEFAULT_EDGE_VOICE", "ja-JP-NanamiNeural").strip()
                or "ja-JP-NanamiNeural"
            ),
            google_tts_api_key=os.getenv("GOOGLE_TTS_API_KEY", "").strip(),
            google_tts_quota_ratio=quota_ratio,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_tts_model=(
                os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts").strip()
                or "gemini-3.8-flash-lite-tts"
            ),
            voicevox_enabled=voicevox_enabled,
            voicevox_api_keys=voicevox_api_keys,
            aquestalk_lib_path=os.getenv("AQUESTALK_LIB_PATH", "").strip(),
            aquestalk_dev_key=os.getenv("AQUESTALK_DEV_KEY", "").strip(),
            aquestalk_usr_key=os.getenv("AQUESTALK_USR_KEY", "").strip(),
            aquestalk_kanji2koe_path=os.getenv("AQUESTALK_KANJI2KOE_PATH", "").strip(),
            aquestalk_dic_dir=os.getenv("AQUESTALK_DIC_DIR", "").strip(),
            aquestalk_kanji2koe_dev_key=os.getenv("AQUESTALK_KANJI2KOE_DEV_KEY", "").strip(),
            skip_prefix=os.getenv("SKIP_PREFIX", ";").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=(
                os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
                or "openai/gpt-oss-120b"
            ),
            link_summary_enabled=link_summary_enabled,
            loading_emoji=(
                os.getenv("TTS_LOADING_EMOJI", "tts_loading").strip() or "tts_loading"
            ),
            loading_emoji_file=os.getenv(
                "TTS_LOADING_EMOJI_FILE", "assets/tts_loading.gif"
            ).strip(),
            ui_emojis_dir=os.getenv("TTS_UI_EMOJIS_DIR", "assets/emojis").strip(),
            voice_emojis_dir=os.getenv("TTS_VOICE_EMOJIS_DIR", "assets/voice_emojis").strip(),
            ui_emojis_auto_upload=ui_emojis_auto_upload,
            log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
        )
