"""CLI entry point for starting the Discord TTS bot."""

from __future__ import annotations

import logging
import sys

from discord_tts.bot import TTSBot, ensure_opus_loaded
from discord_tts.config import AppConfig


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    """Load configuration, initialize Opus, and run the bot."""
    config = AppConfig.from_env()
    _configure_logging(config.log_level)

    if not config.discord_token:
        logging.getLogger(__name__).error(
            "DISCORD_TOKEN is not set. Copy .env.example to .env and configure DISCORD_TOKEN."
        )
        sys.exit(1)

    ensure_opus_loaded()
    bot = TTSBot(config)
    bot.run(config.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
