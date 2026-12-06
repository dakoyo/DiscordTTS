"""Built-in TTS engine implementations."""

from discord_tts.tts.engines.aquestalk import AquesTalk10Engine
from discord_tts.tts.engines.edge import EdgeTTSEngine, format_pitch, format_rate
from discord_tts.tts.engines.gemini import GeminiTTSEngine
from discord_tts.tts.engines.google_cloud import GoogleCloudTTSEngine

__all__ = [
    "AquesTalk10Engine",
    "EdgeTTSEngine",
    "GeminiTTSEngine",
    "GoogleCloudTTSEngine",
    "format_pitch",
    "format_rate",
]
