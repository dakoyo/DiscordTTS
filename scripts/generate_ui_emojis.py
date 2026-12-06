"""Generate 128x128 transparent PNG UI emojis from Lucide Icons."""

from __future__ import annotations

import argparse
import re
import ssl
import urllib.request
from pathlib import Path

LUCIDE_RAW_URL = "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/{slug}.svg"
DEFAULT_COLOR = "#C4B5FD"
DEFAULT_SIZE = 128
DEFAULT_STROKE_WIDTH = 2.25

UI_EMOJI_ICONS: dict[str, str] = {
    "tts_settings": "sliders-horizontal",
    "tts_voice": "audio-lines",
    "tts_voices": "mic",
    "tts_connect": "volume-2",
    "tts_disconnect": "volume-x",
    "tts_skip": "skip-forward",
    "tts_reset": "rotate-ccw",
    "tts_clear": "trash",
    "tts_dict": "book-open",
    "tts_autojoin": "sparkles",
}

LUCIDE_LICENSE_TEXT = """\
Lucide Icons
Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2026 as part of Feather (MIT).
All other copyright (c) for Lucide are held by Lucide Contributors 2026.

Licensed under the ISC License:
https://github.com/lucide-icons/lucide/blob/main/LICENSE
"""


def transform_svg(
    svg_text: str,
    *,
    color: str = DEFAULT_COLOR,
    size: int = DEFAULT_SIZE,
    stroke_width: float = DEFAULT_STROKE_WIDTH,
) -> str:
    """Adjust Lucide SVG dimensions, padding viewBox, stroke color, and stroke width."""
    updated = re.sub(r'width="[^"]+"', f'width="{size}"', svg_text, count=1)
    updated = re.sub(r'height="[^"]+"', f'height="{size}"', updated, count=1)
    updated = re.sub(
        r'viewBox="0 0 24 24"',
        'viewBox="-2 -2 28 28"',
        updated,
        count=1,
    )
    updated = updated.replace('stroke="currentColor"', f'stroke="{color}"')
    updated = re.sub(
        r'stroke-width="[^"]+"',
        f'stroke-width="{stroke_width:g}"',
        updated,
        count=1,
    )
    return updated


def fetch_lucide_svg(slug: str) -> str:
    """Download the raw SVG source for a Lucide icon slug."""
    url = LUCIDE_RAW_URL.format(slug=slug)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(url, timeout=15, context=ctx) as response:
        return response.read().decode("utf-8")


def generate_emojis(
    out_dir: Path,
    *,
    color: str = DEFAULT_COLOR,
    size: int = DEFAULT_SIZE,
    stroke_width: float = DEFAULT_STROKE_WIDTH,
) -> list[Path]:
    """Fetch Lucide SVGs, render transparent PNGs via resvg_py, and save into ``out_dir``."""
    import resvg_py  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for emoji_name, slug in UI_EMOJI_ICONS.items():
        svg_raw = fetch_lucide_svg(slug)
        svg_styled = transform_svg(
            svg_raw,
            color=color,
            size=size,
            stroke_width=stroke_width,
        )
        png_bytes = resvg_py.svg_to_bytes(svg_styled)
        dest = out_dir / f"{emoji_name}.png"
        dest.write_bytes(png_bytes)
        written.append(dest)

    (out_dir / "LICENSE.txt").write_text(LUCIDE_LICENSE_TEXT, encoding="utf-8")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lucide UI emoji PNGs for Discord TTS.")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/emojis"))
    parser.add_argument("--color", default=DEFAULT_COLOR)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--stroke-width", type=float, default=DEFAULT_STROKE_WIDTH)
    args = parser.parse_args()

    paths = generate_emojis(
        args.out_dir,
        color=args.color,
        size=args.size,
        stroke_width=args.stroke_width,
    )
    print(f"Generated {len(paths)} emoji PNG(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
