"""Generate 128x128 transparent PNG voice emojis from assets/voice_emojis.json."""

from __future__ import annotations

import argparse
import io
import json
import re
import ssl
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("assets/voice_emojis.json")
DEFAULT_LOCAL_MANIFEST = Path("assets/voice_emojis.local.json")
DEFAULT_OUT_DIR = Path("assets/voice_emojis")
DEFAULT_SIZE = 128

_SVG_OPEN_TAG_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_WIDTH_ATTR_RE = re.compile(r'\swidth="[^"]*"', re.IGNORECASE)
_HEIGHT_ATTR_RE = re.compile(r'\sheight="[^"]*"', re.IGNORECASE)


def load_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    local_manifest_path: Path = DEFAULT_LOCAL_MANIFEST,
) -> dict[str, str]:
    """Load emoji -> URL mapping from the base and optional local manifests."""
    entries: dict[str, str] = {}
    for path in (manifest_path, local_manifest_path):
        if not path.is_file():
            continue
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        for emoji_name, spec in raw.items():
            if isinstance(spec, str) and spec.strip():
                entries[emoji_name] = spec.strip()
            elif isinstance(spec, dict):
                url = str(spec.get("url") or "").strip()
                if url:
                    entries[emoji_name] = url
    return entries


def prepare_svg_dimensions(svg_text: str, *, size: int = DEFAULT_SIZE) -> str:
    """Ensure the root ``<svg>`` element specifies ``width`` and ``height`` in pixels."""

    def _replace_open_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        tag = _WIDTH_ATTR_RE.sub("", tag)
        tag = _HEIGHT_ATTR_RE.sub("", tag)
        return f'<svg width="{size}" height="{size}"{tag[4:]}'

    return _SVG_OPEN_TAG_RE.sub(_replace_open_tag, svg_text, count=1)


def fetch_url_bytes(url: str) -> bytes:
    """Download raw asset bytes from ``url``."""
    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "DiscordTTS/0.1 (https://github.com/dakoyo/DiscordTTS; voice-emoji-generator)"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=15, context=ctx) as response:
        return response.read()


def _resize_png(raw: bytes, *, size: int) -> bytes:
    """Downscale a PNG larger than ``size`` to ``size x size`` RGBA when Pillow is installed."""
    try:
        from PIL import Image
    except ImportError:
        return raw

    with Image.open(io.BytesIO(raw)) as img:
        if img.width <= size and img.height <= size and img.mode == "RGBA":
            return raw
        resized = img.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def generate_voice_emojis(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    local_manifest_path: Path = DEFAULT_LOCAL_MANIFEST,
    size: int = DEFAULT_SIZE,
) -> list[Path]:
    """Fetch voice emoji assets and render 128x128 transparent PNGs into ``out_dir``."""
    import resvg_py  # type: ignore[import-not-found]

    entries = load_manifest(manifest_path, local_manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for emoji_name, url in entries.items():
        raw = fetch_url_bytes(url)
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            png_bytes = _resize_png(raw, size=size)
        else:
            svg_text = prepare_svg_dimensions(raw.decode("utf-8"), size=size)
            png_bytes = resvg_py.svg_to_bytes(svg_text, width=size, height=size)
        dest = out_dir / f"{emoji_name}.png"
        dest.write_bytes(png_bytes)
        written.append(dest)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate voice emoji PNGs from JSON manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--local-manifest", type=Path, default=DEFAULT_LOCAL_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    args = parser.parse_args()

    paths = generate_voice_emojis(
        args.out_dir,
        manifest_path=args.manifest,
        local_manifest_path=args.local_manifest,
        size=args.size,
    )
    print(f"Generated {len(paths)} voice emoji PNG(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
