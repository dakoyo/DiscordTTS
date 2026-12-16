"""Text sanitization and normalization before TTS synthesis."""

from __future__ import annotations

import re
from collections.abc import Mapping

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_SPOILER_RE = re.compile(r"\|\|[\s\S]*?\|\|")
_URL_RE = re.compile(r"https?://\S+")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:[a-zA-Z0-9_]+:\d+>")
_MENTION_PREFIX_RE = re.compile(r"(?<!\S)@(?=\S)")
_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_URL_PUNCT = ">)]」』、。.,"


def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP(S) URLs outside code blocks and spoilers in appearance order."""
    if not text:
        return []
    stripped = _FENCED_CODE_RE.sub(" ", text)
    stripped = _INLINE_CODE_RE.sub(r"\1", stripped)
    stripped = _SPOILER_RE.sub(" ", stripped)
    urls: list[str] = []
    for raw in _URL_RE.findall(stripped):
        cleaned = raw.rstrip(_TRAILING_URL_PUNCT)
        if cleaned:
            urls.append(cleaned)
    return list(dict.fromkeys(urls))


def apply_dictionary(text: str, dictionary: Mapping[str, str] | None) -> str:
    """Apply reading substitutions in descending order of word length."""
    if dictionary:
        for word in sorted(dictionary, key=len, reverse=True):
            if word:
                text = text.replace(word, dictionary[word])
    return text


def sanitize_text(
    text: str,
    *,
    max_length: int = 120,
    dictionary: dict[str, str] | None = None,
    skip_prefix: str = ";",
    url_replacements: Mapping[str, str] | None = None,
) -> str:
    """Normalize Discord message text for natural spoken output.

    Returns an empty string when the message should be skipped (for example,
    when it starts with ``skip_prefix`` or contains no speakable content).
    """
    if not text:
        return ""

    if skip_prefix and text.lstrip().startswith(skip_prefix):
        return ""

    cleaned = _FENCED_CODE_RE.sub(" コード省略 ", text)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _SPOILER_RE.sub(" ネタバレ省略 ", cleaned)
    if url_replacements:

        def _replace_url(match: re.Match[str]) -> str:
            raw = match.group(0)
            trimmed = raw.rstrip(_TRAILING_URL_PUNCT)
            replacement = url_replacements.get(raw) or url_replacements.get(trimmed)
            if replacement:
                return f" {replacement} "
            return " URL省略 "

        cleaned = _URL_RE.sub(_replace_url, cleaned)
    else:
        cleaned = _URL_RE.sub(" URL省略 ", cleaned)
    cleaned = _CUSTOM_EMOJI_RE.sub("", cleaned)
    cleaned = _MENTION_PREFIX_RE.sub("", cleaned)

    cleaned = apply_dictionary(cleaned, dictionary)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    if max_length > 0 and len(cleaned) > max_length:
        cleaned = f"{cleaned[:max_length]}以下略"

    return cleaned
