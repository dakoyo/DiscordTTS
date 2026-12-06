"""Lightweight link content fetching (HTML/FxTwitter/YouTube) and Groq summarization."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import aiohttp

logger = logging.getLogger(__name__)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FXTWITTER_API_URL = "https://api.fxtwitter.com/{user}/status/{tweet_id}"
YOUTUBE_OEMBED_URL = "https://www.youtube.com/oembed"

MAX_HTML_BYTES = 131_072
MAX_BODY_CHARS = 1500
MAX_REDIRECTS = 3

_SKIP_HOSTS = frozenset(
    {
        "cdn.discordapp.com",
        "media.discordapp.net",
        "tenor.com",
        "media.tenor.com",
        "giphy.com",
        "i.imgur.com",
        "gyazo.com",
    }
)
_SKIP_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".mp4",
    ".mov",
    ".webm",
    ".mp3",
    ".wav",
    ".ogg",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".exe",
    ".dmg",
)
_X_HOSTS = frozenset(
    {
        "x.com",
        "www.x.com",
        "mobile.x.com",
        "twitter.com",
        "www.twitter.com",
        "mobile.twitter.com",
        "fxtwitter.com",
        "www.fxtwitter.com",
        "vxtwitter.com",
        "www.vxtwitter.com",
        "fixupx.com",
        "www.fixupx.com",
    }
)
_X_USER_STATUS_RE = re.compile(r"^/(?P<user>[A-Za-z0-9_]+)/status/(?P<id>\d+)")
_X_WEB_STATUS_RE = re.compile(r"^/i/web/status/(?P<id>\d+)")
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")
_MARKDOWN_DECORATION_RE = re.compile(r"[*`#「」『』\"'<>]")

_SYSTEM_PROMPT = (
    "あなたはDiscordの音声読み上げBotの要約アシスタントです。\n"
    "与えられたリンク先の内容から、聞いてすぐ分かる超短い日本語の要約を1文だけ作ってください。\n"
    "制約:\n"
    "- 15〜35文字程度の自然な話し言葉の日本語にする\n"
    "- 「〇〇についてのニュース」「〇〇の投稿」「〇〇の動画」のように名詞止めまたは短い文にする\n"
    "- 「リンク、」などの接頭辞、カギ括弧、記号、絵文字、URL、Markdownは含めない\n"
    "- 要約のみを出力し、前置きや説明は一切書かない"
)


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """Extracted lightweight metadata and text snippet for a URL."""

    kind: str
    title: str
    text: str
    author: str = ""


def parse_x_status_url(url: str) -> tuple[str, str] | None:
    """Return ``(screen_name, status_id)`` if ``url`` points to an X/Twitter post."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host not in _X_HOSTS:
        return None
    match = _X_USER_STATUS_RE.match(parsed.path)
    if match:
        return match.group("user"), match.group("id")
    web_match = _X_WEB_STATUS_RE.match(parsed.path)
    if web_match:
        return "i", web_match.group("id")
    return None


def is_youtube_url(url: str) -> bool:
    """Return True if ``url`` points to a watchable YouTube video or short."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return False
    if host in {"youtu.be", "www.youtu.be"}:
        return bool(parsed.path.strip("/"))
    return parsed.path.startswith(("/watch", "/shorts/", "/live/"))


def should_skip_url(url: str) -> bool:
    """Return True for CDN media hosts and non-HTML binary extensions."""
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return True
    host = (parsed.hostname or "").lower()
    if host in _SKIP_HOSTS:
        return True
    lowered_path = parsed.path.lower()
    return lowered_path.endswith(_SKIP_EXTENSIONS)


def is_reasoning_model(model: str) -> bool:
    """Return True when ``model`` is a Groq reasoning model requiring extra completion tokens."""
    lowered = model.lower()
    return any(token in lowered for token in ("gpt-oss", "qwen3", "deepseek-r1"))


async def is_safe_public_url(
    url: str,
    *,
    resolver: Callable[[str, int], Awaitable[SequenceLike]] | None = None,
) -> bool:
    """Validate that ``url`` resolves exclusively to globally routable public IPs."""
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False

    host = parsed.hostname.lower().rstrip(".")
    if not host or host == "localhost" or host.endswith((".local", ".internal")):
        return False

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    try:
        ip_literal = ipaddress.ip_address(host.split("%", 1)[0])
        return bool(ip_literal.is_global and not ip_literal.is_private)
    except ValueError:
        pass

    try:
        if resolver is not None:
            infos = await resolver(host, port)
        else:
            loop = asyncio.get_running_loop()
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False

    if not infos:
        return False

    for info in infos:
        addr_tuple = info[4]
        if not addr_tuple:
            return False
        ip_str = str(addr_tuple[0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if not ip.is_global or ip.is_private:
            return False

    return True


SequenceLike = Any


class _LightweightHTMLParser(HTMLParser):
    """Stdlib HTML parser extracting title, OGP metadata, and leading visible body text."""

    _IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "header", "footer"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.og_title: str = ""
        self.og_description: str = ""
        self.meta_description: str = ""
        self.body_parts: list[str] = []
        self._body_chars = 0
        self._in_title = False
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "title":
            self._in_title = True
        elif lower in self._IGNORED_TAGS:
            self._ignored_depth += 1
        elif lower == "meta":
            attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
            prop = attr_map.get("property", "").lower()
            name = attr_map.get("name", "").lower()
            content = attr_map.get("content", "")
            if not content:
                return
            if prop == "og:title" and not self.og_title:
                self.og_title = content
            elif prop == "og:description" and not self.og_description:
                self.og_description = content
            elif name == "description" and not self.meta_description:
                self.meta_description = content

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower == "title":
            self._in_title = False
        elif lower in self._IGNORED_TAGS and self._ignored_depth > 0:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        cleaned = _WHITESPACE_RE.sub(" ", data).strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
            return
        if self._ignored_depth > 0 or self._body_chars >= MAX_BODY_CHARS:
            return
        remaining = MAX_BODY_CHARS - self._body_chars
        snippet = cleaned[:remaining]
        self.body_parts.append(snippet)
        self._body_chars += len(snippet) + 1


def _clean_summary_text(raw: str, *, max_chars: int = 60) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", raw).strip()
    collapsed = _MARKDOWN_DECORATION_RE.sub("", collapsed).strip()
    if collapsed.startswith("リンク、"):
        collapsed = collapsed.removeprefix("リンク、").strip()
    elif collapsed.startswith("リンク:"):
        collapsed = collapsed.removeprefix("リンク:").strip()
    if len(collapsed) > max_chars:
        collapsed = collapsed[:max_chars].rstrip("、。")
    return collapsed


def _format_spoken_link(summary: str) -> str:
    return f"リンク、{summary}"


class LinkSummarizer:
    """Fetches URL previews/posts and generates brief spoken summaries via Groq."""

    def __init__(
        self,
        *,
        groq_api_key: str = "",
        groq_model: str = DEFAULT_GROQ_MODEL,
        fetch_timeout: float = 4.0,
        groq_timeout: float = 8.0,
        cache_ttl: float = 600.0,
        cache_max_size: int = 128,
        session: aiohttp.ClientSession | None = None,
        url_validator: Callable[[str], Awaitable[bool]] | None = None,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._groq_api_key = groq_api_key.strip()
        self._groq_model = groq_model.strip() or DEFAULT_GROQ_MODEL
        self._fetch_timeout = fetch_timeout
        self._groq_timeout = groq_timeout
        self._cache_ttl = cache_ttl
        self._cache_max_size = max(1, cache_max_size)
        self._session = session
        self._owns_session = session is None
        self._url_validator = url_validator or is_safe_public_url
        self._now_fn = now_fn
        self._cache: dict[str, tuple[float, str]] = {}

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def summarize_url(self, url: str) -> str | None:
        """Fetch and summarize ``url`` into a brief Japanese spoken phrase."""
        if should_skip_url(url):
            return None

        now = self._now_fn()
        cached = self._cache.get(url)
        if cached is not None:
            expires_at, value = cached
            if now < expires_at:
                return value
            self._cache.pop(url, None)

        fetched = await self._fetch_url(url)
        if fetched is None:
            return None

        spoken: str | None = None
        if self._groq_api_key:
            summary = await self._summarize_with_groq(fetched)
            if summary:
                spoken = _format_spoken_link(summary)

        if spoken is None and fetched.title:
            short_title = _clean_summary_text(fetched.title, max_chars=40)
            if short_title:
                spoken = _format_spoken_link(short_title)

        if spoken is not None:
            self._store_cache(url, spoken)
        return spoken

    def _store_cache(self, url: str, value: str) -> None:
        if len(self._cache) >= self._cache_max_size:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
        self._cache[url] = (self._now_fn() + self._cache_ttl, value)

    async def _fetch_url(self, url: str) -> FetchedPage | None:
        x_target = parse_x_status_url(url)
        if x_target is not None:
            user, tweet_id = x_target
            return await self._fetch_x_post(user, tweet_id)

        if is_youtube_url(url):
            yt = await self._fetch_youtube(url)
            if yt is not None:
                return yt

        return await self._fetch_html_page(url)

    async def _fetch_x_post(self, user: str, tweet_id: str) -> FetchedPage | None:
        session = self._get_session()
        api_url = FXTWITTER_API_URL.format(user=user, tweet_id=tweet_id)
        try:
            async with asyncio.timeout(self._fetch_timeout):
                async with session.get(api_url) as response:
                    if response.status != 200:
                        return None
                    data = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
            logger.debug("FxTwitter fetch failed for %s/%s: %s", user, tweet_id, exc)
            return None

        if not isinstance(data, dict):
            return None
        tweet = data.get("tweet")
        if not isinstance(tweet, dict):
            return None

        author_obj = tweet.get("author")
        author_name = ""
        if isinstance(author_obj, dict):
            author_name = str(author_obj.get("name") or author_obj.get("screen_name") or "").strip()

        parts: list[str] = []
        body = str(tweet.get("text") or "").strip()
        if body:
            parts.append(body)

        quote = tweet.get("quote")
        if isinstance(quote, dict):
            quote_text = str(quote.get("text") or "").strip()
            if quote_text:
                parts.append(f"引用: {quote_text}")

        combined = "\n".join(parts).strip()
        if not combined:
            return None

        fallback_title = f"{author_name}の投稿" if author_name else combined[:40]
        return FetchedPage(
            kind="x_post",
            title=fallback_title,
            text=combined[:MAX_BODY_CHARS],
            author=author_name,
        )

    async def _fetch_youtube(self, url: str) -> FetchedPage | None:
        session = self._get_session()
        try:
            async with asyncio.timeout(self._fetch_timeout):
                async with session.get(
                    YOUTUBE_OEMBED_URL,
                    params={"url": url, "format": "json"},
                ) as response:
                    if response.status != 200:
                        return None
                    data = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
            logger.debug("YouTube oEmbed fetch failed for %s: %s", url, exc)
            return None

        if not isinstance(data, dict):
            return None
        title = str(data.get("title") or "").strip()
        author = str(data.get("author_name") or "").strip()
        if not title:
            return None
        text = f"{title}（チャンネル: {author}）" if author else title
        return FetchedPage(kind="youtube", title=title, text=text, author=author)

    async def _fetch_html_page(self, url: str) -> FetchedPage | None:
        session = self._get_session()
        current_url = url
        headers = {
            "User-Agent": "DiscordTTS/0.1 (+link-summarizer)",
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        }

        try:
            async with asyncio.timeout(self._fetch_timeout):
                for _ in range(MAX_REDIRECTS + 1):
                    if not await self._url_validator(current_url):
                        logger.debug("Blocked unsafe URL during fetch: %s", current_url)
                        return None

                    async with session.get(
                        current_url,
                        allow_redirects=False,
                        headers=headers,
                    ) as response:
                        if response.status in {301, 302, 303, 307, 308}:
                            location = response.headers.get("Location")
                            if not location:
                                return None
                            current_url = urljoin(current_url, location)
                            continue

                        if response.status != 200:
                            return None

                        content_type = (response.headers.get("Content-Type") or "").lower()
                        if "text/html" not in content_type and "application/xhtml+xml" not in (
                            content_type
                        ):
                            return None

                        raw_bytes = await _read_limited_bytes(response, MAX_HTML_BYTES)
                        encoding = getattr(response, "charset", None) or "utf-8"
                        html_text = raw_bytes.decode(encoding, errors="replace")
                        break
                else:
                    return None
        except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
            logger.debug("HTML fetch failed for %s: %s", url, exc)
            return None

        parser = _LightweightHTMLParser()
        parser.feed(html_text)
        parser.close()

        title = parser.og_title or " ".join(parser.title_parts).strip()
        desc = parser.og_description or parser.meta_description
        body = " ".join(parser.body_parts).strip()

        text_parts = [p for p in (title, desc, body) if p]
        combined = "\n".join(text_parts).strip()
        if not combined:
            return None

        return FetchedPage(
            kind="webpage",
            title=title or body[:40],
            text=combined[:MAX_BODY_CHARS],
        )

    async def _summarize_with_groq(self, fetched: FetchedPage) -> str | None:
        session = self._get_session()
        lines = [f"種別: {fetched.kind}"]
        if fetched.author:
            lines.append(f"投稿者: {fetched.author}")
        if fetched.title:
            lines.append(f"タイトル: {fetched.title}")
        lines.append(f"内容:\n{fetched.text}")

        payload: dict[str, Any] = {
            "model": self._groq_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": "\n".join(lines)},
            ],
            "max_completion_tokens": 512,
            "temperature": 0.2,
        }
        if is_reasoning_model(self._groq_model):
            payload["reasoning_effort"] = "low"

        headers = {
            "Authorization": f"Bearer {self._groq_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with asyncio.timeout(self._groq_timeout):
                async with session.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status != 200:
                        err_body = await response.read()
                        logger.warning(
                            "Groq API error (status=%s): %s",
                            response.status,
                            err_body[:200],
                        )
                        return None
                    data = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
            logger.warning("Groq API request failed: %s", exc)
            return None

        if not isinstance(data, dict):
            return None
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return None
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return None

        cleaned = _clean_summary_text(content)
        return cleaned or None

    async def close(self) -> None:
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None


async def _read_limited_bytes(response: Any, limit: int) -> bytes:
    content = getattr(response, "content", None)
    if content is not None and hasattr(content, "iter_chunked"):
        chunks: list[bytes] = []
        total = 0
        async for chunk in content.iter_chunked(16_384):
            remaining = limit - total
            if remaining <= 0:
                break
            chunks.append(chunk[:remaining])
            total += min(len(chunk), remaining)
            if total >= limit:
                break
        return b"".join(chunks)

    raw = await response.read()
    return raw[:limit]
