"""Tests for link summarization (HTML/FxTwitter/YouTube/Groq), SSRF guard, and integration."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from discord_tts.audio.player import GuildAudioSession, QueueItem
from discord_tts.cogs.tts_cog import TTSCog
from discord_tts.config import AppConfig
from discord_tts.storage.sqlite import SQLiteStorage
from discord_tts.tts.base import SynthesisRequest, SynthesisResult, TTSEngine, VoiceInfo
from discord_tts.tts.link_summarizer import (
    DEFAULT_GROQ_MODEL,
    GROQ_CHAT_COMPLETIONS_URL,
    MAX_HTML_BYTES,
    YOUTUBE_OEMBED_URL,
    LinkSummarizer,
    is_reasoning_model,
    is_safe_public_url,
    parse_x_status_url,
)
from discord_tts.tts.registry import TTSRegistry
from discord_tts.tts.sanitizer import extract_urls, sanitize_text


class _FakeStreamContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        del size
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        body: bytes = b"",
        chunks: list[bytes] | None = None,
        json_data: Any | None = None,
        headers: dict[str, str] | None = None,
        charset: str = "utf-8",
    ) -> None:
        self.status = status
        self._body = body
        self._json_data = json_data
        self.headers = headers or {}
        self.charset = charset
        if json_data is not None and not body:
            self._body = json.dumps(json_data).encode("utf-8")
        self.content = _FakeStreamContent(chunks if chunks is not None else [self._body])

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb

    async def read(self) -> bytes:
        return self._body

    async def json(self, *, content_type: str | None = None) -> Any:
        del content_type
        if self._json_data is not None:
            return self._json_data
        return json.loads(self._body.decode("utf-8"))


class _FakeSession:
    def __init__(self, handler: Callable[[str, str, dict[str, Any]], _FakeResponse]) -> None:
        self.closed = False
        self._handler = handler
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_redirects: bool = True,
    ) -> _FakeResponse:
        info = {
            "params": params or {},
            "headers": headers or {},
            "allow_redirects": allow_redirects,
        }
        self.calls.append(("GET", url, info))
        return self._handler("GET", url, info)

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
    ) -> _FakeResponse:
        info = {"headers": headers or {}, "json": json or {}}
        self.calls.append(("POST", url, info))
        return self._handler("POST", url, info)


def test_extract_urls_and_sanitize_with_replacements() -> None:
    msg = (
        "これ見て https://news.example.co.jp/article1。 "
        "あとこれも https://other.example.com "
        "`https://inline.example.com` "
        "```\nhttps://codeblock.example.com\n``` "
        "||https://spoiler.example.com||"
    )
    urls = extract_urls(msg)
    assert urls == [
        "https://news.example.co.jp/article1",
        "https://other.example.com",
        "https://inline.example.com",
    ]

    first = urls[0]
    replaced = sanitize_text(
        msg,
        max_length=120,
        url_replacements={first: "リンク、首相が会見したニュース"},
    )
    assert "リンク、首相が会見したニュース" in replaced
    assert "URL省略" in replaced
    assert "news.example.co.jp" not in replaced


async def test_is_safe_public_url() -> None:
    async def _public_resolver(host: str, port: int) -> list[Any]:
        del host, port
        return [(None, None, None, None, ("93.184.216.34", 443))]

    async def _private_resolver(host: str, port: int) -> list[Any]:
        del host, port
        return [(None, None, None, None, ("192.168.1.50", 80))]

    async def _mixed_resolver(host: str, port: int) -> list[Any]:
        del host, port
        return [
            (None, None, None, None, ("93.184.216.34", 80)),
            (None, None, None, None, ("10.0.0.1", 80)),
        ]

    assert await is_safe_public_url("https://example.com/news", resolver=_public_resolver) is True
    assert await is_safe_public_url("https://93.184.216.34/news") is True

    for unsafe in (
        "file:///etc/passwd",
        "http://localhost:8080/admin",
        "http://nas.local/api",
        "http://metadata.internal/",
        "http://127.0.0.1:8000/",
        "http://10.0.0.1/",
        "http://192.168.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
    ):
        assert await is_safe_public_url(unsafe) is False

    assert await is_safe_public_url("https://bad.example.com", resolver=_private_resolver) is False
    assert await is_safe_public_url("https://mix.example.com", resolver=_mixed_resolver) is False


def test_parse_x_status_and_reasoning_model() -> None:
    assert parse_x_status_url("https://x.com/user_1/status/123456") == ("user_1", "123456")
    assert parse_x_status_url("https://twitter.com/user_2/status/789") == ("user_2", "789")
    assert parse_x_status_url("https://fxtwitter.com/i/web/status/555") == ("i", "555")
    assert parse_x_status_url("https://example.com/user/status/1") is None

    assert is_reasoning_model("openai/gpt-oss-120b") is True
    assert is_reasoning_model("llama-3.1-8b-instant") is False


async def test_link_summarizer_fxtwitter_and_groq_gpt_oss_120b() -> None:
    def _handler(method: str, url: str, info: dict[str, Any]) -> _FakeResponse:
        del info
        if method == "GET" and url == "https://api.fxtwitter.com/elonmusk/status/12345":
            return _FakeResponse(
                json_data={
                    "code": 200,
                    "tweet": {
                        "text": "明日のアップデートで新機能を公開します。",
                        "author": {"name": "テスト太郎", "screen_name": "elonmusk"},
                    },
                }
            )
        if method == "POST" and url == GROQ_CHAT_COMPLETIONS_URL:
            return _FakeResponse(
                json_data={
                    "choices": [
                        {"message": {"content": "リンク、テスト太郎の新機能公開の投稿"}}
                    ]
                }
            )
        raise AssertionError(f"Unexpected call: {method} {url}")

    session = _FakeSession(_handler)
    summarizer = LinkSummarizer(
        groq_api_key="gsk_test_key",
        groq_model=DEFAULT_GROQ_MODEL,
        session=session,  # type: ignore[arg-type]
    )
    summary = await summarizer.summarize_url("https://x.com/elonmusk/status/12345")
    assert summary == "リンク、テスト太郎の新機能公開の投稿"

    groq_calls = [c for c in session.calls if c[0] == "POST"]
    assert len(groq_calls) == 1
    _, _, info = groq_calls[0]
    assert info["headers"]["Authorization"] == "Bearer gsk_test_key"
    payload = info["json"]
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["reasoning_effort"] == "low"
    assert payload["max_completion_tokens"] == 512


async def test_link_summarizer_youtube_oembed() -> None:
    def _handler(method: str, url: str, info: dict[str, Any]) -> _FakeResponse:
        if method == "GET" and url == YOUTUBE_OEMBED_URL:
            assert info["params"]["url"] == "https://youtu.be/abc123"
            return _FakeResponse(
                json_data={"title": "Python入門解説", "author_name": "DevChannel"}
            )
        if method == "POST" and url == GROQ_CHAT_COMPLETIONS_URL:
            return _FakeResponse(
                json_data={"choices": [{"message": {"content": "Python入門の解説動画"}}]}
            )
        raise AssertionError(f"Unexpected call: {method} {url}")

    summarizer = LinkSummarizer(
        groq_api_key="gsk_test",
        session=_FakeSession(_handler),  # type: ignore[arg-type]
    )
    res = await summarizer.summarize_url("https://youtu.be/abc123")
    assert res == "リンク、Python入門の解説動画"


async def test_link_summarizer_html_extraction_redirect_ssrf_and_skip() -> None:
    html_body = (
        "<html><head><title>国会ニュース</title>"
        '<meta property="og:description" content="総理大臣が新政策を発表">'
        "<script>alert('ignore me')</script>"
        "<style>.hidden{display:none}</style>"
        "</head><body><nav>メニュー</nav><main><p>会見で方針を示した。</p></main></body></html>"
    ).encode()

    # Ensure large HTML streams stop at MAX_HTML_BYTES cleanly
    giant_tail = b"A" * (MAX_HTML_BYTES + 10_000)

    async def _allow_example(url: str) -> bool:
        return "internal.local" not in url

    def _handler(method: str, url: str, info: dict[str, Any]) -> _FakeResponse:
        del method, info
        if url == "https://news.example.co.jp/top":
            return _FakeResponse(
                chunks=[html_body, giant_tail],
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        if url == "https://news.example.co.jp/redirect-evil":
            return _FakeResponse(
                status=302,
                headers={"Location": "http://internal.local/secret"},
            )
        if url == GROQ_CHAT_COMPLETIONS_URL:
            return _FakeResponse(
                json_data={
                    "choices": [{"message": {"content": "総理大臣が新政策を発表したニュース"}}]
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")

    session = _FakeSession(_handler)
    summarizer = LinkSummarizer(
        groq_api_key="gsk_test",
        session=session,  # type: ignore[arg-type]
        url_validator=_allow_example,
    )

    # CDN / image skipped with zero HTTP calls
    cdn_url = "https://cdn.discordapp.com/attachments/1/2/pic.png"
    assert await summarizer.summarize_url(cdn_url) is None
    assert await summarizer.summarize_url("https://example.com/archive.zip") is None
    assert session.calls == []

    # Valid HTML extracted (script/style excluded) and summarized
    res = await summarizer.summarize_url("https://news.example.co.jp/top")
    assert res == "リンク、総理大臣が新政策を発表したニュース"
    groq_payload = session.calls[-1][2]["json"]["messages"][1]["content"]
    assert "alert" not in groq_payload
    assert "国会ニュース" in groq_payload
    assert "会見で方針を示した" in groq_payload

    # Redirect to unsafe URL blocked
    assert await summarizer.summarize_url("https://news.example.co.jp/redirect-evil") is None


async def test_link_summarizer_groq_error_fallback_and_cache() -> None:
    now_value = 100.0
    fetch_count = 0

    def _handler(method: str, url: str, info: dict[str, Any]) -> _FakeResponse:
        nonlocal fetch_count
        del method, info
        if url == "https://example.com/post":
            fetch_count += 1
            return _FakeResponse(
                body="<html><head><title>重要なお知らせ</title></head><body>本文</body></html>".encode(),
                headers={"Content-Type": "text/html"},
            )
        if url == GROQ_CHAT_COMPLETIONS_URL:
            return _FakeResponse(status=429, body=b"rate limited")
        raise AssertionError(f"Unexpected URL: {url}")

    async def _always_safe(url: str) -> bool:
        del url
        return True

    summarizer = LinkSummarizer(
        groq_api_key="gsk_test",
        cache_ttl=60.0,
        session=_FakeSession(_handler),  # type: ignore[arg-type]
        url_validator=_always_safe,
        now_fn=lambda: now_value,
    )

    # Groq 429 falls back cleanly to HTML <title>
    assert await summarizer.summarize_url("https://example.com/post") == "リンク、重要なお知らせ"
    assert fetch_count == 1

    # Second call within TTL uses cache
    assert await summarizer.summarize_url("https://example.com/post") == "リンク、重要なお知らせ"
    assert fetch_count == 1

    # Expired TTL fetches again
    now_value = 200.0
    assert await summarizer.summarize_url("https://example.com/post") == "リンク、重要なお知らせ"
    assert fetch_count == 2


async def test_player_text_resolver_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeFFmpegPCMAudio:
        def __init__(self, source: str, **kwargs: Any) -> None:
            del kwargs
            self.path = source

    class _FakeVolumeTransformer:
        def __init__(self, original: Any, *, volume: float) -> None:
            self.original = original
            self.volume = volume

    monkeypatch.setattr("discord_tts.audio.player.discord.FFmpegPCMAudio", _FakeFFmpegPCMAudio)
    monkeypatch.setattr(
        "discord_tts.audio.player.discord.PCMVolumeTransformer",
        _FakeVolumeTransformer,
    )

    class _RecordingEngine(TTSEngine):
        def __init__(self) -> None:
            self.texts: list[str] = []

        @property
        def engine_id(self) -> str:
            return "fake"

        @property
        def display_name(self) -> str:
            return "Fake"

        @property
        def default_voice_id(self) -> str:
            return "v"

        async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
            self.texts.append(request.text)
            return SynthesisResult(audio_bytes=b"ok", audio_format="mp3")

        async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
            del language
            return []

    class _InstantVC:
        def is_connected(self) -> bool:
            return True

        def is_playing(self) -> bool:
            return False

        def is_paused(self) -> bool:
            return False

        def play(self, source: Any, *, after: Callable[[Exception | None], None]) -> None:
            del source
            after(None)

        def stop(self) -> None:
            pass

    engine = _RecordingEngine()
    registry = TTSRegistry()
    registry.register(engine, default=True)
    session = GuildAudioSession(
        guild_id=1,
        text_channel_id=2,
        voice_client=_InstantVC(),  # type: ignore[arg-type]
        registry=registry,
    )

    resolver_started = asyncio.Event()
    release_cancelled = asyncio.Event()

    async def _slow_resolver() -> str:
        resolver_started.set()
        await release_cancelled.wait()
        return "キャンセルされるはず"

    async def _fast_resolver() -> str:
        return "リンク、解決済みニュース"

    session.enqueue(
        QueueItem(
            text="URL省略",
            engine_id="fake",
            voice_id="v",
            message_id=901,
            text_resolver=_slow_resolver,
        )
    )
    session.enqueue(
        QueueItem(
            text="URL省略",
            engine_id="fake",
            voice_id="v",
            message_id=902,
            text_resolver=_fast_resolver,
        )
    )

    await asyncio.wait_for(resolver_started.wait(), timeout=2.0)
    assert session.cancel_message(901) is True

    await asyncio.wait_for(session._queue.join(), timeout=2.0)
    assert engine.texts == ["リンク、解決済みニュース"]
    await session.stop()


async def test_sqlite_summarize_urls_migration_and_cog_on_message(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE guild_settings (
            guild_id INTEGER PRIMARY KEY,
            default_engine TEXT NOT NULL,
            default_voice TEXT NOT NULL,
            speed REAL NOT NULL DEFAULT 1.0,
            pitch REAL NOT NULL DEFAULT 0.0,
            volume REAL NOT NULL DEFAULT 1.0,
            read_username INTEGER NOT NULL DEFAULT 0,
            read_join_leave INTEGER NOT NULL DEFAULT 1,
            max_length INTEGER NOT NULL DEFAULT 120
        )
        """
    )
    conn.execute(
        "INSERT INTO guild_settings (guild_id, default_engine, default_voice) "
        "VALUES (1, 'edge', 'ja-JP-NanamiNeural')"
    )
    conn.commit()
    conn.close()

    storage = SQLiteStorage(db_path)
    migrated = storage.get_guild_settings(1)
    assert migrated.summarize_urls is True

    updated = storage.update_guild_settings(1, summarize_urls=False)
    assert updated.summarize_urls is False
    assert storage.get_guild_settings(1).summarize_urls is False

    # Verify config parsing
    assert AppConfig(discord_token="t").groq_model == "openai/gpt-oss-120b"

    # Verify cog attaches text_resolver only when summarize_urls is True
    enqueued_items: list[QueueItem] = []

    class _CaptureSession:
        text_channel_id = 10

        def enqueue(self, item: QueueItem) -> bool:
            enqueued_items.append(item)
            return True

    registry = TTSRegistry()

    class _StubEngine(TTSEngine):
        @property
        def engine_id(self) -> str:
            return "edge"

        @property
        def display_name(self) -> str:
            return "Edge"

        @property
        def default_voice_id(self) -> str:
            return "ja-JP-NanamiNeural"

        async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
            del request
            return SynthesisResult(audio_bytes=b"", audio_format="mp3")

        async def list_voices(self, language: str | None = None) -> list[VoiceInfo]:
            del language
            return []

    registry.register(_StubEngine(), default=True)
    summarizer = SimpleNamespace(
        summarize_url=lambda url: _async_return(f"リンク、要約({url})")
    )
    voice_mgr = SimpleNamespace(get_session=lambda gid: _CaptureSession() if gid == 1 else None)
    bot = SimpleNamespace(
        user=None,
        storage=storage,
        tts_registry=registry,
        voice_manager=voice_mgr,
        config=SimpleNamespace(skip_prefix=";"),
        loading_emoji=None,
        link_summarizer=summarizer,
    )
    cog = TTSCog(bot, auto_join_delay=0.0)  # type: ignore[arg-type]

    msg = SimpleNamespace(
        id=11,
        guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=10),
        author=SimpleNamespace(id=20, bot=False, display_name="太郎"),
        clean_content="確認して https://news.example.co.jp/1",
        attachments=[],
        stickers=[],
    )

    # summarize_urls=False -> no text_resolver
    await cog.on_message(msg)  # type: ignore[arg-type]
    assert enqueued_items[-1].text_resolver is None

    # summarize_urls=True -> text_resolver resolves summary + preserves surrounding text
    storage.update_guild_settings(1, summarize_urls=True)
    await cog.on_message(msg)  # type: ignore[arg-type]
    resolver = enqueued_items[-1].text_resolver
    assert resolver is not None
    assert await resolver() == "確認して リンク、要約(https://news.example.co.jp/1)"
    storage.close()


async def _async_return(value: str) -> str:
    return value
