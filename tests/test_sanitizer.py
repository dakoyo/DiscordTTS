"""Tests for text sanitization before TTS synthesis."""

from discord_tts.tts.sanitizer import sanitize_text


def test_skip_prefix_returns_empty() -> None:
    assert sanitize_text(";これは読まない") == ""
    assert sanitize_text("   ;これも読まない", skip_prefix=";") == ""
    assert sanitize_text("!skip", skip_prefix="!") == ""


def test_url_and_discord_markup_sanitization() -> None:
    assert sanitize_text("見て https://example.com/foo?bar=1 です") == "見て URL省略 です"
    assert sanitize_text("コード ```python\nprint(1)\n``` です") == "コード コード省略 です"
    assert sanitize_text("インライン `foo()` を実行") == "インライン foo() を実行"
    assert sanitize_text("これは ||秘密|| です") == "これは ネタバレ省略 です"


def test_custom_emoji_and_mentions() -> None:
    assert sanitize_text("こんにちは <:wave:123456789> <a:dance:987654321>") == "こんにちは"
    assert sanitize_text("@alice よろしく") == "alice よろしく"


def test_dictionary_overlapping_keys_sorted_by_length() -> None:
    dictionary = {
        "草": "くさ",
        "大草原": "だいそうげん",
    }
    assert sanitize_text("これは大草原と草", dictionary=dictionary) == "これはだいそうげんとくさ"


def test_truncation_appends_suffix() -> None:
    text = "あ" * 150
    result = sanitize_text(text, max_length=120)
    assert result == ("あ" * 120) + "以下略"
