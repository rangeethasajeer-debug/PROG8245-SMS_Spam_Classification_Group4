"""Unit tests for TextPreprocessor and get_stop_words.  Owner: Member A"""
from src.data_processing import TextPreprocessor, get_stop_words


def test_placeholder_tokens():
    p = TextPreprocessor()
    out = p.clean("WIN £100! Call 08712345678 or visit www.win.co.uk now, 2 days left")
    assert "moneytoken" in out and "phonetoken" in out and "urltoken" in out and "numtoken" in out
    assert out == out.lower()


def test_html_entities_and_punctuation_removed():
    assert TextPreprocessor().clean("I'm &lt;#&gt; mins away!!") == "i m mins away"


def test_stop_words_keep_spam_cues():
    sw = set(get_stop_words())
    assert {"call", "now", "please", "get", "find"}.isdisjoint(sw)
    assert {"ll", "ve", "re", "the"} <= sw
