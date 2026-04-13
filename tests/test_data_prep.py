"""Unit tests for the Normalizer class."""
from src.data_prep.normalizer import Normalizer


def test_normalize_lowercases():
    n = Normalizer()
    assert n.normalize("HELLO WORLD") == "hello world"


def test_normalize_removes_punctuation():
    n = Normalizer()
    result = n.normalize("hello, world!")
    assert "," not in result
    assert "!" not in result
    assert "hello" in result


def test_normalize_removes_numbers():
    n = Normalizer()
    result = n.normalize("chapter 3 begins")
    assert "3" not in result
    assert "chapter" in result


def test_normalize_strips_whitespace():
    n = Normalizer()
    result = n.normalize("  hello   world  ")
    assert result == "hello world"


def test_normalize_all_steps_combined():
    n = Normalizer()
    result = n.normalize("  Holmes Said, 'Watson! Chapter 3.'  ")
    assert result == "holmes said watson chapter"


def test_strip_gutenberg_removes_header_footer():
    n = Normalizer()
    text = (
        "Some preamble\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Actual book content here.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Some footer"
    )
    result = n.strip_gutenberg(text)
    assert "Actual book content here." in result
    assert "Some preamble" not in result
    assert "Some footer" not in result


def test_sentence_tokenize_returns_list():
    n = Normalizer()
    result = n.sentence_tokenize("hello there. how are you.")
    assert isinstance(result, list)
    assert len(result) >= 1


def test_word_tokenize_returns_list_of_strings():
    n = Normalizer()
    result = n.word_tokenize("hello world")
    assert isinstance(result, list)
    assert all(isinstance(tok, str) for tok in result)
    assert len(result) > 0
    assert "" not in result
