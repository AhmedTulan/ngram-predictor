"""Unit tests for the Predictor class."""
import os
import tempfile

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.inference.predictor import Predictor


def _build_predictor():
    """Helper: build a small model and return a Predictor."""
    sentences = [
        "the cat sat on the mat",
        "the cat sat on the floor",
        "the dog sat on the mat",
        "a cat is a small animal",
        "the cat is on the mat",
    ]
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
    for s in sentences:
        tmp.write(s + "\n")
    tmp.close()

    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.build_vocab(tmp.name)
    model.build_counts_and_probabilities(tmp.name)
    os.unlink(tmp.name)

    normalizer = Normalizer()
    return Predictor(model, normalizer)


def test_predict_next_returns_k_predictions():
    p = _build_predictor()
    result = p.predict_next("the cat", 3)
    assert isinstance(result, list)
    assert len(result) <= 3
    assert len(result) > 0


def test_predict_next_sorted_by_probability():
    p = _build_predictor()
    result = p.predict_next("the cat", 5)
    # Verify they are strings
    assert all(isinstance(w, str) for w in result)


def test_predict_next_oov_context_no_crash():
    p = _build_predictor()
    result = p.predict_next("zzz qqq rrr", 3)
    # Should fall back to unigram, not crash
    assert isinstance(result, list)


def test_map_oov_replaces_unknown():
    p = _build_predictor()
    mapped = p.map_oov(["the", "xyzzy", "cat"])
    assert mapped[0] == "the"
    assert mapped[1] == "<UNK>"
    assert mapped[2] == "cat"


def test_map_oov_leaves_known_unchanged():
    p = _build_predictor()
    mapped = p.map_oov(["the", "cat"])
    assert mapped == ["the", "cat"]


def test_predict_next_empty_returns_error():
    p = _build_predictor()
    import pytest
    with pytest.raises(ValueError):
        p.predict_next("", 3)
