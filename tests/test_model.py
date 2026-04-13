"""Unit tests for the NGramModel class."""
import os
import tempfile

from src.model.ngram_model import NGramModel


def _make_token_file(sentences):
    """Helper: write sentences to a temp file and return its path."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
    for sent in sentences:
        tmp.write(sent + "\n")
    tmp.close()
    return tmp.name


def _build_model(sentences, ngram_order=3, unk_threshold=1):
    """Helper: build a model from a list of sentence strings."""
    path = _make_token_file(sentences)
    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold)
    model.build_vocab(path)
    model.build_counts_and_probabilities(path)
    os.unlink(path)
    return model


SAMPLE = [
    "the cat sat on the mat",
    "the cat sat on the floor",
    "the dog sat on the mat",
    "a cat is a small animal",
    "the cat is on the mat",
]


def test_build_vocab_includes_unk():
    model = _build_model(SAMPLE, unk_threshold=2)
    assert "<UNK>" in model.vocab


def test_build_vocab_replaces_rare_words():
    model = _build_model(SAMPLE, unk_threshold=2)
    # "dog" appears only once -> should NOT be in vocab
    assert "dog" not in model.vocab
    # "the" appears many times -> should be in vocab
    assert "the" in model.vocab


def test_lookup_seen_context_returns_nonempty():
    model = _build_model(SAMPLE, ngram_order=3, unk_threshold=1)
    result = model.lookup(["the", "cat"])
    assert isinstance(result, dict)
    assert len(result) > 0


def test_lookup_unseen_context_falls_back_to_unigram():
    model = _build_model(SAMPLE, ngram_order=3, unk_threshold=1)
    result = model.lookup(["zzz", "qqq"])
    # zzz and qqq are not in vocab but lookup should still return unigrams
    assert isinstance(result, dict)
    assert len(result) > 0


def test_lookup_empty_when_all_orders_fail():
    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.vocab = set()
    model.probabilities = {"1gram": {}, "2gram": {}, "3gram": {}}
    result = model.lookup(["a", "b"])
    assert result == {}


def test_unigram_probabilities_sum_to_one():
    model = _build_model(SAMPLE, ngram_order=3, unk_threshold=1)
    probs = model.probabilities["1gram"]
    total = sum(probs.values())
    assert abs(total - 1.0) < 0.01


def test_bigram_probabilities_sum_to_one_per_context():
    model = _build_model(SAMPLE, ngram_order=3, unk_threshold=1)
    for context, candidates in model.probabilities.get("2gram", {}).items():
        total = sum(candidates.values())
        assert abs(total - 1.0) < 0.01, f"2gram context '{context}' sums to {total}"
