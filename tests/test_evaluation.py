"""Unit tests for the Evaluator class."""
import math
import os
import tempfile

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.evaluation.evaluator import Evaluator


def _build_evaluator():
    """Helper: build a small model and return an Evaluator + eval file path."""
    train_sentences = [
        "the cat sat on the mat",
        "the cat sat on the floor",
        "the dog sat on the mat",
        "a cat is a small animal",
        "the cat is on the mat",
    ]
    eval_sentences = [
        "the cat sat on the floor",
        "a small cat is on the mat",
    ]

    train_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
    for s in train_sentences:
        train_tmp.write(s + "\n")
    train_tmp.close()

    eval_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
    for s in eval_sentences:
        eval_tmp.write(s + "\n")
    eval_tmp.close()

    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.build_vocab(train_tmp.name)
    model.build_counts_and_probabilities(train_tmp.name)
    os.unlink(train_tmp.name)

    normalizer = Normalizer()
    evaluator = Evaluator(model, normalizer)
    return evaluator, eval_tmp.name


def test_score_word_seen_returns_negative_float():
    evaluator, eval_path = _build_evaluator()
    score = evaluator.score_word("cat", ["the"])
    os.unlink(eval_path)
    assert score is not None
    assert isinstance(score, float)
    assert score < 0  # log2 of a probability < 1 is negative


def test_score_word_unseen_returns_none():
    evaluator, eval_path = _build_evaluator()
    # Use a word that definitely has zero probability for this context
    score = evaluator.score_word("xyzzynotaword", ["the"])
    os.unlink(eval_path)
    assert score is None


def test_compute_perplexity_returns_positive_gt_one():
    evaluator, eval_path = _build_evaluator()
    perplexity, evaluated, skipped = evaluator.compute_perplexity(eval_path)
    os.unlink(eval_path)
    assert isinstance(perplexity, float)
    assert perplexity > 1.0
    assert evaluated > 0
