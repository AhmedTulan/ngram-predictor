"""Unit tests for the PredictorUI class."""
import os
import tempfile

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.inference.predictor import Predictor
from src.ui.app import PredictorUI


def _build_ui():
    """Helper: build a small model and return a PredictorUI."""
    sentences = [
        "the cat sat on the mat",
        "the cat sat on the floor",
        "the dog sat on the mat",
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
    predictor = Predictor(model, normalizer)
    return PredictorUI(predictor)


def test_get_predictions_returns_list_of_strings():
    ui = _build_ui()
    result = ui.get_predictions("the cat", 3)
    assert isinstance(result, list)
    assert all(isinstance(w, str) for w in result)


def test_get_predictions_empty_input_no_crash():
    ui = _build_ui()
    result = ui.get_predictions("", 3)
    assert result == []


def test_get_predictions_whitespace_only():
    ui = _build_ui()
    result = ui.get_predictions("   ", 3)
    assert result == []
