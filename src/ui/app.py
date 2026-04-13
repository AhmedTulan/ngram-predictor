"""Streamlit UI for the N-Gram Predictor (extra credit).

Provides a browser-based interface for the predictor alongside the CLI.
"""

import logging
import os
import sys

import streamlit as st
from dotenv import load_dotenv

# Add project root to path so imports work when run via streamlit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.inference.predictor import Predictor

logger = logging.getLogger(__name__)


class PredictorUI:
    """Browser-based interface for the N-Gram next-word predictor.

    Attributes:
        predictor: A Predictor instance with a loaded model.
    """

    def __init__(self, predictor):
        """Accept a Predictor instance.

        Parameters:
            predictor (Predictor): A fully initialized Predictor.
        """
        self.predictor = predictor

    def get_predictions(self, text, k=3):
        """Get predictions for the given input text.

        Parameters:
            text (str): User input string.
            k (int): Number of top predictions to return.

        Returns:
            list[str]: Top-k predicted next words.
        """
        if not text or not text.strip():
            return []
        try:
            return self.predictor.predict_next(text, k)
        except ValueError:
            return []

    def run(self):
        """Launch the Streamlit UI."""
        st.set_page_config(page_title="N-Gram Predictor", page_icon="📖")
        st.title("📖 N-Gram Next-Word Predictor")
        st.markdown("Trained on four Sherlock Holmes novels by Arthur Conan Doyle.")

        text = st.text_input("Type a phrase:", placeholder="the game is")

        col1, col2 = st.columns([1, 3])
        with col1:
            k = st.number_input("Top-K", min_value=1, max_value=20, value=3)

        if text:
            predictions = self.get_predictions(text, k)
            if predictions:
                st.subheader("Predictions")
                for i, word in enumerate(predictions, 1):
                    st.markdown(f"**{i}.** `{word}`")
            else:
                st.warning("No predictions found.")

        st.markdown("---")
        st.caption("N-Gram model with stupid backoff · ADI Egypt AI Training Program")


def main():
    """Entry point for running the Streamlit UI."""
    load_dotenv("config/.env", override=True)
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    model_path = os.getenv("MODEL")
    vocab_path = os.getenv("VOCAB")
    ngram_order = int(os.getenv("NGRAM_ORDER", "4"))
    unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))

    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold)
    model.load(model_path, vocab_path)
    normalizer = Normalizer()
    predictor = Predictor(model, normalizer)

    ui = PredictorUI(predictor)
    ui.run()


if __name__ == "__main__":
    main()
