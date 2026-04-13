"""Predictor module for next-word inference.

Accepts a pre-loaded NGramModel and Normalizer via the constructor,
normalizes input text, and returns the top-k predicted next words
sorted by probability. Backoff lookup is delegated to NGramModel.lookup().
"""

import logging

logger = logging.getLogger(__name__)


class Predictor:
    """Accepts a pre-loaded NGramModel and Normalizer, returns top-k predicted next words.

    Attributes:
        model: A loaded NGramModel instance.
        normalizer: A Normalizer instance for consistent text normalization.
    """

    def __init__(self, model, normalizer):
        """Accept a pre-loaded NGramModel and Normalizer instance.

        Parameters:
            model: A loaded NGramModel instance with probabilities available.
            normalizer: A Normalizer instance.
        """
        self.model = model
        self.normalizer = normalizer

    def normalize(self, text):
        """Normalize input text and extract the last NGRAM_ORDER-1 words as context.

        Parameters:
            text (str): Raw user input string.

        Returns:
            list[str]: The last (ngram_order - 1) words from the normalized input.
        """
        normalized = self.normalizer.normalize(text)
        words = normalized.split()
        context_length = self.model.ngram_order - 1
        context = words[-context_length:] if words else []
        logger.debug("Normalized '%s' -> context %s", text, context)
        return context

    def map_oov(self, context):
        """Replace out-of-vocabulary words in the context with <UNK>.

        Parameters:
            context (list[str]): List of context words.

        Returns:
            list[str]: Context with OOV words replaced by <UNK>.
        """
        mapped = []
        for w in context:
            if w in self.model.vocab:
                mapped.append(w)
            else:
                logger.warning("OOV word encountered: %s", w)
                mapped.append("<UNK>")
        return mapped

    def predict_next(self, text, k):
        """Orchestrate normalize -> map_oov -> NGramModel.lookup() -> return top-k words.

        Parameters:
            text (str): Raw user input string.
            k (int): Number of top predictions to return.

        Returns:
            list[str]: Top-k predicted words sorted by probability (highest first).

        Raises:
            ValueError: If input text is empty.
        """
        if not text or not text.strip():
            logger.error("Empty input received")
            raise ValueError("Input text is empty. Please type at least one word.")

        context = self.normalize(text)
        if not context:
            return []
        context = self.map_oov(context)
        candidates = self.model.lookup(context)
        if not candidates:
            logger.info("No predictions found for context %s", context)
            return []
        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        predictions = [word for word, prob in sorted_candidates[:k]]
        logger.debug("Predictions for '%s': %s", text, predictions)
        return predictions


def main():
    """Entry point for running the predictor module standalone."""
    import os
    from dotenv import load_dotenv
    from src.data_prep.normalizer import Normalizer
    from src.model.ngram_model import NGramModel

    load_dotenv("config/.env", override=True)
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    model_path = os.getenv("MODEL")
    vocab_path = os.getenv("VOCAB")
    ngram_order = int(os.getenv("NGRAM_ORDER", "4"))
    unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))
    top_k = int(os.getenv("TOP_K", "3"))

    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold)
    model.load(model_path, vocab_path)

    normalizer = Normalizer()
    predictor = Predictor(model, normalizer)

    text = "holmes looked at"
    print(f"Input: {text}")
    print(f"Predictions: {predictor.predict_next(text, top_k)}")


if __name__ == "__main__":
    main()
