"""NGramModel module for building and querying n-gram language models.

Builds MLE probability tables at all orders from 1 up to NGRAM_ORDER,
provides backoff lookup, and handles save/load of model artifacts.
Optionally supports Laplace (add-one) smoothing.
"""

import json
import logging
import os
from collections import Counter

logger = logging.getLogger(__name__)


class NGramModel:
    """Builds, stores, and exposes n-gram probability tables with backoff lookup
    across all orders from 1 up to ngram_order.

    Attributes:
        ngram_order (int): Maximum n-gram order (e.g. 4 for 4-grams).
        unk_threshold (int): Words appearing fewer than this many times
            are replaced with <UNK>.
        vocab (set): Set of vocabulary words (including <UNK>).
        probabilities (dict): Nested dict keyed by order label (e.g. "1gram").
        smoothing (bool): Whether to apply Laplace add-one smoothing.
    """

    def __init__(self, ngram_order=4, unk_threshold=3, smoothing=False):
        """Initialize the NGramModel.

        Parameters:
            ngram_order (int): Maximum n-gram order.
            unk_threshold (int): Frequency threshold for <UNK> replacement.
            smoothing (bool): Enable Laplace add-one smoothing.
        """
        self.ngram_order = ngram_order
        self.unk_threshold = unk_threshold
        self.smoothing = smoothing
        self.vocab = set()
        self.vocab_list = []
        self.probabilities = {}

    def build_vocab(self, token_file):
        """Build vocabulary from the token file. Replace low-frequency words with <UNK>.

        Parameters:
            token_file (str): Path to the processed tokens file (one sentence per line).
        """
        logger.info("Building vocabulary from %s", token_file)
        word_counts = Counter()
        with open(token_file, "r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                word_counts.update(tokens)

        self.vocab = set()
        for word, count in word_counts.items():
            if count >= self.unk_threshold:
                self.vocab.add(word)
        self.vocab.add("<UNK>")
        self.vocab_list = sorted(self.vocab)
        logger.info("Vocabulary built: %d words (UNK threshold=%d)",
                     len(self.vocab), self.unk_threshold)

    def _replace_unk(self, tokens):
        """Replace out-of-vocabulary tokens with <UNK>.

        Parameters:
            tokens (list[str]): List of word tokens.

        Returns:
            list[str]: Tokens with OOV words replaced by <UNK>.
        """
        return [w if w in self.vocab else "<UNK>" for w in tokens]

    def build_counts_and_probabilities(self, token_file):
        """Count all n-grams at orders 1 through ngram_order and compute MLE probabilities.
        If smoothing is enabled, applies Laplace add-one smoothing.

        Parameters:
            token_file (str): Path to the processed tokens file.
        """
        logger.info("Building counts and probabilities (smoothing=%s)", self.smoothing)

        # Initialize counters for each order
        counts = {}
        for order in range(1, self.ngram_order + 1):
            counts[order] = Counter()

        # Count n-grams
        with open(token_file, "r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                tokens = self._replace_unk(tokens)
                for order in range(1, self.ngram_order + 1):
                    for i in range(len(tokens) - order + 1):
                        ngram = tuple(tokens[i : i + order])
                        counts[order][ngram] += 1

        V = len(self.vocab)

        # Compute probabilities
        self.probabilities = {}

        # Unigram
        total_words = sum(counts[1].values())
        unigram_probs = {}
        for (word,), count in counts[1].items():
            if self.smoothing:
                unigram_probs[word] = (count + 1) / (total_words + V)
            else:
                unigram_probs[word] = count / total_words
        self.probabilities["1gram"] = unigram_probs

        # Higher orders
        for order in range(2, self.ngram_order + 1):
            order_probs = {}
            for ngram, count in counts[order].items():
                context = " ".join(ngram[:-1])
                word = ngram[-1]
                prefix_count = counts[order - 1][ngram[:-1]]
                if prefix_count > 0:
                    if self.smoothing:
                        prob = (count + 1) / (prefix_count + V)
                    else:
                        prob = count / prefix_count
                    if context not in order_probs:
                        order_probs[context] = {}
                    order_probs[context][word] = prob
            self.probabilities[f"{order}gram"] = order_probs

        for order in range(1, self.ngram_order + 1):
            key = f"{order}gram"
            if order == 1:
                n_entries = len(self.probabilities[key])
            else:
                n_entries = sum(len(v) for v in self.probabilities[key].values())
            logger.info("  %s: %d entries", key, n_entries)

    def lookup(self, context):
        """Backoff lookup: try the highest-order context first, fall back to lower orders.

        Parameters:
            context (list[str]): List of context words (already normalized and OOV-mapped).

        Returns:
            dict: {word: probability} from the highest order that matches.
                  Empty dict if no match at any order.
        """
        for order in range(self.ngram_order, 0, -1):
            key = f"{order}gram"
            if order == 1:
                if self.probabilities.get(key):
                    logger.debug("Backoff hit at 1gram")
                    return dict(self.probabilities[key])
            else:
                ctx_words = context[-(order - 1):]
                ctx_key = " ".join(ctx_words)
                if ctx_key in self.probabilities.get(key, {}):
                    logger.debug("Lookup hit at %s for context '%s'", key, ctx_key)
                    return dict(self.probabilities[key][ctx_key])
                logger.debug("Backoff: no match at %s for context '%s'", key, ctx_key)
        return {}

    def save_model(self, model_path):
        """Save all probability tables to model.json.

        Parameters:
            model_path (str): Path to save the model file.
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump(self.probabilities, f, ensure_ascii=False)
        logger.info("Model saved to %s", model_path)

    def save_vocab(self, vocab_path):
        """Save vocabulary list to vocab.json.

        Parameters:
            vocab_path (str): Path to save the vocabulary file.
        """
        os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab_list, f, ensure_ascii=False)
        logger.info("Vocab saved to %s", vocab_path)

    def load(self, model_path, vocab_path):
        """Load model.json and vocab.json into the instance.

        Parameters:
            model_path (str): Path to model.json.
            vocab_path (str): Path to vocab.json.

        Raises:
            FileNotFoundError: If model or vocab file does not exist.
            json.JSONDecodeError: If model or vocab file is malformed.
        """
        try:
            with open(model_path, "r", encoding="utf-8") as f:
                self.probabilities = json.load(f)
        except FileNotFoundError:
            logger.error("model.json not found at %s", model_path)
            raise FileNotFoundError(
                f"model.json not found at {model_path}. Run the Model module first."
            )
        except json.JSONDecodeError:
            logger.error("model.json is malformed at %s", model_path)
            raise json.JSONDecodeError(
                f"model.json is malformed at {model_path}. Re-run the Model module.",
                "", 0
            )

        try:
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab_list = json.load(f)
        except FileNotFoundError:
            logger.error("vocab.json not found at %s", vocab_path)
            raise FileNotFoundError(
                f"vocab.json not found at {vocab_path}. Run the Model module first."
            )

        self.vocab = set(self.vocab_list)

        # Infer ngram_order from loaded model keys
        orders = [int(k.replace("gram", "")) for k in self.probabilities.keys()]
        if orders:
            self.ngram_order = max(orders)
        logger.info("Model loaded: %d vocab words, order=%d",
                     len(self.vocab), self.ngram_order)


def main():
    """Entry point for running the model module standalone."""
    from dotenv import load_dotenv

    load_dotenv("config/.env", override=True)
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    token_file = os.getenv("TRAIN_TOKENS")
    model_path = os.getenv("MODEL")
    vocab_path = os.getenv("VOCAB")
    unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))
    ngram_order = int(os.getenv("NGRAM_ORDER", "4"))
    smoothing = os.getenv("SMOOTHING", "false").lower() == "true"

    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold,
                       smoothing=smoothing)
    model.build_vocab(token_file)
    model.build_counts_and_probabilities(token_file)
    model.save_model(model_path)
    model.save_vocab(vocab_path)


if __name__ == "__main__":
    main()
    model.save_model(model_path)
    model.save_vocab(vocab_path)


if __name__ == "__main__":
    main()
