"""Model Evaluator module (extra credit).

Computes perplexity on a held-out evaluation corpus using the trained
NGramModel with backoff lookup.
"""

import logging
import math

logger = logging.getLogger(__name__)


class Evaluator:
    """Computes perplexity on a held-out evaluation corpus.

    Attributes:
        model: A loaded NGramModel instance.
        normalizer: A Normalizer instance.
    """

    def __init__(self, model, normalizer):
        """Accept a pre-loaded NGramModel and Normalizer instance.

        Parameters:
            model: A loaded NGramModel instance with probabilities available.
            normalizer: A Normalizer instance.
        """
        self.model = model
        self.normalizer = normalizer

    def score_word(self, word, context):
        """Return log2 P(word | context) via NGramModel.lookup().

        Parameters:
            word (str): The target word to score.
            context (list[str]): The context words preceding the target.

        Returns:
            float or None: log2 probability, or None if zero probability at all orders.
        """
        candidates = self.model.lookup(context)
        if word in candidates and candidates[word] > 0:
            return math.log2(candidates[word])
        return None

    def compute_perplexity(self, eval_file):
        """Compute perplexity over the full eval corpus.

        Parameters:
            eval_file (str): Path to the processed eval tokens file.

        Returns:
            tuple: (perplexity, words_evaluated, words_skipped)
        """
        logger.info("Computing perplexity on %s", eval_file)
        total_log_prob = 0.0
        words_evaluated = 0
        words_skipped = 0

        with open(eval_file, "r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                # Map OOV words to <UNK>
                tokens = [w if w in self.model.vocab else "<UNK>" for w in tokens]

                for i in range(1, len(tokens)):
                    word = tokens[i]
                    # Context is up to (ngram_order - 1) preceding words
                    start = max(0, i - (self.model.ngram_order - 1))
                    context = tokens[start:i]

                    score = self.score_word(word, context)
                    if score is not None:
                        total_log_prob += score
                        words_evaluated += 1
                    else:
                        words_skipped += 1

        if words_evaluated == 0:
            logger.error("No words evaluated — cannot compute perplexity")
            return float("inf"), 0, words_skipped

        cross_entropy = -total_log_prob / words_evaluated
        perplexity = 2 ** cross_entropy

        total_words = words_evaluated + words_skipped
        skip_ratio = words_skipped / total_words if total_words > 0 else 0
        if skip_ratio > 0.2:
            logger.warning(
                "More than 20%% of words skipped (%d/%d = %.1f%%)",
                words_skipped, total_words, skip_ratio * 100,
            )

        return perplexity, words_evaluated, words_skipped

    def run(self, eval_file):
        """Orchestrate perplexity computation and print the result.

        Parameters:
            eval_file (str): Path to processed eval tokens file.
        """
        # First produce eval_tokens.txt if it doesn't exist
        import os
        if not os.path.exists(eval_file):
            eval_raw_dir = os.getenv("EVAL_RAW_DIR", "data/raw/eval/")
            logger.info("eval_tokens.txt not found, running data prep on %s", eval_raw_dir)
            raw_text = self.normalizer.load(eval_raw_dir)
            stripped = self.normalizer.strip_gutenberg(raw_text)
            stripped_lower = self.normalizer.lowercase(stripped)
            sentences = self.normalizer.sentence_tokenize(stripped_lower)
            tokenized = []
            for sent in sentences:
                normalized = self.normalizer.normalize(sent)
                if normalized:
                    tokens = self.normalizer.word_tokenize(normalized)
                    if tokens:
                        tokenized.append(tokens)
            self.normalizer.save(tokenized, eval_file)
            logger.info("Eval data prep: %d sentences saved", len(tokenized))

        perplexity, evaluated, skipped = self.compute_perplexity(eval_file)
        print(f"Perplexity: {perplexity:.2f}")
        print(f"Words evaluated: {evaluated:,}")
        print(f"Words skipped (zero probability): {skipped:,}")


def main():
    """Entry point for running the evaluator module standalone."""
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
    eval_tokens = os.getenv("EVAL_TOKENS")
    ngram_order = int(os.getenv("NGRAM_ORDER", "4"))
    unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))

    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold)
    model.load(model_path, vocab_path)
    normalizer = Normalizer()

    evaluator = Evaluator(model, normalizer)
    evaluator.run(eval_tokens)


if __name__ == "__main__":
    main()
