"""N-Gram Next-Word Predictor — single entry point."""

import argparse
import os

from dotenv import load_dotenv

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.inference.predictor import Predictor


def run_dataprep(normalizer, train_raw_dir, train_tokens):
    """Run the data preparation pipeline.

    Parameters:
        normalizer (Normalizer): Normalizer instance.
        train_raw_dir (str): Path to raw training text folder.
        train_tokens (str): Path to write processed tokens file.
    """
    raw_text = normalizer.load(train_raw_dir)
    stripped = normalizer.strip_gutenberg(raw_text)
    # Sentence tokenize BEFORE removing punctuation (periods needed for splitting)
    stripped_lower = normalizer.lowercase(stripped)
    sentences = normalizer.sentence_tokenize(stripped_lower)
    # Normalize each sentence individually, then word tokenize
    tokenized = []
    for sent in sentences:
        normalized = normalizer.normalize(sent)
        if normalized:
            tokens = normalizer.word_tokenize(normalized)
            if tokens:
                tokenized.append(tokens)
    normalizer.save(tokenized, train_tokens)
    print(f"Data prep complete: {len(tokenized)} sentences saved to {train_tokens}")


def run_model(model, train_tokens, model_path, vocab_path):
    """Run the model building pipeline.

    Parameters:
        model (NGramModel): NGramModel instance.
        train_tokens (str): Path to processed tokens file.
        model_path (str): Path to save model.json.
        vocab_path (str): Path to save vocab.json.
    """
    model.build_vocab(train_tokens)
    model.build_counts_and_probabilities(train_tokens)
    model.save_model(model_path)
    model.save_vocab(vocab_path)
    print(f"Model saved to {model_path} and {vocab_path}")


def run_inference(predictor, top_k):
    """Run the interactive CLI prediction loop.

    Parameters:
        predictor (Predictor): Predictor instance with a loaded model.
        top_k (int): Number of top predictions to return.
    """
    print("N-Gram Predictor — type a phrase and press Enter. Type 'quit' to exit.\n")
    try:
        while True:
            text = input("> ").strip()
            if text.lower() == "quit":
                print("Goodbye.")
                break
            if not text:
                print("Please type at least one word.")
                continue
            predictions = predictor.predict_next(text, top_k)
            print(f"Predictions: {predictions}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")


def main():
    """Main entry point. Parses --step argument and runs the selected pipeline stage."""
    load_dotenv("config/.env", override=True)

    parser = argparse.ArgumentParser(description="N-Gram Next-Word Predictor")
    parser.add_argument(
        "--step",
        choices=["dataprep", "model", "inference", "all"],
        required=True,
        help="Pipeline step to run: dataprep | model | inference | all",
    )
    args = parser.parse_args()

    # Load config from .env
    train_raw_dir = os.getenv("TRAIN_RAW_DIR")
    train_tokens = os.getenv("TRAIN_TOKENS")
    model_path = os.getenv("MODEL")
    vocab_path = os.getenv("VOCAB")
    unk_threshold = int(os.getenv("UNK_THRESHOLD", "3"))
    top_k = int(os.getenv("TOP_K", "3"))
    ngram_order = int(os.getenv("NGRAM_ORDER", "4"))

    # Instantiate shared objects once
    normalizer = Normalizer()
    model = NGramModel(ngram_order=ngram_order, unk_threshold=unk_threshold)

    if args.step in ("dataprep", "all"):
        run_dataprep(normalizer, train_raw_dir, train_tokens)

    if args.step in ("model", "all"):
        run_model(model, train_tokens, model_path, vocab_path)

    if args.step in ("inference", "all"):
        model.load(model_path, vocab_path)
        predictor = Predictor(model, normalizer)
        run_inference(predictor, top_k)


if __name__ == "__main__":
    main()
