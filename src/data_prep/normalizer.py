"""Normalizer module for data preparation.

Handles loading raw text files, stripping Project Gutenberg headers/footers,
normalizing text (lowercase, remove punctuation/numbers/whitespace),
tokenizing into sentences and words, and saving processed output.
"""

import logging
import os
import re

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.tokenize import sent_tokenize, word_tokenize as nltk_word_tokenize

logger = logging.getLogger(__name__)


class Normalizer:
    """Loads, cleans, tokenizes, and saves the corpus.

    Used in two contexts:
    - Module 1 (Data Prep): processes whole raw files end-to-end.
    - Module 3 (Inference): normalizes a single user input string via normalize().
    """

    def load(self, folder_path):
        """Load all .txt files from a folder and return their concatenated text.

        Parameters:
            folder_path (str): Path to the folder containing .txt files.

        Returns:
            str: Concatenated raw text from all files.

        Raises:
            FileNotFoundError: If folder_path does not exist.
        """
        if not os.path.isdir(folder_path):
            logger.error("Folder not found: %s", folder_path)
            raise FileNotFoundError(
                f"Folder not found: {folder_path}. Check TRAIN_RAW_DIR in config/.env."
            )
        texts = []
        for filename in sorted(os.listdir(folder_path)):
            if filename.endswith(".txt"):
                filepath = os.path.join(folder_path, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                logger.debug("Loaded file: %s", filepath)
        logger.info("Loaded %d files from %s", len(texts), folder_path)
        return "\n".join(texts)

    def strip_gutenberg(self, text):
        """Remove Project Gutenberg header and footer from the text.

        Parameters:
            text (str): Raw text that may contain Gutenberg markers.

        Returns:
            str: Text with header and footer removed.
        """
        # Handle multiple books concatenated together
        books = re.split(r'(\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\*]*\*\*\*)', text)
        cleaned_parts = []
        for i, part in enumerate(books):
            if re.match(r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK', part):
                # The content follows this marker
                if i + 1 < len(books):
                    content = books[i + 1]
                    # Remove the end marker and everything after
                    end_match = re.search(
                        r'\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK', content
                    )
                    if end_match:
                        content = content[:end_match.start()]
                    cleaned_parts.append(content)
        if not cleaned_parts:
            return text
        return "\n".join(cleaned_parts)

    def lowercase(self, text):
        """Lowercase all text.

        Parameters:
            text (str): Input text.

        Returns:
            str: Lowercased text.
        """
        return text.lower()

    def remove_punctuation(self, text):
        """Remove all punctuation from the text.

        Parameters:
            text (str): Input text.

        Returns:
            str: Text with punctuation removed.
        """
        return re.sub(r'[^\w\s]', '', text)

    def remove_numbers(self, text):
        """Remove all numbers from the text.

        Parameters:
            text (str): Input text.

        Returns:
            str: Text with numbers removed.
        """
        return re.sub(r'\d+', '', text)

    def remove_whitespace(self, text):
        """Remove extra whitespace and blank lines.

        Parameters:
            text (str): Input text.

        Returns:
            str: Text with extra whitespace collapsed to single spaces and blank lines removed.
        """
        # Replace multiple whitespace (including newlines) with single space
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def normalize(self, text):
        """Apply all normalization steps in order: lowercase, remove punctuation,
        remove numbers, remove whitespace.

        This is the single method other modules call to normalize text consistently.

        Parameters:
            text (str): Input text.

        Returns:
            str: Fully normalized text.
        """
        text = self.lowercase(text)
        text = self.remove_punctuation(text)
        text = self.remove_numbers(text)
        text = self.remove_whitespace(text)
        return text

    def sentence_tokenize(self, text):
        """Split text into a list of sentences.

        Parameters:
            text (str): Normalized text.

        Returns:
            list[str]: List of sentences.
        """
        return sent_tokenize(text)

    def word_tokenize(self, sentence):
        """Split a single sentence into a list of tokens.

        Parameters:
            sentence (str): A single sentence string.

        Returns:
            list[str]: List of word tokens.
        """
        return nltk_word_tokenize(sentence)

    def save(self, sentences, filepath):
        """Write tokenized sentences to an output file, one sentence per line.

        Parameters:
            sentences (list[list[str]]): List of sentences, each a list of word tokens.
            filepath (str): Path to the output file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            for tokens in sentences:
                f.write(" ".join(tokens) + "\n")
        logger.info("Saved %d sentences to %s", len(sentences), filepath)


def main():
    """Entry point for running the normalizer module standalone."""
    from dotenv import load_dotenv

    load_dotenv("config/.env")
    train_raw_dir = os.getenv("TRAIN_RAW_DIR")
    train_tokens = os.getenv("TRAIN_TOKENS")

    normalizer = Normalizer()
    raw_text = normalizer.load(train_raw_dir)
    stripped = normalizer.strip_gutenberg(raw_text)
    stripped_lower = normalizer.lowercase(stripped)
    sentences = normalizer.sentence_tokenize(stripped_lower)
    tokenized = []
    for sent in sentences:
        normalized = normalizer.normalize(sent)
        if normalized:
            tokens = normalizer.word_tokenize(normalized)
            if tokens:
                tokenized.append(tokens)
    normalizer.save(tokenized, train_tokens)
    print(f"Saved {len(tokenized)} sentences to {train_tokens}")


if __name__ == "__main__":
    main()
