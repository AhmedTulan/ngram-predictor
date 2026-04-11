# N-Gram Next-Word Predictor

A next-word prediction system built from scratch using an n-gram language model with MLE probabilities and stupid backoff. Trained on four Sherlock Holmes novels by Arthur Conan Doyle from Project Gutenberg.

## Requirements

- Python 3.10+
- Anaconda (recommended)
- Dependencies listed in `requirements.txt`

## Setup

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd ngram-predictor
   ```

2. Create and activate an Anaconda environment:
   ```bash
   conda create -n ngram python=3.10
   conda activate ngram
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download NLTK data (first time only):
   ```python
   import nltk
   nltk.download('punkt_tab')
   ```

5. Populate `config/.env` with the required variables (see below).

6. Download the raw `.txt` files from Project Gutenberg and place them in `data/raw/train/`:
   - [The Adventures of Sherlock Holmes](https://www.gutenberg.org/files/1661/1661-0.txt)
   - [The Memoirs of Sherlock Holmes](https://www.gutenberg.org/files/834/834-0.txt)
   - [The Return of Sherlock Holmes](https://www.gutenberg.org/files/108/108.txt)
   - [The Hound of the Baskervilles](https://www.gutenberg.org/files/2852/2852-0.txt)

## Config Variables (`config/.env`)

```
TRAIN_RAW_DIR=data/raw/train/
EVAL_RAW_DIR=data/raw/eval/
TRAIN_TOKENS=data/processed/train_tokens.txt
EVAL_TOKENS=data/processed/eval_tokens.txt
MODEL=data/model/model.json
VOCAB=data/model/vocab.json
UNK_THRESHOLD=3
TOP_K=3
NGRAM_ORDER=4
```

## Usage

Run each step of the pipeline via `main.py --step`:

```bash
# Step 1: Data preparation — produces train_tokens.txt
python main.py --step dataprep

# Step 2: Model training — produces model.json and vocab.json
python main.py --step model

# Step 3: Interactive prediction CLI
python main.py --step inference

# Run all steps in sequence
python main.py --step all
```

## Project Structure

```
ngram-predictor/
├── config/
│   └── .env
├── data/
│   ├── raw/
│   │   ├── train/          # Four training books (.txt)
│   │   └── eval/           # Evaluation book (.txt) — extra credit
│   ├── processed/
│   │   ├── train_tokens.txt
│   │   └── eval_tokens.txt
│   └── model/
│       ├── model.json
│       └── vocab.json
├── src/
│   ├── data_prep/
│   │   └── normalizer.py
│   ├── model/
│   │   └── ngram_model.py
│   ├── inference/
│   │   └── predictor.py
│   ├── ui/
│   │   └── app.py
│   └── evaluation/
│       └── evaluator.py
├── main.py
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```
