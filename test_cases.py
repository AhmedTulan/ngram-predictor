"""Quick test harness — run many inputs through the predictor."""
from dotenv import load_dotenv
import os

load_dotenv("config/.env", override=True)

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel
from src.inference.predictor import Predictor

model = NGramModel(ngram_order=4, unk_threshold=3)
model.load(os.getenv("MODEL"), os.getenv("VOCAB"))
normalizer = Normalizer()
p = Predictor(model, normalizer)

tests = [
    # --- Common Sherlock phrases ---
    "the game is",
    "my dear",
    "elementary my dear",
    "holmes and watson",
    "i have no",
    "it was a",
    "he said that",
    "she was a",
    "there is no",
    "come at once",
    # --- Short context (1-2 words) ---
    "the",
    "holmes",
    "watson",
    "said",
    # --- Longer context (trimmed to last 3 words) ---
    "i think that we should go to the",
    "it was evident that the man had been",
    # --- OOV / nonsense ---
    "zzz qqq rrr",
    "xylophone quantum",
    "asdfgh",
    # --- Mixed known + unknown ---
    "holmes xyzzy watson",
    "the zzz of",
    # --- Single character ---
    "a",
    "i",
    # --- Whitespace / empty ---
    "   ",
    "",
    # --- Punctuation in input ---
    "Holmes, said:",
    "What is the?!",
    # --- Numbers in input ---
    "chapter 12 the",
    # --- Case sensitivity ---
    "THE GAME IS",
    "My Dear Watson",
]

print(f"{'INPUT':<45} {'PREDICTIONS'}")
print("-" * 80)
for t in tests:
    preds = p.predict_next(t, 3)
    print(f"  {repr(t):<43} {preds}")
