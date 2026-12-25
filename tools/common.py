"""Shared paths and test cases for the model build."""

import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
SITE_MODEL = ROOT / "site" / "model"
TESTS = ROOT / "tests"

N_LAYER, N_HEAD, N_EMBD, D_HEAD, N_VOCAB = 12, 12, 768, 64, 50257
MAX_TOKENS = 64

IOI = "When Mary and John went to the store, John gave a drink to"

# Name mover heads, Wang et al. 2022 (arXiv 2211.00593), figure 2.
NAME_MOVERS = [(9, 9), (9, 6), (10, 0)]
NEGATIVE_NAME_MOVERS = [(10, 7), (11, 10)]

SENTENCES = [
    IOI,
    "The",
    "The capital of France is",
    "She opened the door, looked at the empty room, and",
    "1, 2, 3, 4, 5,",
    "Café prices went up by 12% in 2008 — nobody knew why 🙂 but",
    "def add(a, b):\n    return",
    "The old lighthouse keeper had not spoken to anyone for eleven days when, late on a "
    "windy Thursday evening, a small boat with a torn green sail came around the rocks and "
    "a woman in a yellow coat waved at him, shouting something that he could not quite",
]


def gpt2_dir():
    """Folder holding the original openai-community/gpt2 files (548 MB, fp32)."""
    if os.environ.get("GPT2_DIR"):
        return Path(os.environ["GPT2_DIR"])
    hits = glob.glob(
        str(Path.home() / ".cache/huggingface/hub/models--*gpt2/snapshots/*/model.safetensors")
    )
    if not hits:
        raise SystemExit(
            "GPT-2 weights not found. Run: hf download openai-community/gpt2 "
            "model.safetensors config.json vocab.json merges.txt tokenizer.json "
            "(548 MB), or set GPT2_DIR."
        )
    return Path(hits[0]).parent
