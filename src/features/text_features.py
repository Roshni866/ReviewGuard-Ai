"""Text pipeline shared by TF-IDF, BiLSTM and inference."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from nltk.tokenize import RegexpTokenizer

from src.data.cleaning import clean_text
from utils.helpers import load_json, save_json

SEP, PAD, UNK = "<sep>", "<pad>", "<unk>"
PAD_ID, UNK_ID, SEP_ID = 0, 1, 2
# Keeps contractions, numbers and each punctuation mark (emphasis is informative). No downloads.
_TOKENIZER = RegexpTokenizer(r"<sep>|\w+(?:['’]\w+)*|[^\w\s]")


def combine_text(title, text) -> str:
    """Title and body joined by an explicit separator."""
    return f"{clean_text(title)} {SEP} {clean_text(text)}"


def combine_columns(titles: Iterable, texts: Iterable) -> list[str]:
    return [combine_text(t, x) for t, x in zip(titles, texts)]


def tokenize(combined: str) -> list[str]:
    return _TOKENIZER.tokenize(combined.lower())


class Vocabulary:
    def __init__(self, itos: list[str], max_len: int):
        if itos[:3] != [PAD, UNK, SEP]:
            raise ValueError("Vocabulary must start with the special tokens")
        self.itos, self.max_len = itos, int(max_len)
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int, min_freq: int, max_len: int) -> "Vocabulary":
        """Fit on training texts only. Ties break alphabetically for reproducibility."""
        counts = Counter(tok for t in texts for tok in tokenize(t))
        counts.pop(SEP, None)
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        return cls([PAD, UNK, SEP, *words[: max(0, max_size - 3)]], max_len)

    def __len__(self) -> int:
        return len(self.itos)

    def encode_tokens(self, tokens: list[str]) -> np.ndarray:
        ids = [self.stoi.get(t, UNK_ID) for t in tokens[: self.max_len]] or [UNK_ID]
        return np.asarray(ids, dtype=np.int64)

    def encode(self, texts: Iterable[str]) -> list[np.ndarray]:
        return [self.encode_tokens(tokenize(t)) for t in texts]

    def save(self, path: Path) -> None:
        save_json({"itos": self.itos, "max_len": self.max_len, "tokenizer": _TOKENIZER._pattern,
                   "lowercase": True, "separator": SEP}, path)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        d = load_json(path)
        return cls(d["itos"], d["max_len"])


def pad_batch(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad to the longest sequence in the batch; return ids and true lengths."""
    lengths = np.asarray([len(s) for s in seqs], dtype=np.int64)
    out = np.full((len(seqs), int(lengths.max())), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out, lengths
