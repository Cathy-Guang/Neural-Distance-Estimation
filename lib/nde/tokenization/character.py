from __future__ import annotations

"""Character-level tokenizer for DNA sequences."""

from nde.tokenization.base import Tokenizer
from nde.tokenization.vocabulary import Vocabulary

# PAD=0, UNK=1, A=2, C=3, G=4, T=5, -=6
CHARACTER_TOKENS = ["<PAD>", "<UNK>", "A", "C", "G", "T", "-"]


class CharacterTokenizer(Tokenizer):
    """Single-character tokenizer for DNA sequences."""

    def __init__(self) -> None:
        self._vocab = Vocabulary(CHARACTER_TOKENS)

    @property
    def vocab(self) -> Vocabulary:
        return self._vocab

    def tokenize(self, sequence: str) -> list[str]:
        return list(sequence.upper())
