from __future__ import annotations

"""Abstract tokenizer interface."""

from abc import ABC, abstractmethod

from nde.tokenization.vocabulary import Vocabulary


class Tokenizer(ABC):
    """Base class for all tokenizers."""

    @property
    @abstractmethod
    def vocab(self) -> Vocabulary:
        """Return the vocabulary."""
        ...

    @abstractmethod
    def tokenize(self, sequence: str) -> list[str]:
        """Split a sequence into tokens."""
        ...

    def encode(self, sequence: str) -> list[int]:
        """Tokenize and convert to indices."""
        return self.vocab.encode(self.tokenize(sequence))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_idx(self) -> int:
        return self.vocab.pad_idx
