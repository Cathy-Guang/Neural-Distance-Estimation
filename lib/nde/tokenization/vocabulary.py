from __future__ import annotations

"""Token <-> index bidirectional map."""


class Vocabulary:
    """Bidirectional mapping between tokens and integer indices."""

    def __init__(self, tokens: list[str]) -> None:
        """Build vocabulary from ordered list of tokens.

        The index of each token is its position in the list.
        """
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}
        for idx, token in enumerate(tokens):
            self._token_to_idx[token] = idx
            self._idx_to_token[idx] = token

    @property
    def pad_idx(self) -> int:
        return self._token_to_idx["<PAD>"]

    @property
    def unk_idx(self) -> int:
        return self._token_to_idx["<UNK>"]

    def token_to_idx(self, token: str) -> int:
        return self._token_to_idx.get(token, self.unk_idx)

    def idx_to_token(self, idx: int) -> str:
        return self._idx_to_token.get(idx, "<UNK>")

    def __len__(self) -> int:
        return len(self._token_to_idx)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_idx(t) for t in tokens]

    def decode(self, indices: list[int]) -> list[str]:
        return [self.idx_to_token(i) for i in indices]
