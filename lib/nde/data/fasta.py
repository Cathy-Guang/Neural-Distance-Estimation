from __future__ import annotations

"""FASTA file parsing with leaf-only filtering."""

from pathlib import Path


def parse_fasta(path: str | Path) -> dict[str, str]:
    """Parse a FASTA file and return only leaf sequences (taxon*).

    Args:
        path: Path to FASTA file.

    Returns:
        Dict mapping sequence name to sequence string.
    """
    sequences: dict[str, str] = {}
    current_name: str | None = None
    current_seq: list[str] = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None and current_name.startswith("taxon"):
                    sequences[current_name] = "".join(current_seq)
                current_name = line[1:].strip()
                current_seq = []
            else:
                current_seq.append(line)

    # Don't forget the last sequence
    if current_name is not None and current_name.startswith("taxon"):
        sequences[current_name] = "".join(current_seq)

    return sequences
