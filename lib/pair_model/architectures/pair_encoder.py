from __future__ import annotations

"""Column-wise joint pair encoder for phylogenetic distance estimation.

Implements the key architectural innovation from Open Problem 1 (Grant Thrust 1):
a transformer that encodes aligned sequence pairs JOINTLY rather than
independently (as in the existing Siamese architecture). This preserves
positional correspondence between aligned columns, enabling the model to
capture context-dependent substitution patterns (CpG effects, codon
structure) that the Siamese factorizes away.

Hypothesis 1: Column-wise encoding outperforms Siamese under SRH violations,
with the gap widening as violation severity γ increases.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class AttentionPooling(nn.Module):
    """Attention-based pooling with a learned query vector.

    Computes α_m = softmax(q^T X_m / √d) and returns Σ α_m X_m.
    This allows the network to upweight informative sites.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d_model))
        self.scale = math.sqrt(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, L, d_model), mask: (B, L) True=valid"""
        # Attention scores
        scores = (x * self.query).sum(dim=-1) / self.scale  # (B, L)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        weights = F.softmax(scores, dim=-1)  # (B, L)
        return (x * weights.unsqueeze(-1)).sum(dim=1)  # (B, d_model)


class ColumnWisePairEncoder(nn.Module):
    """Column-wise joint pair encoder for evolutionary distance estimation.

    Instead of encoding sequences independently (Siamese), this encoder
    processes aligned column pairs jointly, preserving the positional
    correspondence that carries phylogenetic signal.

    For each alignment column m, the input token is the character pair
    (s_i[m], s_j[m]) ∈ (Σ∪{-})², embedded via a pair embedding matrix.

    Args:
        vocab_size: Size of single-sequence vocabulary (default 7: PAD,UNK,A,C,G,T,-)
        d_model: Transformer hidden dimension
        n_heads: Number of attention heads
        n_layers: Number of transformer encoder layers
        d_ff: Feedforward dimension
        dropout: Dropout rate
        max_seq_len: Maximum sequence length
        symmetry_strategy: How to enforce d(s_i,s_j) = d(s_j,s_i)
            'weight_tying': Share embeddings E[(a,b)] = E[(b,a)]
            'avg_passes': Average forward pass in both orderings
            'sym_pool': Average pooled representations before MLP
        aggregation: Pooling strategy for variable-length → fixed-dim
            'avg': Global average pooling
            'attn': Attention pooling with learned query
            'cls': Prepend [CLS] token
        head_hidden_dims: MLP head hidden layer sizes
        use_flash_attn: Whether to use FlashAttention (fallback to standard)
    """

    def __init__(
        self,
        vocab_size: int = 7,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 2000,
        symmetry_strategy: str = 'avg_passes',
        aggregation: str = 'attn',
        head_hidden_dims: Optional[list[int]] = None,
        use_flash_attn: bool = False,
        output_activation: str = 'softplus',
        n_aux_features: int = 0,
        use_column_features: bool = False,
        use_positional_encoding: bool = True,
    ):
        super().__init__()

        if head_hidden_dims is None:
            head_hidden_dims = [256, 128]

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.symmetry_strategy = symmetry_strategy
        self.aggregation_type = aggregation
        self.use_flash_attn = use_flash_attn
        self.output_activation = output_activation
        self.n_aux_features = n_aux_features
        self.use_column_features = use_column_features
        self.use_positional_encoding = use_positional_encoding

        # Column-level feature projection (conservation score -> d_model)
        if use_column_features:
            self.conservation_proj = nn.Linear(1, d_model)

        # Pair embedding: maps (char_a, char_b) to d_model
        pair_vocab_size = vocab_size * vocab_size  # 49 for vocab_size=7

        if symmetry_strategy == 'weight_tying':
            # Only store upper-triangle embeddings, mirror to lower
            # For pair (a,b), canonical index = min(a*V+b, b*V+a)
            self._build_symmetric_embedding(vocab_size, d_model)
        else:
            self.pair_embedding = nn.Embedding(pair_vocab_size, d_model)

        # [CLS] token for cls aggregation
        if aggregation == 'cls':
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Positional encoding (can be disabled for ablation — Phyloformer uses none)
        if use_positional_encoding:
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model, max_len=max_seq_len + 1, dropout=dropout
            )
        else:
            self.pos_encoding = nn.Dropout(p=dropout)  # Keep dropout, skip PE

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        # Aggregation
        if aggregation == 'attn':
            self.pooler = AttentionPooling(d_model)
        # avg and cls don't need separate modules

        # Distance head: MLP → activation
        # Input = d_model + n_aux_features (if auxiliary features provided)
        head_layers = []
        in_dim = d_model + n_aux_features
        for h_dim in head_hidden_dims:
            head_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        head_layers.append(nn.Linear(in_dim, 1))
        self.distance_head = nn.Sequential(*head_layers)

        # Store last representation for contrastive learning
        self._last_repr = None

    def _build_symmetric_embedding(self, vocab_size: int, d_model: int):
        """Build embedding with weight tying: E[(a,b)] = E[(b,a)]."""
        # Compute canonical indices for all (a,b) pairs
        pair_vocab_size = vocab_size * vocab_size
        canonical = torch.zeros(pair_vocab_size, dtype=torch.long)
        n_unique = 0
        seen = {}
        for a in range(vocab_size):
            for b in range(vocab_size):
                key = (min(a, b), max(a, b))
                if key not in seen:
                    seen[key] = n_unique
                    n_unique += 1
                canonical[a * vocab_size + b] = seen[key]

        self.register_buffer('_canonical_idx', canonical)
        self._sym_embedding = nn.Embedding(n_unique, d_model)

    def _get_pair_embedding(self, pair_indices: torch.Tensor) -> torch.Tensor:
        """Get embeddings for pair indices, respecting symmetry strategy."""
        if self.symmetry_strategy == 'weight_tying':
            canonical = self._canonical_idx[pair_indices]
            return self._sym_embedding(canonical)
        else:
            return self.pair_embedding(pair_indices)

    def _encode(
        self,
        seq_i: torch.Tensor,
        seq_j: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        column_conservation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode a pair of aligned sequences into a fixed-dim vector.

        Args:
            seq_i, seq_j: (B, L) long tensors of token indices
            mask: (B, L) bool tensor, True = valid position
            column_conservation: (B, L) float tensor of per-column conservation scores

        Returns:
            (B, d_model) pooled representation
        """
        B, L = seq_i.shape

        # Compute pair indices: (a, b) → a * vocab_size + b
        pair_idx = seq_i * self.vocab_size + seq_j  # (B, L)

        # Embed pairs
        x = self._get_pair_embedding(pair_idx)  # (B, L, d_model)

        # Prepend [CLS] token if using cls aggregation
        if self.aggregation_type == 'cls':
            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
            x = torch.cat([cls_tokens, x], dim=1)  # (B, L+1, d_model)
            if mask is not None:
                cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
                mask = torch.cat([cls_mask, mask], dim=1)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Add column conservation features if enabled
        if self.use_column_features and column_conservation is not None:
            # column_conservation: (B, L) -> (B, L, 1) -> proj -> (B, L, d_model)
            cons_embed = self.conservation_proj(column_conservation.unsqueeze(-1))
            if self.aggregation_type == 'cls':
                # Pad with zeros for [CLS] position
                cls_pad = torch.zeros(B, 1, self.d_model, device=x.device)
                cons_embed = torch.cat([cls_pad, cons_embed], dim=1)
            x = x + cons_embed

        # Create attention mask for transformer (True = ignore)
        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask  # PyTorch convention: True = ignore

        # Transformer encoder
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Aggregate to fixed-dim vector
        if self.aggregation_type == 'cls':
            pooled = x[:, 0]  # Use [CLS] position
        elif self.aggregation_type == 'attn':
            # Restore original mask (without CLS)
            pooled = self.pooler(x, mask)
        else:  # 'avg'
            if mask is not None:
                x = x * mask.unsqueeze(-1)
                pooled = x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
            else:
                pooled = x.mean(dim=1)

        return pooled  # (B, d_model)

    def _apply_activation(self, dist: torch.Tensor) -> torch.Tensor:
        """Apply output activation to raw distance logits."""
        if self.output_activation == 'relu':
            return F.relu(dist)
        elif self.output_activation in ('none', 'residual_jc'):
            # For residual_jc, the raw output is the correction term;
            # JC baseline is added back in forward().
            return dist
        elif self.output_activation == 'jc_correction':
            # Network output → sigmoid → scale to (0, 0.7499) → JC formula
            # d = -3/4 * ln(1 - 4/3 * p)
            # This naturally maps to (0, +∞) and stretches at large distances
            p = 0.7499 * torch.sigmoid(dist)  # (B,) in (0, 0.7499)
            return -0.75 * torch.log(1.0 - (4.0 / 3.0) * p)
        else:  # 'softplus' (default)
            return F.softplus(dist)

    def forward(
        self,
        seq_i: torch.Tensor,
        seq_j: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        aux_features: Optional[torch.Tensor] = None,
        column_conservation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute pairwise evolutionary distances.

        Args:
            seq_i: (B, L) long tensor of token indices for sequence i
            seq_j: (B, L) long tensor of token indices for sequence j
            mask: (B, L) bool tensor, True = valid (non-padding) position
            aux_features: (B, n_aux) optional auxiliary features (e.g. JC distance)
            column_conservation: (B, L) optional per-column conservation scores

        Returns:
            (B,) tensor of non-negative distances
        """
        # NaN-safe: JC distance is NaN for saturated pairs (p>=0.75); clip to 2.0
        if aux_features is not None:
            aux_features = torch.nan_to_num(aux_features, nan=2.0, posinf=2.0, neginf=0.0)
        # Extract JC baseline before it gets concatenated (feature index 0)
        jc_baseline = None
        if self.output_activation == 'residual_jc' and aux_features is not None:
            jc_baseline = aux_features[:, 0]  # (B,)

        if self.symmetry_strategy == 'avg_passes':
            repr_fwd = self._encode(seq_i, seq_j, mask, column_conservation)
            repr_rev = self._encode(seq_j, seq_i, mask, column_conservation)
            self._last_repr = (repr_fwd + repr_rev) / 2
            if aux_features is not None:
                repr_fwd = torch.cat([repr_fwd, aux_features], dim=-1)
                repr_rev = torch.cat([repr_rev, aux_features], dim=-1)
            d_fwd = self.distance_head(repr_fwd).squeeze(-1)
            d_rev = self.distance_head(repr_rev).squeeze(-1)
            dist = (d_fwd + d_rev) / 2

        elif self.symmetry_strategy == 'sym_pool':
            repr_fwd = self._encode(seq_i, seq_j, mask, column_conservation)
            repr_rev = self._encode(seq_j, seq_i, mask, column_conservation)
            repr_sym = (repr_fwd + repr_rev) / 2
            self._last_repr = repr_sym
            if aux_features is not None:
                repr_sym = torch.cat([repr_sym, aux_features], dim=-1)
            dist = self.distance_head(repr_sym).squeeze(-1)

        else:  # 'weight_tying' or others
            repr_out = self._encode(seq_i, seq_j, mask, column_conservation)
            self._last_repr = repr_out
            if aux_features is not None:
                repr_out = torch.cat([repr_out, aux_features], dim=-1)
            dist = self.distance_head(repr_out).squeeze(-1)

        dist = self._apply_activation(dist)

        # Residual-over-JC: model predicts correction, add JC baseline back
        if jc_baseline is not None:
            dist = jc_baseline + dist

        return dist

    @property
    def last_repr(self) -> Optional[torch.Tensor]:
        """Last pooled representation, for contrastive learning."""
        return self._last_repr


class PairEncoderWrapper(nn.Module):
    """Wrapper to match the existing Siamese model forward signature.

    The existing codebase uses:
        forward(seq_a, seq_b, lengths_a, lengths_b) -> (B,) distances

    This wrapper converts lengths to masks and calls ColumnWisePairEncoder.
    When the encoder uses auxiliary features (n_aux_features > 0), this
    wrapper computes them from the raw token sequences.
    """

    # Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6
    # Transitions (purine<->purine, pyrimidine<->pyrimidine): A<->G, C<->T
    _TRANSITION_PAIRS = {(2, 4), (4, 2), (3, 5), (5, 3)}

    def __init__(self, pair_encoder: ColumnWisePairEncoder):
        super().__init__()
        self.encoder = pair_encoder

    def _compute_kmer_features(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        mask: torch.Tensor,
        k_values: tuple[int, ...] = (3, 4),
    ) -> torch.Tensor:
        """Compute k-mer frequency divergence features between two sequences.

        For each k, computes:
          - Jensen-Shannon divergence between k-mer frequency distributions
          - L1 distance between k-mer frequency distributions

        Args:
            seq_a, seq_b: (B, L) long tensors of token indices
            mask: (B, L) bool tensor, True = valid position
            k_values: tuple of k-mer sizes to compute

        Returns:
            (B, 2*len(k_values)) tensor: [jsd_k1, l1_k1, jsd_k2, l1_k2, ...]
        """
        B, L = seq_a.shape
        device = seq_a.device

        # Map nucleotide tokens to 0-3 range (A=0, C=1, G=2, T=3)
        # Token IDs: PAD=0, UNK=1, A=2, C=3, G=4, T=5, gap=6
        nuc_a = (seq_a - 2).clamp(0, 3)  # (B, L)
        nuc_b = (seq_b - 2).clamp(0, 3)  # (B, L)

        # Nucleotide mask: only positions where both are real nucleotides
        nuc_mask = mask & (seq_a >= 2) & (seq_a <= 5) & (seq_b >= 2) & (seq_b <= 5)

        all_features = []

        for k in k_values:
            n_bins = 4 ** k

            if L < k:
                # Sequence too short for this k-mer size
                all_features.append(torch.zeros(B, 2, device=device))
                continue

            # Compute k-mer indices via sliding window
            # idx = nuc[:, 0] * 4^(k-1) + nuc[:, 1] * 4^(k-2) + ... + nuc[:, k-1]
            # Build valid mask for k-mer windows (all k positions must be valid)
            kmer_mask = nuc_mask[:, :L - k + 1].clone()  # (B, L-k+1)
            for offset in range(1, k):
                kmer_mask = kmer_mask & nuc_mask[:, offset:L - k + 1 + offset]

            # Compute k-mer indices
            kmer_idx_a = torch.zeros(B, L - k + 1, dtype=torch.long, device=device)
            kmer_idx_b = torch.zeros(B, L - k + 1, dtype=torch.long, device=device)
            for offset in range(k):
                power = 4 ** (k - 1 - offset)
                kmer_idx_a += nuc_a[:, offset:L - k + 1 + offset] * power
                kmer_idx_b += nuc_b[:, offset:L - k + 1 + offset] * power

            # Build frequency histograms using scatter_add
            # Shape: (B, n_bins)
            hist_a = torch.zeros(B, n_bins, device=device)
            hist_b = torch.zeros(B, n_bins, device=device)

            kmer_weight = kmer_mask.float()  # (B, L-k+1)
            hist_a.scatter_add_(1, kmer_idx_a, kmer_weight)
            hist_b.scatter_add_(1, kmer_idx_b, kmer_weight)

            # Normalize to probability distributions
            total_a = hist_a.sum(dim=1, keepdim=True).clamp(min=1)
            total_b = hist_b.sum(dim=1, keepdim=True).clamp(min=1)
            prob_a = hist_a / total_a  # (B, n_bins)
            prob_b = hist_b / total_b  # (B, n_bins)

            # Jensen-Shannon divergence: JSD(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M)
            # where M = (P+Q)/2
            m = (prob_a + prob_b) / 2
            eps = 1e-10
            kl_pm = (prob_a * (torch.log(prob_a + eps) - torch.log(m + eps))).sum(dim=1)
            kl_qm = (prob_b * (torch.log(prob_b + eps) - torch.log(m + eps))).sum(dim=1)
            jsd = 0.5 * kl_pm + 0.5 * kl_qm  # (B,)
            jsd = jsd.clamp(min=0)  # Numerical safety

            # L1 distance
            l1 = (prob_a - prob_b).abs().sum(dim=1)  # (B,)

            all_features.append(torch.stack([jsd, l1], dim=1))  # (B, 2)

        return torch.cat(all_features, dim=1)  # (B, 2*len(k_values))

    def _compute_aux_features(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute auxiliary features from raw token sequences.

        Returns (B, 8) tensor. Features:
          [0] jc_distance: Jukes-Cantor corrected distance
          [1] p_diff: raw mismatch fraction
          [2] ti_tv_ratio: transition/transversion ratio
          [3] p_tv: transversion-only mismatch fraction
          [4] jsd_k3: Jensen-Shannon divergence of 3-mer frequencies
          [5] l1_k3: L1 distance of 3-mer frequencies
          [6] jsd_k4: Jensen-Shannon divergence of 4-mer frequencies
          [7] l1_k4: L1 distance of 4-mer frequencies
        """
        B = seq_a.shape[0]
        device = seq_a.device

        # Valid non-pad, non-gap positions (tokens 2-5 = A,C,G,T)
        nucleotide_mask = mask & (seq_a >= 2) & (seq_a <= 5) & (seq_b >= 2) & (seq_b <= 5)
        n_valid = nucleotide_mask.sum(dim=1).float().clamp(min=1)  # (B,)

        # Mismatches
        mismatches = nucleotide_mask & (seq_a != seq_b)  # (B, L)
        n_mismatch = mismatches.float().sum(dim=1)  # (B,)
        p_diff = n_mismatch / n_valid  # (B,)

        # Transitions: A<->G (1<->3), C<->T (2<->4)
        # Transition if |a-b| == 2 and both are nucleotides and they differ
        is_transition = mismatches & (torch.abs(seq_a - seq_b) == 2)
        n_ti = is_transition.float().sum(dim=1)  # (B,)
        n_tv = n_mismatch - n_ti  # (B,)
        ti_tv_ratio = n_ti / (n_tv + 1e-8)  # (B,)

        # Transversion-only mismatch fraction
        p_tv = n_tv / n_valid  # (B,)

        # JC correction: d = -3/4 * ln(1 - 4/3 * p)
        # Clamp p to avoid log(0)
        p_clamped = torch.clamp(p_diff, max=0.7499)
        jc_dist = -0.75 * torch.log(1.0 - (4.0 / 3.0) * p_clamped)

        # k-mer frequency divergence features
        kmer_features = self._compute_kmer_features(seq_a, seq_b, mask)  # (B, 4)

        return torch.cat([
            torch.stack([jc_dist, p_diff, ti_tv_ratio, p_tv], dim=1),  # (B, 4)
            kmer_features,  # (B, 4)
        ], dim=1)  # (B, 8)

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        lengths_a: torch.Tensor,
        lengths_b: torch.Tensor,
        msa_stats: Optional[torch.Tensor] = None,
        column_conservation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compatible forward pass.

        Args:
            seq_a, seq_b: (B, L) long tensors, padded to same length
            lengths_a, lengths_b: (B,) actual lengths (before padding)
            msa_stats: (B, 5) optional MSA-level summary statistics
            column_conservation: (B, L) optional per-column conservation scores

        Returns:
            (B,) non-negative distances
        """
        B, L = seq_a.shape
        # Create mask: position is valid if within both sequence lengths
        positions = torch.arange(L, device=seq_a.device).unsqueeze(0)  # (1, L)
        mask_a = positions < lengths_a.unsqueeze(1)  # (B, L)
        mask_b = positions < lengths_b.unsqueeze(1)  # (B, L)
        mask = mask_a & mask_b  # Valid only if both sequences have content

        aux_features = None
        if self.encoder.n_aux_features > 0:
            pairwise_aux = self._compute_aux_features(seq_a, seq_b, mask)  # (B, 8)
            if msa_stats is not None:
                # Concatenate pairwise aux (8) + MSA stats (5) = 13 features
                aux_features = torch.cat([pairwise_aux, msa_stats], dim=-1)
            else:
                aux_features = pairwise_aux
            # Slice to match n_aux_features (backward compat)
            aux_features = aux_features[:, :self.encoder.n_aux_features]

        return self.encoder(
            seq_a, seq_b, mask,
            aux_features=aux_features,
            column_conservation=column_conservation,
        )


def build_pair_encoder(
    vocab_size: int = 7,
    d_model: int = 256,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 1024,
    dropout: float = 0.1,
    max_seq_len: int = 2000,
    symmetry_strategy: str = 'avg_passes',
    aggregation: str = 'attn',
    head_hidden_dims: Optional[list[int]] = None,
    use_flash_attn: bool = False,
    wrap_for_compatibility: bool = True,
    output_activation: str = 'softplus',
    n_aux_features: int = 0,
    use_column_features: bool = False,
    use_positional_encoding: bool = True,
) -> nn.Module:
    """Factory function to build a column-wise pair encoder.

    Args:
        wrap_for_compatibility: If True, wrap in PairEncoderWrapper so
            the forward signature matches the existing Siamese model.

    Returns:
        nn.Module with forward(seq_a, seq_b, lengths_a, lengths_b) -> (B,)
        if wrap_for_compatibility=True, else
        forward(seq_i, seq_j, mask) -> (B,)
    """
    encoder = ColumnWisePairEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_seq_len=max_seq_len,
        symmetry_strategy=symmetry_strategy,
        aggregation=aggregation,
        head_hidden_dims=head_hidden_dims,
        use_flash_attn=use_flash_attn,
        output_activation=output_activation,
        n_aux_features=n_aux_features,
        use_column_features=use_column_features,
        use_positional_encoding=use_positional_encoding,
    )
    if wrap_for_compatibility:
        return PairEncoderWrapper(encoder)
    return encoder
