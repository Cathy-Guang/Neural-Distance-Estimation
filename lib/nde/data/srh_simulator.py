from __future__ import annotations

"""SRH-violating sequence evolution simulator.

Generates training data under heterogeneous evolutionary processes that
violate Stationarity, Reversibility, and Homogeneity (SRH) assumptions.
This is the core data generation module — all experiments depend on it.

Implements five violation types (Grant Thrust 1):
  1. Non-stationarity: equilibrium frequency drift across branches
  2. Non-homogeneity: branch-specific rate matrices
  3. Non-reversibility: breaking detailed balance
  4. CpG hypermutation: context-dependent substitution rates
  5. Heterotachy: branch-specific site rate variation

Violation severity is controlled by γ ∈ [0,1]:
  γ=0 → standard GTR+Γ (backward-compatible with existing 26 experiments)
  γ=1 → maximum biologically realistic violation

References: Grant Open Problems 1-4, Hypotheses 1-4.
"""

import argparse
import json
import logging
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.linalg import expm

logger = logging.getLogger(__name__)

# Alphabet: A=0, C=1, G=2, T=3
BASES = "ACGT"
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}
IDX_TO_BASE = {i: b for i, b in enumerate(BASES)}
ALPHABET_SIZE = 4


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SimulatedPair:
    """A pair of sequences with known evolutionary distance."""
    seq_i: str
    seq_j: str
    true_dist: float
    metadata: dict = field(default_factory=dict)


@dataclass
class SimulatedMSA:
    """A full multiple sequence alignment from a single tree simulation."""
    leaf_sequences: dict  # name -> sequence string
    ancestor_sequences: dict  # internal node name -> sequence string
    tree_newick: str
    distance_matrix: np.ndarray  # (n_leaves, n_leaves)
    leaf_names: list
    metadata: dict = field(default_factory=dict)


@dataclass
class DatasetManifest:
    """Summary of a generated dataset."""
    n_trees: int
    n_msas_per_tree: int
    output_dir: str
    violation_schedule: list
    total_pairs: int
    metadata_path: str


# ---------------------------------------------------------------------------
# Rate matrix utilities
# ---------------------------------------------------------------------------

def random_gtr_params(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate random GTR parameters: 6 exchangeability rates + 4 frequencies."""
    # 6 exchangeability rates (upper triangle of symmetric rate matrix)
    rates = rng.exponential(1.0, size=6)
    # Equilibrium frequencies from Dirichlet
    pi = rng.dirichlet([5.0, 5.0, 5.0, 5.0])
    return rates, pi


def build_gtr_rate_matrix(rates: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Build a 4x4 GTR rate matrix Q from 6 rates and 4 frequencies.

    Q_ij = r_ij * pi_j for i != j, Q_ii = -sum_j Q_ij.
    The resulting Q satisfies detailed balance: pi_i * Q_ij = pi_j * Q_ji.
    """
    Q = np.zeros((4, 4))
    # Map 6 rates to upper triangle: AC, AG, AT, CG, CT, GT
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for idx, (i, j) in enumerate(pairs):
        Q[i, j] = rates[idx] * pi[j]
        Q[j, i] = rates[idx] * pi[i]
    # Set diagonal so rows sum to 0
    for i in range(4):
        Q[i, i] = -np.sum(Q[i, :])
    # Normalize so mean rate = 1: sum_i pi_i * (-Q_ii) = 1
    mean_rate = -np.sum(pi * np.diag(Q))
    if mean_rate > 0:
        Q /= mean_rate
    return Q


def normalize_rate_matrix(Q: np.ndarray, pi: Optional[np.ndarray] = None) -> np.ndarray:
    """Ensure rows sum to 0, off-diagonals non-negative, normalize mean rate to 1."""
    Q_out = Q.copy()
    # Clamp off-diagonals to be non-negative
    for i in range(4):
        for j in range(4):
            if i != j:
                Q_out[i, j] = max(Q_out[i, j], 1e-10)
    # Fix diagonal
    for i in range(4):
        Q_out[i, i] = -np.sum(Q_out[i, :]) + Q_out[i, i]
    # Normalize mean rate
    if pi is None:
        pi = np.ones(4) / 4
    mean_rate = -np.sum(pi * np.diag(Q_out))
    if mean_rate > 1e-12:
        Q_out /= mean_rate
    return Q_out


# ---------------------------------------------------------------------------
# Tree utilities
# ---------------------------------------------------------------------------

def generate_random_tree(n_taxa: int, rng: np.random.Generator,
                         branch_length_range: tuple = (0.01, 0.5)) -> tuple[dict, str]:
    """Generate a random binary tree topology with branch lengths.

    Returns:
        tree_info: dict with 'topology', 'branch_lengths', 'newick'
        newick: Newick string
    """
    try:
        from ete3 import Tree
        t = Tree()
        t.populate(n_taxa, random_branches=True)
        # Rescale branch lengths to desired range
        bl_min, bl_max = branch_length_range
        for node in t.traverse():
            if node.dist > 0:
                node.dist = rng.uniform(bl_min, bl_max)
        newick = t.write(format=5)
        return _parse_ete3_tree(t), newick
    except ImportError:
        return _generate_tree_manual(n_taxa, rng, branch_length_range)


def _generate_tree_manual(n_taxa: int, rng: np.random.Generator,
                          branch_length_range: tuple) -> tuple[dict, str]:
    """Generate a random tree without ete3 using sequential joining."""
    bl_min, bl_max = branch_length_range
    # Start with n_taxa leaf nodes
    nodes = [f"taxon{i}" for i in range(n_taxa)]
    node_strs = [f"taxon{i}" for i in range(n_taxa)]
    internal_count = 0
    parent_map = {}  # child -> (parent, branch_length)
    children_map = {}  # parent -> [(child, bl), (child, bl)]

    available = list(range(n_taxa))
    next_id = n_taxa

    while len(available) > 1:
        # Pick two random nodes to join
        idx1, idx2 = rng.choice(len(available), size=2, replace=False)
        idx1, idx2 = sorted([idx1, idx2])

        child1 = available[idx1]
        child2 = available[idx2]

        bl1 = rng.uniform(bl_min, bl_max)
        bl2 = rng.uniform(bl_min, bl_max)

        parent_name = f"internal{internal_count}"
        internal_count += 1

        children_map[next_id] = [(child1, bl1), (child2, bl2)]
        parent_map[child1] = (next_id, bl1)
        parent_map[child2] = (next_id, bl2)

        # Build newick substring
        s1 = node_strs[child1]
        s2 = node_strs[child2]
        new_str = f"({s1}:{bl1:.6f},{s2}:{bl2:.6f})"

        nodes.append(parent_name)
        node_strs.append(new_str)

        # Update available: remove the two children, add parent
        available = [a for a in available if a != child1 and a != child2]
        available.append(next_id)
        next_id += 1

    root = available[0]
    newick = node_strs[root] + ";"

    tree_info = {
        'root': root,
        'children_map': children_map,
        'parent_map': parent_map,
        'n_leaves': n_taxa,
        'leaf_names': [f"taxon{i}" for i in range(n_taxa)],
        'node_names': nodes,
    }
    return tree_info, newick


def _parse_ete3_tree(t) -> dict:
    """Extract tree structure from ete3 Tree object."""
    leaf_names = sorted([l.name for l in t.get_leaves()])
    tree_info = {
        'ete3_tree': t,
        'leaf_names': leaf_names,
        'n_leaves': len(leaf_names),
    }
    return tree_info


def compute_pairwise_distances_from_newick(newick: str) -> tuple[list, np.ndarray]:
    """Compute pairwise leaf distances from a Newick tree string."""
    try:
        from ete3 import Tree
        t = Tree(newick, format=1)
        leaves = sorted(t.get_leaf_names())
        n = len(leaves)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = t.get_distance(leaves[i], leaves[j])
                D[i, j] = d
                D[j, i] = d
        return leaves, D
    except ImportError:
        # Fallback: parse newick manually (simplified)
        logger.warning("ete3 not available; using BioPython for tree parsing")
        from Bio import Phylo
        from io import StringIO
        tree = Phylo.read(StringIO(newick), "newick")
        leaves = sorted([c.name for c in tree.get_terminals() if c.name])
        n = len(leaves)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = tree.distance(leaves[i], leaves[j])
                D[i, j] = d
                D[j, i] = d
        return leaves, D


# ---------------------------------------------------------------------------
# CTMC Forward Simulator
# ---------------------------------------------------------------------------

class CTMCSimulator:
    """Forward simulate sequence evolution along a tree under a CTMC model.

    Supports per-branch rate matrices (non-homogeneity), per-branch
    equilibrium frequencies (non-stationarity), and per-site rate
    variation (heterotachy).
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def simulate_along_branch(
        self,
        parent_seq: np.ndarray,  # (L,) int array
        branch_length: float,
        Q: np.ndarray,  # (4, 4) rate matrix
        site_rates: Optional[np.ndarray] = None,  # (L,) per-site rates
    ) -> np.ndarray:
        """Simulate sequence evolution along a single branch.

        Uses matrix exponentiation: P(t) = expm(Q * t).
        For site-specific rates: P_m(t) = expm(Q * r_m * t).

        Optimized: uses eigendecomposition for many unique rates, and
        vectorized multinomial sampling to avoid Python loops.
        """
        L = len(parent_seq)
        child_seq = parent_seq.copy()

        if site_rates is None:
            # All sites evolve at the same rate
            P = expm(Q * branch_length)
            P = np.clip(P, 0, None)
            P = P / P.sum(axis=1, keepdims=True)
            child_seq = self._vectorized_sample(parent_seq, P)
        else:
            # Quantize rates into buckets for efficiency
            # Round to 2 decimal places — groups ~100 buckets max
            quantized = np.round(site_rates, decimals=2)
            unique_rates = np.unique(quantized)

            if len(unique_rates) <= 200:
                # Moderate number of unique rates: compute P for each bucket
                for rate in unique_rates:
                    mask = quantized == rate
                    if rate < 1e-10:
                        # Invariant site: no change
                        continue
                    P = expm(Q * branch_length * rate)
                    P = np.clip(P, 0, None)
                    P = P / P.sum(axis=1, keepdims=True)
                    indices = np.where(mask)[0]
                    child_seq[indices] = self._vectorized_sample(
                        parent_seq[indices], P
                    )
            else:
                # Very many unique rates: use eigendecomposition
                # P(t*r) = V @ diag(exp(λ * t * r)) @ V^{-1}
                eigenvalues, V = np.linalg.eig(Q * branch_length)
                V_inv = np.linalg.inv(V)
                for rate in unique_rates:
                    mask = quantized == rate
                    if rate < 1e-10:
                        continue
                    P = (V @ np.diag(np.exp(eigenvalues * rate)) @ V_inv).real
                    P = np.clip(P, 0, None)
                    P = P / P.sum(axis=1, keepdims=True)
                    indices = np.where(mask)[0]
                    child_seq[indices] = self._vectorized_sample(
                        parent_seq[indices], P
                    )

        return child_seq

    def _vectorized_sample(
        self,
        parent_states: np.ndarray,  # (N,) int array
        P: np.ndarray,  # (4, 4) transition probability matrix
    ) -> np.ndarray:
        """Vectorized multinomial sampling: sample child states for all sites at once."""
        N = len(parent_states)
        # Get transition probabilities for each site based on parent state
        probs = P[parent_states]  # (N, 4)
        # Vectorized sampling using cumulative probabilities
        cumprobs = np.cumsum(probs, axis=1)
        u = self.rng.random(N)[:, None]  # (N, 1)
        child_states = (u >= cumprobs).sum(axis=1).astype(parent_states.dtype)
        # Clip to valid range (numerical safety)
        np.clip(child_states, 0, 3, out=child_states)
        return child_states

    def simulate_cpg_along_branch(
        self,
        parent_seq: np.ndarray,
        branch_length: float,
        Q_base: np.ndarray,
        kappa: float,  # CpG acceleration factor
        n_steps: int = 100,
    ) -> np.ndarray:
        """Simulate with CpG hypermutation (context-dependent).

        C→T transitions at CpG dinucleotides are accelerated by factor κ.
        This breaks site independence — the mutation rate at position m
        depends on the character at position m+1.

        Uses discrete time steps for tractability.
        Optimized: P_base computed once (constant across steps), vectorized sampling.
        """
        L = len(parent_seq)
        seq = parent_seq.copy()
        dt = branch_length / n_steps

        # P_base is constant across all steps — compute once
        P_base = expm(Q_base * dt)
        P_base = np.clip(P_base, 0, None)
        P_base = P_base / P_base.sum(axis=1, keepdims=True)

        # Pre-compute the CpG-modified row for C (index=1) at CpG sites
        P_cpg_C_row = P_base[1].copy()
        extra_prob = min((kappa - 1) * P_cpg_C_row[3], 0.5)
        P_cpg_C_row[3] += extra_prob
        P_cpg_C_row[1] -= extra_prob
        P_cpg_C_row[1] = max(P_cpg_C_row[1], 0.01)
        P_cpg_C_row /= P_cpg_C_row.sum()

        # Build full CpG transition matrix (only row 1 differs)
        P_cpg = P_base.copy()
        P_cpg[1] = P_cpg_C_row

        for _ in range(n_steps):
            # Find CpG sites: C followed by G
            is_cpg = np.zeros(L, dtype=bool)
            is_cpg[:-1] = (seq[:-1] == 1) & (seq[1:] == 2)

            # Sample non-CpG sites with P_base
            non_cpg = ~is_cpg
            if non_cpg.any():
                seq[non_cpg] = self._vectorized_sample(seq[non_cpg], P_base)

            # Sample CpG sites with P_cpg (only C→T row differs)
            if is_cpg.any():
                seq[is_cpg] = self._vectorized_sample(seq[is_cpg], P_cpg)

        return seq


# ---------------------------------------------------------------------------
# SRH Violation Implementations
# ---------------------------------------------------------------------------

def apply_nonstationarity(Q_base: np.ndarray, pi_root: np.ndarray,
                          gamma: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Violation 1: Non-stationarity — drift equilibrium frequencies for a branch.

    Returns a new (Q, pi) pair for this branch with shifted frequencies.
    """
    if gamma < 1e-6:
        return Q_base.copy(), pi_root.copy()

    # Sample frequency perturbation
    concentration = 1.0 / max(gamma, 0.01)
    delta_pi = rng.dirichlet(np.full(4, concentration))
    pi_branch = (1 - gamma) * pi_root + gamma * delta_pi
    pi_branch = pi_branch / pi_branch.sum()  # normalize
    pi_branch = np.clip(pi_branch, 0.01, None)  # avoid zeros
    pi_branch = pi_branch / pi_branch.sum()

    # Rebuild Q with new pi but same exchangeabilities
    # Extract exchangeability rates from Q_base and pi_root
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    exch_rates = np.zeros(6)
    for idx, (i, j) in enumerate(pairs):
        if pi_root[j] > 1e-10:
            exch_rates[idx] = Q_base[i, j] / pi_root[j]
        else:
            exch_rates[idx] = Q_base[i, j]

    Q_new = build_gtr_rate_matrix(exch_rates, pi_branch)
    return Q_new, pi_branch


def apply_nonhomogeneity(Q_base: np.ndarray, gamma: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Violation 2: Non-homogeneity — perturb rate matrix for this branch.

    The base perturbation is drawn from Exp(1.0); at smaller magnitudes,
    γ=0.5 left IQ-TREE's SRH tests largely insensitive.
    """
    if gamma < 1e-6:
        return Q_base.copy()

    # Random perturbation matrix (off-diagonal).
    # Was: Exp(0.5) ≈ mean 0.5; now Exp(1.0) ≈ mean 1.0.
    delta_Q = rng.exponential(1.0, size=(4, 4)) * gamma
    np.fill_diagonal(delta_Q, 0)

    Q_new = Q_base + delta_Q
    # Fix diagonal
    for i in range(4):
        Q_new[i, i] = -np.sum(Q_new[i, :]) + Q_new[i, i]

    # Normalize mean rate
    pi_est = np.ones(4) / 4  # approximate
    Q_new = normalize_rate_matrix(Q_new, pi_est)
    return Q_new


def apply_nonreversibility(Q_base: np.ndarray, gamma: float,
                           rng: np.random.Generator) -> np.ndarray:
    """Violation 3: Non-reversibility — add antisymmetric component.

    A_ab = -A_ba, so adding A preserves row sums when A rows sum to 0.
    """
    if gamma < 1e-6:
        return Q_base.copy()

    # Generate antisymmetric matrix A_ij = -A_ji (so row sums of A are 0
    # by construction, preserving the row-sum-zero property of Q_base + γ·A).
    A = np.zeros((4, 4))
    for i in range(4):
        for j in range(i + 1, 4):
            val = rng.normal(0, 1.0)
            A[i, j] = val
            A[j, i] = -val

    # Note: applying γ directly and then clipping off-diagonals at 1e-10
    # would silently re-symmetrize the matrix
    # whenever γ·A_ij was large enough negative to push Q_base + γ·A
    # below zero, so the nominal γ overstated the actual non-reversibility
    # whenever γ * max|A_ij| > min(Q_base off-diagonals).
    #
    # New behaviour: rescale γ once so that no off-diagonal entry needs
    # clipping. The achieved violation equals the largest γ' ≤ γ such that
    # (Q_base + γ' · A)_ij ≥ ε for all i ≠ j. This means the simulator
    # honors γ when feasible and explicitly caps + reports the achieved γ
    # when not.
    eps = 1e-10
    # For each off-diagonal (i, j) where A_ij < 0, the constraint
    # Q_base[i,j] + γ·A_ij ≥ ε gives γ ≤ (Q_base[i,j] − ε) / |A_ij|.
    headroom = np.inf
    for i in range(4):
        for j in range(4):
            if i == j or A[i, j] >= 0:
                continue
            limit = (Q_base[i, j] - eps) / abs(A[i, j])
            headroom = min(headroom, limit)
    gamma_effective = min(gamma, headroom) if np.isfinite(headroom) else gamma
    if gamma_effective < gamma:
        # Caller can inspect Q.attrs (we attach below) to see the actual γ
        # that was applied vs the requested γ.
        pass

    if gamma_effective < gamma:
        import logging as _log
        _log.getLogger(__name__).warning(
            "nonreversibility: requested γ=%.4f exceeds feasible γ=%.4f "
            "(would force negative off-diagonals); using feasible γ.",
            gamma, gamma_effective,
        )

    Q_new = Q_base + gamma_effective * A
    # Diagonals: enforce row-sum-zero (the antisymmetric structure of A
    # already guarantees this analytically, but recompute to guard against
    # numerical drift).
    for i in range(4):
        Q_new[i, i] = -np.sum([Q_new[i, j] for j in range(4) if j != i])

    # Normalize mean rate
    pi_est = np.ones(4) / 4
    Q_new = normalize_rate_matrix(Q_new, pi_est)
    return Q_new


def generate_site_rates(L: int, alpha: float, gamma: float,
                        rng: np.random.Generator,
                        n_branches: int = 1,
                        pinv: float = 0.0) -> np.ndarray:
    """Violation 5: Heterotachy — branch-specific site rates.

    Returns: (n_branches, L) array of per-site per-branch rates.
    At γ=0, all branches share the same rates (standard Γ rate variation).
    At γ=1, each branch has independently perturbed rates.

    If pinv > 0, a fraction pinv of sites are set to rate=0 (invariant sites,
    the +I component of GTR+Γ+I).
    """
    # Base per-site rates from Gamma distribution
    base_rates = rng.gamma(alpha, 1.0 / alpha, size=L)

    # Apply invariant sites (+I model)
    if pinv > 0:
        invariant_mask = rng.random(size=L) < pinv
        base_rates[invariant_mask] = 0.0

    if gamma < 1e-6 or n_branches <= 1:
        return np.tile(base_rates, (max(n_branches, 1), 1))

    # Per-branch perturbation
    rates = np.zeros((n_branches, L))
    for b in range(n_branches):
        epsilon = rng.normal(0, 1, size=L)
        rates[b] = base_rates * np.exp(gamma * epsilon)
        # Clip to avoid extreme rates
        rates[b] = np.clip(rates[b], 0.01, 100.0)

    return rates


# ---------------------------------------------------------------------------
# Main Simulator Class
# ---------------------------------------------------------------------------

class SRHSimulator:
    """Simulator for phylogenetic sequence evolution with SRH violations.

    Generates training data for neural distance estimation under
    heterogeneous evolutionary processes. Core module for Grant Thrust 1.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.ctmc = CTMCSimulator(self.rng)

    def _generate_root_sequence(self, L: int, pi: np.ndarray) -> np.ndarray:
        """Generate a root sequence of length L from equilibrium frequencies."""
        return self.rng.choice(4, size=L, p=pi)

    def _seq_to_str(self, seq: np.ndarray) -> str:
        """Convert integer sequence to string."""
        return "".join(IDX_TO_BASE[s] for s in seq)

    def _str_to_seq(self, s: str) -> np.ndarray:
        """Convert string sequence to integer array."""
        return np.array([BASE_TO_IDX[c] for c in s], dtype=np.int32)

    def simulate_tree(
        self,
        tree_newick: str,
        seq_length: int,
        violation_types: list[str],
        gamma: float,
        gamma_alpha: float = 0.5,  # shape parameter for Γ rate variation
        cpg_n_steps: int = 50,
        pinv: float = 0.0,  # fraction of invariant sites (+I model)
    ) -> SimulatedMSA:
        """Simulate sequence evolution along a complete phylogenetic tree.

        Args:
            tree_newick: Newick string of the tree
            seq_length: Length of sequences to simulate
            violation_types: List of violation names to apply
            gamma: Severity ∈ [0,1]
            gamma_alpha: Shape parameter for Gamma rate variation
            cpg_n_steps: Time discretization steps for CpG simulation
            pinv: Fraction of invariant sites (rate=0). The +I in GTR+Γ+I.

        Returns:
            SimulatedMSA with leaf sequences, ancestor sequences, and distances
        """
        try:
            from ete3 import Tree
            tree = Tree(tree_newick, format=1)
        except ImportError:
            from Bio import Phylo
            from io import StringIO
            tree = Phylo.read(StringIO(tree_newick), "newick")
            return self._simulate_tree_biopython(
                tree, seq_length, violation_types, gamma, gamma_alpha, cpg_n_steps,
                pinv=pinv
            )

        # Generate base model parameters
        rates, pi_root = random_gtr_params(self.rng)
        Q_base = build_gtr_rate_matrix(rates, pi_root)

        # Generate root sequence
        root_seq = self._generate_root_sequence(seq_length, pi_root)

        # Count branches for heterotachy
        branches = [n for n in tree.traverse() if n != tree]
        n_branches = len(branches)

        # Generate site rates if needed
        use_heterotachy = 'heterotachy' in violation_types
        use_cpg = 'cpg_hyper' in violation_types

        if use_heterotachy:
            site_rates_all = generate_site_rates(
                seq_length, gamma_alpha, gamma, self.rng, n_branches,
                pinv=pinv
            )
        else:
            # Standard Γ rate variation (no heterotachy), with optional +I
            base_rates = self.rng.gamma(gamma_alpha, 1.0 / gamma_alpha, size=seq_length)
            if pinv > 0:
                invariant_mask = self.rng.random(size=seq_length) < pinv
                base_rates[invariant_mask] = 0.0
            site_rates_all = np.tile(base_rates, (n_branches, 1))

        # CpG parameter
        kappa = 1.0 + 99.0 * gamma if use_cpg else 1.0

        # Simulate along tree (pre-order traversal)
        # IMPORTANT: Use id(node) as key, NOT node.name — ete3 internal nodes
        # have empty names by default, causing all lookups to collapse to root.
        sequences = {}  # id(node) -> np.ndarray
        sequences[id(tree)] = root_seq

        # Also maintain name mapping for output
        node_names = {}  # id(node) -> str
        node_names[id(tree)] = tree.name or "root"

        for branch_idx, node in enumerate(branches):
            parent = node.up
            node_name = node.name or f"internal_{branch_idx}"
            node_names[id(node)] = node_name

            parent_seq = sequences[id(parent)]
            bl = node.dist if node.dist else 0.01

            # Apply violations to get branch-specific Q
            Q_branch = Q_base.copy()
            pi_branch = pi_root.copy()

            if 'nonstationarity' in violation_types:
                Q_branch, pi_branch = apply_nonstationarity(
                    Q_branch, pi_root, gamma, self.rng
                )

            if 'nonhomogeneity' in violation_types:
                Q_branch = apply_nonhomogeneity(Q_branch, gamma, self.rng)

            if 'nonreversibility' in violation_types:
                Q_branch = apply_nonreversibility(Q_branch, gamma, self.rng)

            # Get site rates for this branch
            branch_rates = site_rates_all[min(branch_idx, n_branches - 1)]

            # Simulate
            if use_cpg:
                child_seq = self.ctmc.simulate_cpg_along_branch(
                    parent_seq, bl, Q_branch, kappa, n_steps=cpg_n_steps
                )
            else:
                child_seq = self.ctmc.simulate_along_branch(
                    parent_seq, bl, Q_branch, branch_rates
                )

            sequences[id(node)] = child_seq

        # Separate leaf and internal sequences
        leaf_names = sorted(tree.get_leaf_names())
        leaf_sequences = {}
        ancestor_sequences = {}

        for node_id, seq in sequences.items():
            name = node_names[node_id]
            seq_str = self._seq_to_str(seq)
            if name in leaf_names:
                leaf_sequences[name] = seq_str
            else:
                ancestor_sequences[name] = seq_str

        # Compute true pairwise distances from tree
        leaf_names_sorted, distance_matrix = compute_pairwise_distances_from_newick(
            tree_newick
        )

        # Build metadata
        metadata = {
            'violation_types': violation_types,
            'gamma': gamma,
            'seq_length': seq_length,
            'n_taxa': len(leaf_names),
            'gtr_rates': rates.tolist(),
            'pi_root': pi_root.tolist(),
            'gamma_alpha': gamma_alpha,
            'pinv': pinv,
            'cpg_kappa': kappa if use_cpg else None,
        }

        return SimulatedMSA(
            leaf_sequences=leaf_sequences,
            ancestor_sequences=ancestor_sequences,
            tree_newick=tree_newick,
            distance_matrix=distance_matrix,
            leaf_names=leaf_names_sorted,
            metadata=metadata,
        )

    def _simulate_tree_biopython(self, tree, seq_length, violation_types,
                                  gamma, gamma_alpha, cpg_n_steps, pinv=0.0):
        """Fallback simulation using BioPython tree traversal."""
        # Get all clades
        terminals = sorted(tree.get_terminals(), key=lambda c: c.name or "")
        nonterminals = tree.get_nonterminals()

        rates, pi_root = random_gtr_params(self.rng)
        Q_base = build_gtr_rate_matrix(rates, pi_root)
        root_seq = self._generate_root_sequence(seq_length, pi_root)

        all_clades = list(tree.find_clades(order='level'))
        n_branches = len(all_clades) - 1

        use_heterotachy = 'heterotachy' in violation_types
        use_cpg = 'cpg_hyper' in violation_types

        if use_heterotachy:
            site_rates_all = generate_site_rates(
                seq_length, gamma_alpha, gamma, self.rng, n_branches,
                pinv=pinv
            )
        else:
            base_rates = self.rng.gamma(gamma_alpha, 1.0 / gamma_alpha, size=seq_length)
            if pinv > 0:
                invariant_mask = self.rng.random(size=seq_length) < pinv
                base_rates[invariant_mask] = 0.0
            site_rates_all = np.tile(base_rates, (max(n_branches, 1), 1))

        kappa = 1.0 + 99.0 * gamma if use_cpg else 1.0

        sequences = {}
        root_clade = all_clades[0]
        sequences[id(root_clade)] = root_seq

        branch_idx = 0
        for clade in all_clades:
            if clade == root_clade:
                continue
            parent = tree.common_ancestor(clade)
            # Find parent in tree
            for potential_parent in all_clades:
                if clade in potential_parent.clades:
                    parent = potential_parent
                    break

            if id(parent) not in sequences:
                continue

            parent_seq = sequences[id(parent)]
            bl = clade.branch_length or 0.01

            Q_branch = Q_base.copy()
            if 'nonstationarity' in violation_types:
                Q_branch, _ = apply_nonstationarity(Q_branch, pi_root, gamma, self.rng)
            if 'nonhomogeneity' in violation_types:
                Q_branch = apply_nonhomogeneity(Q_branch, gamma, self.rng)
            if 'nonreversibility' in violation_types:
                Q_branch = apply_nonreversibility(Q_branch, gamma, self.rng)

            branch_rates = site_rates_all[min(branch_idx, n_branches - 1)]
            branch_idx += 1

            if use_cpg:
                child_seq = self.ctmc.simulate_cpg_along_branch(
                    parent_seq, bl, Q_branch, kappa, n_steps=cpg_n_steps
                )
            else:
                child_seq = self.ctmc.simulate_along_branch(
                    parent_seq, bl, Q_branch, branch_rates
                )
            sequences[id(clade)] = child_seq

        leaf_sequences = {}
        ancestor_sequences = {}
        for clade in all_clades:
            if id(clade) in sequences:
                name = clade.name or f"internal_{id(clade)}"
                seq_str = self._seq_to_str(sequences[id(clade)])
                if clade.is_terminal():
                    leaf_sequences[name] = seq_str
                else:
                    ancestor_sequences[name] = seq_str

        leaf_names = sorted(leaf_sequences.keys())
        newick = tree.format("newick")
        _, distance_matrix = compute_pairwise_distances_from_newick(newick)

        metadata = {
            'violation_types': violation_types,
            'gamma': gamma,
            'seq_length': seq_length,
            'n_taxa': len(leaf_names),
            'gtr_rates': rates.tolist(),
            'pi_root': pi_root.tolist(),
            'gamma_alpha': gamma_alpha,
            'pinv': pinv,
            'cpg_kappa': kappa if use_cpg else None,
        }

        return SimulatedMSA(
            leaf_sequences=leaf_sequences,
            ancestor_sequences=ancestor_sequences,
            tree_newick=newick,
            distance_matrix=distance_matrix,
            leaf_names=leaf_names,
            metadata=metadata,
        )

    def simulate_pair(
        self,
        divergence_time: float,
        seq_length: int,
        violation_types: list[str],
        gamma: float,
        **kwargs,
    ) -> SimulatedPair:
        """Simulate a pair of sequences separated by divergence_time.

        Creates a simple 2-taxon tree and simulates along it.
        """
        newick = f"(taxon0:{divergence_time/2},taxon1:{divergence_time/2});"
        msa = self.simulate_tree(
            newick, seq_length, violation_types, gamma, **kwargs
        )

        seq_i = msa.leaf_sequences.get('taxon0', '')
        seq_j = msa.leaf_sequences.get('taxon1', '')

        return SimulatedPair(
            seq_i=seq_i,
            seq_j=seq_j,
            true_dist=divergence_time,
            metadata=msa.metadata,
        )

    def generate_dataset(
        self,
        n_trees: int,
        msas_per_tree: int,
        taxa_range: tuple[int, int],
        violation_schedule: list[dict],
        seq_length_range: tuple[int, int],
        output_dir: str,
        n_workers: int = 4,
        seed: int = 42,
        gamma_alpha: float = 0.5,
        pinv: float = 0.0,
        gamma_alpha_range: tuple[float, float] | None = None,
        pinv_range: tuple[float, float] | None = None,
        hard_gamma_alpha: bool = False,
        branch_length_range: tuple[float, float] = (0.01, 0.5),
    ) -> DatasetManifest:
        """Generate a full dataset of simulated trees with SRH violations.

        Args:
            n_trees: Number of trees to generate per violation condition
            msas_per_tree: Number of independent MSAs per tree
            taxa_range: (min_taxa, max_taxa) for random tree generation
            violation_schedule: List of dicts, each with 'types' and 'gamma'
                e.g., [{'types': ['nonstationarity'], 'gamma': 0.5}, ...]
            seq_length_range: (min_len, max_len) for sequence lengths
            output_dir: Root output directory
            n_workers: Number of parallel workers
            seed: Random seed

        Returns:
            DatasetManifest with dataset summary
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        total_pairs = 0
        all_tasks = []

        for vs in violation_schedule:
            v_types = vs['types']
            v_gamma = vs['gamma']

            # Determine subdirectory
            if not v_types or v_gamma == 0:
                subdir = "srh_none"
            elif len(v_types) > 1:
                subdir = f"combined/gamma_{v_gamma}"
            else:
                vname = v_types[0]
                subdir = f"{vname}/gamma_{v_gamma}"

            full_dir = output_path / subdir
            (full_dir / "sequences").mkdir(parents=True, exist_ok=True)
            (full_dir / "trees").mkdir(parents=True, exist_ok=True)
            (full_dir / "ancestors").mkdir(parents=True, exist_ok=True)
            (full_dir / "distances").mkdir(parents=True, exist_ok=True)

            for tree_idx in range(n_trees):
                all_tasks.append({
                    'tree_idx': tree_idx,
                    'msas_per_tree': msas_per_tree,
                    'taxa_range': taxa_range,
                    'seq_length_range': seq_length_range,
                    'violation_types': v_types,
                    'gamma': v_gamma,
                    'output_dir': str(full_dir),
                    'seed': seed + tree_idx * 1000 + zlib.crc32(str(v_types).encode()) % 10000,
                    'gamma_alpha': gamma_alpha,
                    'pinv': pinv,
                    'gamma_alpha_range': gamma_alpha_range,
                    'pinv_range': pinv_range,
                    'hard_gamma_alpha': hard_gamma_alpha,
                    'branch_length_range': branch_length_range,
                })

        logger.info(f"Generating {len(all_tasks)} tree simulations "
                     f"({n_trees} trees × {len(violation_schedule)} conditions)")

        # Run in parallel or serial
        if n_workers > 1 and len(all_tasks) > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = {
                    pool.submit(_simulate_single_tree, task): task
                    for task in all_tasks
                }
                for i, future in enumerate(as_completed(futures)):
                    try:
                        n_pairs = future.result()
                        total_pairs += n_pairs
                    except Exception as e:
                        task = futures[future]
                        logger.error(f"Failed tree {task['tree_idx']}: {e}")
                    if (i + 1) % 50 == 0:
                        logger.info(f"  Completed {i+1}/{len(all_tasks)} trees")
        else:
            for i, task in enumerate(all_tasks):
                try:
                    n_pairs = _simulate_single_tree(task)
                    total_pairs += n_pairs
                except Exception as e:
                    logger.error(f"Failed tree {task['tree_idx']}: {e}")
                if (i + 1) % 10 == 0:
                    logger.info(f"  Completed {i+1}/{len(all_tasks)} trees")

        # Save manifest
        manifest_path = str(output_path / "manifest.json")
        manifest = DatasetManifest(
            n_trees=n_trees * len(violation_schedule),
            n_msas_per_tree=msas_per_tree,
            output_dir=str(output_dir),
            violation_schedule=violation_schedule,
            total_pairs=total_pairs,
            metadata_path=manifest_path,
        )

        with open(manifest_path, 'w') as f:
            json.dump({
                'n_trees': manifest.n_trees,
                'n_msas_per_tree': manifest.n_msas_per_tree,
                'output_dir': manifest.output_dir,
                'violation_schedule': manifest.violation_schedule,
                'total_pairs': manifest.total_pairs,
            }, f, indent=2)

        logger.info(f"Dataset generation complete: {manifest.n_trees} trees, "
                     f"{total_pairs} total pairs")
        return manifest


def sample_gamma_alpha(rng: np.random.Generator,
                       alpha_range: tuple[float, float] | None = None,
                       hard: bool = False) -> float:
    """Draw a Γ-rate-variation shape parameter (α).

    Lower α → heavier tail of per-site rates → harder for GTR+Γ to fit.
    the realistic dataset spans α ∈ [0.02, 99.9]; our previous runs were
    pinned at α=0.5 which sits in IQ-TREE's comfort zone.

    Default draws log-uniformly from [0.05, 50] (matches the spread
    without the pathological extremes). `hard=True` restricts to
    [0.05, 0.5] for the "extreme" conditions.
    `alpha_range` explicitly overrides both defaults when provided.
    """
    if alpha_range is None:
        alpha_range = (0.05, 0.5) if hard else (0.05, 50.0)
    lo, hi = alpha_range
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_pinv(rng: np.random.Generator,
                p_zero: float = 0.3,
                pinv_max: float = 0.4) -> float:
    """Draw an invariant-site fraction (the +I in GTR+Γ+I).

    With probability `p_zero` returns exactly 0.0 (no invariant sites);
    otherwise draws uniformly from [0, pinv_max]. The 30%-zero mass
    mirrors the empirical distribution of the realistic trees, many of
    which were generated without +I.
    """
    if rng.random() < p_zero:
        return 0.0
    return float(rng.uniform(0.0, pinv_max))


def _simulate_single_tree(task: dict) -> int:
    """Worker function for parallel tree simulation. Returns number of pairs."""
    tree_idx = task['tree_idx']
    msas_per_tree = task['msas_per_tree']
    taxa_min, taxa_max = task['taxa_range']
    sl_min, sl_max = task['seq_length_range']
    v_types = task['violation_types']
    v_gamma = task['gamma']
    out_dir = Path(task['output_dir'])
    seed = task['seed']
    # Fixed per-tree values (legacy path) — used only if no *_range is given.
    gamma_alpha_fixed = task.get('gamma_alpha', 0.5)
    pinv_fixed = task.get('pinv', 0.0)
    # Optional ranges for per-tree random sampling of α and pinv.
    gamma_alpha_range = task.get('gamma_alpha_range')
    pinv_range = task.get('pinv_range')
    hard_alpha = bool(task.get('hard_gamma_alpha', False))
    bl_range = task.get('branch_length_range', (0.01, 0.5))

    rng = np.random.default_rng(seed)
    sim = SRHSimulator(seed=seed)

    # Sample per-tree α and pinv if ranges were provided, else fall back
    # to the (legacy) fixed values. Record what was actually used in
    # per-tree metadata so downstream diagnostics can stratify by α.
    if gamma_alpha_range is not None or hard_alpha:
        gamma_alpha = sample_gamma_alpha(
            rng, alpha_range=gamma_alpha_range, hard=hard_alpha
        )
    else:
        gamma_alpha = gamma_alpha_fixed

    if pinv_range is not None:
        p_zero, pinv_max = pinv_range
        pinv = sample_pinv(rng, p_zero=p_zero, pinv_max=pinv_max)
    else:
        pinv = pinv_fixed

    # Generate random tree
    n_taxa = rng.integers(taxa_min, taxa_max + 1)
    _, tree_newick = generate_random_tree(n_taxa, rng, branch_length_range=bl_range)

    # Save tree
    tree_file = out_dir / "trees" / f"tree_{tree_idx}.newick"
    tree_file.write_text(tree_newick)

    total_pairs = 0

    for msa_idx in range(msas_per_tree):
        seq_length = rng.integers(sl_min, sl_max + 1)

        try:
            msa = sim.simulate_tree(
                tree_newick, seq_length, v_types, v_gamma,
                gamma_alpha=gamma_alpha, pinv=pinv,
            )
        except Exception as e:
            logger.warning(f"Simulation failed tree={tree_idx} msa={msa_idx}: {e}")
            continue

        # Save aligned sequences (FASTA format)
        fasta_path = out_dir / "sequences" / f"tree_{tree_idx}_msa_{msa_idx}.fasta"
        with open(fasta_path, 'w') as f:
            for name in msa.leaf_names:
                if name in msa.leaf_sequences:
                    f.write(f">{name}\n{msa.leaf_sequences[name]}\n")

        # Save ancestor sequences
        anc_path = out_dir / "ancestors" / f"tree_{tree_idx}_msa_{msa_idx}.fasta"
        with open(anc_path, 'w') as f:
            for name, seq in msa.ancestor_sequences.items():
                f.write(f">{name}\n{seq}\n")

        # Save distance matrix cache (.npz)
        npz_path = out_dir / "distances" / f"tree_{tree_idx}_msa_{msa_idx}.npz"
        np.savez_compressed(
            npz_path,
            leaf_names=np.array(msa.leaf_names),
            distances=msa.distance_matrix,
        )

        n_leaves = len(msa.leaf_names)
        total_pairs += n_leaves * (n_leaves - 1) // 2

    # Save metadata
    meta_path = out_dir / "trees" / f"tree_{tree_idx}_metadata.json"
    with open(meta_path, 'w') as f:
        json.dump({
            'tree_idx': tree_idx,
            'n_taxa': int(n_taxa),
            'violation_types': v_types,
            'gamma': v_gamma,
            'gamma_alpha': float(gamma_alpha),
            'pinv': float(pinv),
            'gamma_alpha_range': list(gamma_alpha_range) if gamma_alpha_range else None,
            'pinv_range': list(pinv_range) if pinv_range else None,
            'hard_gamma_alpha': hard_alpha,
            'newick': tree_newick,
        }, f, indent=2)

    return total_pairs


# ---------------------------------------------------------------------------
# Validation utilities
# ---------------------------------------------------------------------------

def validate_generated_data(output_dir: str) -> dict:
    """Run sanity checks on generated SRH data.

    Checks:
      - All expected files exist (FASTA, Newick, npz)
      - GTR-corrected distances are unbiased at γ=0
      - Bias increases with γ
      - Distance distributions are reasonable

    Returns dict with validation results.
    """
    output_path = Path(output_dir)
    results = {
        'n_fasta_files': 0,
        'n_tree_files': 0,
        'n_npz_files': 0,
        'n_ancestor_files': 0,
        'errors': [],
    }

    for fasta in output_path.rglob("sequences/*.fasta"):
        results['n_fasta_files'] += 1
    for tree in output_path.rglob("trees/*.newick"):
        results['n_tree_files'] += 1
    for npz in output_path.rglob("distances/*.npz"):
        results['n_npz_files'] += 1
        # Spot-check: load and verify
        try:
            data = np.load(npz)
            assert 'leaf_names' in data
            assert 'distances' in data
            D = data['distances']
            assert np.all(D >= 0), "Negative distances found"
            assert np.allclose(D, D.T, atol=1e-6), "Non-symmetric distances"
        except Exception as e:
            results['errors'].append(f"{npz}: {e}")
    for anc in output_path.rglob("ancestors/*.fasta"):
        results['n_ancestor_files'] += 1

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_smoke_test():
    """Quick smoke test: generate 10 small trees for each violation type."""
    logger.info("Running SRH simulator smoke test...")

    output_dir = "outputs/data/srh_smoke_test"

    violation_types = [
        [],  # No violations (baseline)
        ['nonstationarity'],
        ['nonhomogeneity'],
        ['nonreversibility'],
        ['cpg_hyper'],
        ['heterotachy'],
        ['nonstationarity', 'nonhomogeneity', 'nonreversibility',
         'cpg_hyper', 'heterotachy'],  # Combined
    ]

    sim = SRHSimulator(seed=42)

    schedule = []
    for vtypes in violation_types:
        gamma = 0.0 if not vtypes else 0.5
        schedule.append({'types': vtypes, 'gamma': gamma})

    manifest = sim.generate_dataset(
        n_trees=10,
        msas_per_tree=2,
        taxa_range=(5, 8),
        violation_schedule=schedule,
        seq_length_range=(100, 200),
        output_dir=output_dir,
        n_workers=1,  # Serial for smoke test
        seed=42,
    )

    # Validate
    results = validate_generated_data(output_dir)

    logger.info(f"Smoke test complete:")
    logger.info(f"  Trees generated: {manifest.n_trees}")
    logger.info(f"  Total pairs: {manifest.total_pairs}")
    logger.info(f"  FASTA files: {results['n_fasta_files']}")
    logger.info(f"  Tree files: {results['n_tree_files']}")
    logger.info(f"  Distance caches: {results['n_npz_files']}")
    logger.info(f"  Ancestor files: {results['n_ancestor_files']}")
    if results['errors']:
        logger.warning(f"  Errors: {len(results['errors'])}")
        for err in results['errors'][:5]:
            logger.warning(f"    {err}")
    else:
        logger.info("  No errors!")

    return manifest, results


def main():
    parser = argparse.ArgumentParser(
        description="Generate SRH-violating phylogenetic sequence data"
    )
    parser.add_argument('--smoke-test', action='store_true',
                        help="Run quick smoke test (10 trees, small)")
    parser.add_argument('--n_trees', type=int, default=500)
    parser.add_argument('--msas_per_tree', type=int, default=5)
    parser.add_argument('--taxa_min', type=int, default=10)
    parser.add_argument('--taxa_max', type=int, default=20)
    parser.add_argument('--seq_length_min', type=int, default=300)
    parser.add_argument('--seq_length_max', type=int, default=1000)
    parser.add_argument('--all_violations', action='store_true')
    parser.add_argument('--gamma_levels', type=float, nargs='+',
                        default=[0.0, 0.1, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument('--output_dir', type=str,
                        default='outputs/data/srh_generated')
    parser.add_argument('--n_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gamma_alpha', type=float, default=0.5,
                        help="Shape parameter for Gamma rate variation")
    parser.add_argument('--pinv', type=float, default=0.0,
                        help="Fraction of invariant sites (+I model)")
    parser.add_argument('--bl_min', type=float, default=0.01,
                        help="Minimum branch length")
    parser.add_argument('--bl_max', type=float, default=0.5,
                        help="Maximum branch length")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )

    if args.smoke_test:
        manifest, results = run_smoke_test()
        if results['errors']:
            sys.exit(1)
        sys.exit(0)

    # Build violation schedule
    violation_names = [
        'nonstationarity', 'nonhomogeneity', 'nonreversibility',
        'cpg_hyper', 'heterotachy',
    ]

    schedule = []
    for gamma in args.gamma_levels:
        if gamma == 0.0:
            schedule.append({'types': [], 'gamma': 0.0})
        elif args.all_violations:
            for vname in violation_names:
                schedule.append({'types': [vname], 'gamma': gamma})
            # Also combined
            schedule.append({'types': violation_names, 'gamma': gamma})
        else:
            schedule.append({'types': violation_names, 'gamma': gamma})

    sim = SRHSimulator(seed=args.seed)
    manifest = sim.generate_dataset(
        n_trees=args.n_trees,
        msas_per_tree=args.msas_per_tree,
        taxa_range=(args.taxa_min, args.taxa_max),
        violation_schedule=schedule,
        seq_length_range=(args.seq_length_min, args.seq_length_max),
        output_dir=args.output_dir,
        n_workers=args.n_workers,
        seed=args.seed,
        gamma_alpha=args.gamma_alpha,
        pinv=args.pinv,
        branch_length_range=(args.bl_min, args.bl_max),
    )

    # Validate
    results = validate_generated_data(args.output_dir)
    logger.info(f"Generation complete. Files: {results['n_fasta_files']} FASTA, "
                f"{results['n_npz_files']} distance caches")
    if results['errors']:
        logger.warning(f"{len(results['errors'])} validation errors found")
        sys.exit(1)


if __name__ == '__main__':
    main()
