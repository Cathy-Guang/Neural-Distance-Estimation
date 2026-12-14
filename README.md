# An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data

Code and trained checkpoints for the paper "An Information Bottleneck in Pairwise Neural Distance Estimation:
From Simulation Success to Biological Data".

## Results overview
- **In-distribution simulations:** in the main all-taxa comparison, the pair encoder has lower MSE, while JC is stronger on correlation and tree accuracy.
- **Codon simulations** (known true distances): GTR-trained pair encoders trail JC in correlation and tree accuracy.
- **Biological alignments:** JC outperforms the tested neural methods in correlation and tree-topology agreement with IQ-TREE references. (These references are model-based estimates, not known truth.)
- **Controlled analyses:** a feature ablation and a matched-training experiment probe alignment-level information and training-distribution mismatch.

## Layout

```
lib/           Library: pair-encoder model, data loading, training loop, losses, tree metrics, SRH simulator
training/      train.py and one config per model variant (configs/extras/: runs not in the paper)
simulation/    GTR+Γ, codon and SRH-violation data generation
data_prep/     Subsampling of OrthoMaM / 1KITE alignments and IQ-TREE reference fitting
evaluation/    Evaluation scripts (pair encoder, JC, SRH robustness, calibration, tree metrics)
q2_matrix/     Matched-training experiment on non-reversible data
oracle/        Feature ablation with a fixed MLP (Table 3); extras/ holds exploratory variants
checkpoints/   Trained weights (best_model.pt per variant)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate     # Python 3.10 recommended
pip install -r requirements.txt
```

Scripts find `lib/` themselves; no `PYTHONPATH` is needed. External tools, installed separately:

- **IQ-TREE 2**: codon simulation and reference fits. Set `IQTREE_BIN` or put `iqtree2` on `PATH` (`data_prep/run_iqtree_ref.py` expects `toolbins/iqtree2` one level above the repository).
- **INDELible**: GTR+Γ simulation. `simulation/simulate_data.py` expects `toolbins/indelible` in the working directory.

## Usage

Configs and examples assume `data/simulation_data/` (alignments), `data/cache_filtered_2.0/` (distances and `splits.json`) and `outputs/`, relative to the working directory.

```bash
# 1. Simulate
python simulation/simulate_data.py --outputtree data/trees --outputmsa data/simulation_data
python simulation/simulate_codon_alisim.py \
    --data-dir data/simulation_data \
    --splits-json data/cache_filtered_2.0/splits.json --split test \
    --out-dir data/simulation_data_codon --cache-out-dir data/cache_filtered_2.0_codon

# 2. Train
python training/train.py --config training/configs/wt_avg_v3.yaml

# 3. Evaluate (pair encoder vs. JC on identical pairs)
python evaluation/eval_exp1.py \
    --checkpoint checkpoints/wt_avg_v3/best_model.pt \
    --config training/configs/wt_avg_v3.yaml \
    --data-dir data/simulation_data --cache-dir data/cache_filtered_2.0 \
    --splits data/cache_filtered_2.0/splits.json --split test --output out.json

# Matched-training experiment
python q2_matrix/q2_generate_srh_corpora.py --out-root outputs/data/q2_srh_gamma_sweep
python q2_matrix/q2_run_matrix_modelz.py \
    --data-root outputs/data/q2_srh_gamma_sweep --out-root outputs/exp_q2_gamma_matrix --gpu 0
```

The step that builds `data/cache_filtered_2.0/` from the simulated trees and alignments is not included. Steps 2 and 3 need it: one `tree_<ID>/msa_<N>_g<K>.npz` per alignment (keys `leaf_names`, `distances`) and a `splits.json` with `train`, `val` and `test` tree-ID lists.

## Checkpoints

Each pair-encoder checkpoint loads with the config of the same name (3 layers, 4 heads, `d_model=128`, ≈664k parameters). `wt_avg_v3_combined_AS_PAPER` is a larger model (4 layers, 8 auxiliary inputs) with no config in this release. `phyloformer_dna` is our retrained Phyloformer-DNA baseline.

In the code, "Model Z" and `exp1` refer to the pair encoder and its experiments, and `oracle` to the Table 3 feature ablation.

## Baselines

FIREFLY and Phyloformer code is third-party and not redistributed, and our scoring scripts for them are not included. Both were scored on the same filtered pair set as our model.

- **FIREFLY:** the authors' released weights, frozen, not retrained. No weights are included.
- **Phyloformer:** retrained on the same simulated corpus with the published recipe; the checkpoint loads with the `phyloformer` package.

## Data

Sequence corpora and reference distances are **not** included.

- **Simulated corpora** with the same design can be generated with the scripts in
  `simulation/`. 
- **Biological alignments** (OrthoMaM mammalian and 1KITE insect alignments) must be
  obtained from their original sources. The scripts in `data_prep/` subsample them and
  fit the IQ-TREE reference distances; they do not download the alignments.

## Citation

```bibtex
@inproceedings{vandchali2027bottleneck,
  title     = {An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data},
  author    = {Alizadeh Vandchali, Mahtab and Guang, Ziyun and Sapoval, Nicolae and Yan, Zhi and Nakhleh, Luay and Kyrillidis, Anastasios},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted for publication}
}
```
