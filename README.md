# An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data — Code

Code accompanying the paper by Mahtab Alizadeh Vandchali, Ziyun Guang, Nicolae Sapoval,
Zhi Yan, Luay Nakhleh, and Anastasios Kyrillidis (Rice University). It contains the
model, training, simulation, data-processing, and evaluation code, plus trained
checkpoints.

## Directory layout

```
submitcode/
├── lib/                  Importable library code (add to PYTHONPATH)
│   ├── nde/                Framework: data loading, tokenization, training loop,
│   │                       losses, tree metrics, evaluation utilities, and SRH
│   │                       simulators.
│   └── pair_model/         Model architecture: the column-wise pair encoder
│                           (build_pair_encoder) — the paper's model.
├── training/             Model training + configs.
│   ├── train.py            Pair-encoder training entry (build_exp1_model / load_exp1_config).
│   └── configs/            One YAML per paper variant; configs/extras/ holds configs for
│                           runs that are not in the paper (no checkpoints shipped).
├── simulation/           Data generation (GTR+Γ, codon, SRH-violating corpora)
│                         via external simulators; scripts take a seed.
├── data_prep/            Real-data processing and reference-distance fitting
│                         (1KITE / OrthoMaM subsampling,
│                         IQ-TREE references).
├── evaluation/           Evaluation scripts (our model, Jukes–Cantor, SRH robustness, calibration, tree metrics).
│   │                     Other baselines (FIREFLY, Phyloformer) are run per
│   │                     the instructions in "Baselines" below.
│   └── phylo_difficulty/   Pythia alignment-difficulty analysis.
├── q2_matrix/            Matched-training experiment on non-reversible data
│                         (γ-train × γ-test matrix): generate corpora, train one model
│                         per γ with training/configs/q2_modelz/, cross-evaluate.
├── oracle/               Feature ablation with a fixed MLP (paper Table 3):
│                         oracle_test_all_features.py. oracle/extras/ holds exploratory
│                         variants that are not in the paper.
├── checkpoints/          Trained weights, one directory per variant (best_model.pt).
├── requirements.txt
└── LICENSE
```

## Setup

```bash
python -m venv venv && source venv/bin/activate     # Python 3.10 recommended
pip install -r requirements.txt
```

Scripts locate `lib/` themselves, so they run from any directory without setting
`PYTHONPATH`. To import the library from your own code, add it explicitly:
`export PYTHONPATH="$PWD/lib:$PWD"`.

External tools used by the simulation / reference scripts (install separately and
put on `PATH`, or point to them with the documented environment variables):
`iqtree2` (simulation via AliSim + reference GTR/codon fits). Scripts read the
binary location from `IQTREE_BIN` (default: `iqtree2`).

## Reproduction outline

1. **Simulate** the training/test corpora (seeded; see `simulation/`):
   ```bash
   python simulation/simulate_data.py            # primary GTR+Γ corpus
   python simulation/simulate_codon_alisim.py    # codon (out-of-distribution) corpus
   ```
2. **Train** a model variant:
   ```bash
   python training/train.py --config training/configs/wt_avg_v3.yaml
   ```
3. **Evaluate** on the test split (our model vs. Jukes–Cantor, on identical pair sets):
   ```bash
   python evaluation/eval_exp1.py \
       --checkpoint checkpoints/wt_avg_v3/best_model.pt \
       --config training/configs/wt_avg_v3.yaml \
       --split test --output out.json
   ```

Data locations are set by config fields and CLI flags. The shipped configs and the
usage examples in the scripts assume this layout, relative to the directory you run
from:

```
data/simulation_data/          simulated MSAs (tree_<ID>/msa_<N>/msa.fasta)
data/cache_filtered_2.0/       pre-computed distances and splits.json
outputs/                       checkpoints, logs and results written by the scripts
```

Matched-training experiment (after generating the corpora, about 20–40 CPU minutes):

```bash
python q2_matrix/q2_generate_srh_corpora.py --out-root outputs/data/q2_srh_gamma_sweep
python q2_matrix/q2_run_matrix_modelz.py \
    --data-root outputs/data/q2_srh_gamma_sweep \
    --out-root outputs/exp_q2_gamma_matrix --gpu 0
```

## Checkpoints

`checkpoints/` contains the trained pair-encoder variants and the retrained
Phyloformer-DNA baseline. Pair-encoder checkpoints load with the config of the same
name via `build_exp1_model(...)` in `training/train.py`.

| Paper name | Loss / sampling | Config (`training/configs/`) | Checkpoint (`checkpoints/`) |
|---|---|---|---|
| M_MSE | MSE, uniform | `wt_avg_v3.yaml` | `wt_avg_v3/` |
| M_log | log, uniform | `wt_avg_v3_log1p.yaml` | `wt_avg_v3_log1p/` |
| M_MSE+ | MSE, bin-balanced | `wt_avg_v3_binbal.yaml` | `wt_avg_v3_binbal/` |
| M_log+ | log, bin-balanced | `wt_avg_v3_combined.yaml` | `wt_avg_v3_combined/` |
| M_log+,col | log, bin-balanced, per-column features | `wt_avg_v3_colfeat.yaml` | `wt_avg_v3_colfeat/` |
| M_MSE+^MRE | MRE fine-tune from M_MSE+ | `wt_avg_v3_binbal_mre.yaml` | `wt_avg_v3_binbal_mre/` |
| M_log+^MRE | MRE fine-tune from M_log+ | `wt_avg_v3_combined_mre.yaml` | `wt_avg_v3_combined_mre/` |
| M^aux (appendix) | log, bin-balanced; 4 layers, 8 auxiliary pairwise features | not included | `wt_avg_v3_combined_AS_PAPER/` |
| Phyloformer-DNA | MAE (published recipe) | see "Baselines" | `phyloformer_dna/` |

The seven main variants share one architecture (3 layers, 4 heads, `d_model=128`,
≈664k parameters; M_log+,col adds 256 for its column-feature input).
`wt_avg_v3_combined_AS_PAPER` is a different, larger model, not a copy of
`wt_avg_v3_combined`: it has 4 Transformer layers and takes 8 auxiliary inputs, so it
does not load with `wt_avg_v3_combined.yaml`.

**Names used in the code.** "Model Z" and `exp1` (as in `build_exp1_model`,
`eval_exp1.py`, `*_modelz.py`) are internal names for the paper's pair encoder and its
experiments. `wt_avg` means weight-tied towers with average pooling. `oracle` is the
fixed-MLP feature ablation of Table 3.

## Baselines 

We do **not** redistribute third-party model code or weights. Both neural baselines
are scored on the **identical filtered pair set** as our model — the same
JC-saturation mask, the same per-alignment subsample (seed `42 + entry_index`), and
the same per-tree aggregation.

**FIREFLY.** Obtain the authors' release (the broadly-pretrained encoder + the
distance-head checkpoint). Load it *frozen, inference-only*: build the encoder from
the released `base` encoder config/tokenizer, load the encoder weights from the head
checkpoint (`model_state_enc`) and the distance head (`model_state_head`), and enable
the phylogenetic-attention bias on all encoder layers (≈7.33M parameters as
instantiated). Predict each pairwise distance matrix and score it against the
IQ-TREE reference on the pair set above. Memory grows with alignment length, so the
longest GTR alignments can exhaust GPU memory and are excluded where noted.

**Phyloformer.** We retrain Phyloformer-DNA from scratch on the same simulated corpus
using the published axial-self-attention recipe (`n_blocks=6, n_heads=4, h_dim=64`,
MAE loss, one MSA per batch); the resulting checkpoint (≈307K parameters) is included
at `checkpoints/phyloformer_dna/best_model.pt`. To evaluate, load it with the
`phyloformer` package and score on the same pair set. Its `O(N²L)` memory footprint
limits inference to ≤30 taxa (the matched protocol subsamples larger alignments).

## Data

Raw sequence corpora and reference distances are **not** included.
Corpora with the same design can be regenerated with the seeded scripts in `simulation/`
and `data_prep/`.

## Citation

```bibtex
@inproceedings{vandchali2027bottleneck,
  title     = {An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data},
  author    = {Alizadeh Vandchali, Mahtab and Guang, Ziyun and Sapoval, Nicolae and Yan, Zhi and Nakhleh, Luay and Kyrillidis, Anastasios},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
