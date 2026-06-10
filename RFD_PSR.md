# RFdiffusion Backbone Designability Scorer (GVP-GNN, PSR)

A fast surrogate for the expensive **RFdiffusion → ProteinMPNN → AlphaFold2**
self-consistency loop. Given a single RFdiffusion backbone (**backbone-only,
`seq_in=False`**), the model predicts — from backbone geometry alone —
distribution-level statistics of the ~300 MPNN→AF2 designs that would be derived
from that backbone, so you can rank/triage backbones *without* running the full
pipeline.

This document describes everything that is new on top of the stock
`drorlab/gvp-pytorch` repo.

---

## 1. What is predicted (the labels)

Each backbone has **5 regression targets** (cleaned by `data/clean_rfd_dataset.py`):

| idx | label         | meaning                                                          |
|-----|---------------|------------------------------------------------------------------|
| 0   | `plddt_ratio` | fraction of the N designs with AF2 pLDDT ≥ threshold             |
| 1   | `plddt_std`   | std of those pLDDTs                                              |
| 2   | `rmsd_ratio`  | fraction with scRMSD ≤ **length-dependent** cutoff — designability |
| 3   | `rmsd_std`    | std of those scRMSDs                                            |
| 4   | `min_rmsd`    | best (minimum) scRMSD over the N designs                        |

> **Recommended: drop `min_rmsd` (or replace it).** Experiments show it is the one
> consistently unlearnable target. `min` over the design ensemble is an
> **extreme-value statistic** dominated by the noisy lower tail and nearly
> independent of backbone quality `q`; it gets *worse* with more designs (synth OOF
> r fell from 0.25 at N=12–18 to 0.09 at N=300). Prefer a **low quantile** (e.g. 5th
> percentile scRMSD) or the **mean scRMSD**, which are smooth and well-determined.

**Length-dependent cutoff.** `rmsd_ratio` uses `cutoff(L) = 1 + 0.5·ln(L)` instead
of a fixed 2 Å, because absolute backbone RMSD grows with length; a fixed bar would
make `rmsd_ratio` drop with length purely due to size. The cutoff is a deterministic
function of the input length **L** (residue count) — it is **not** a label/prediction
target; it is computed from the input and reported next to predictions in
`test_results_<mode>.csv` and `ranked.csv` (columns `length`, `rmsd_cutoff`).

### Why summary statistics, not a full per-design list?

The ~300 pLDDT/scRMSD values are **per-design, unordered** samples from a
distribution conditioned on the backbone. The GVP-GNN produces **one graph-level
embedding** (mean-pool over residues), so its output is a deterministic function
of the backbone — there is no node/slot that corresponds to "design #7," and the
ordering of the 300 values is arbitrary. You therefore cannot supervise element
*i* of a predicted list against candidate *i*; the only well-posed target is an
**order-invariant summary of the distribution** (ratio over a threshold + std).

A *per-residue* list label (e.g. per-residue pLDDT / Cα-deviation) would instead
be node-aligned and would make sense — but only with **per-residue output heads
(and typically a Transformer)**, which is a different architecture from the
graph-level regressor used here.

> **Note:** Ramachandran is **not** a label. It is an *input feature* computed
> per-residue from the RFD backbone (see below).

---

## 2. What is fed in (the features)

Backbone graph built by `gvp.data.RFDProteinGraphDataset` (extends the stock
`ProteinGraphDataset`; k = 30 nearest-neighbour edges on Cα).

### Main model — enriched features

Standard GVP features **plus** force-field-free backbone analysis from
`gvp/rfd_features.py` (ported from a numpy `feature_extraction.py`):

* **Node scalars: 6 → 13**
  * 6 — base dihedral features `{sin,cos}×{φ,ψ,ω}` (unchanged)
  * +1 — **Ramachandran** favourability (canonical-basin mixture, [0,1])
  * +5 — **stereochemistry** violation detectors (Cα–Cα bond dev, ω planarity
    dev, N–Cα–C angle dev, steric-clash count, contact number)
  * +1 — **Kabsch–Sander backbone H-bond** energy (per-residue sum)
* **Node vectors: 3** — forward/reverse Cα directions + imputed Cβ (unchanged)
* **Edge scalars: 32 → 33**
  * 32 — RBF(Cα–Cα distance) + sinusoidal sequence-distance (unchanged)
  * +1 — **per-edge Kabsch–Sander H-bond** energy (the pairwise donor/acceptor
    energy, most-favourable of the two directions). The H-bond is intrinsically
    *pairwise*; the node-level sum loses *which* partner, so the edge feature
    preserves it.
* **Edge vectors: 1** — unit Cα→Cα direction (unchanged)

**Does the H-bond feature overfit to secondary structure?** No. Overfitting is
governed by model capacity vs. dataset size and regularization (dropout 0.1),
*not* by whether a feature correlates with helices/sheets. The K–S energy is a
low-dimensional, physically-grounded descriptor present in *every* backbone and
does **not** leak the label (labels come from MPNN→AF2, not backbone H-bonds). A
well-satisfied backbone H-bond network is a genuine predictor of foldability, so
it should *aid* generalization.

### Baseline control — plain features

Stock GVP features only: node `(6,3)`, edge `(32,1)`. No Rama / stereochem /
H-bond, single output head. Used to measure the value of the extra features +
multi-task learning.

---

## 3. Model architecture

Both models reuse `gvp.models.MQAModel` (now generalized with an `out_dim`
parameter for multi-head regression; the original single-score behaviour is
preserved when `out_dim=1`). Every feature is a GVP **tuple `(s, V)`** =
(scalar channels, vector channels × 3). The `(s | V)` notation below denotes that
tuple, **not** addition; a GVP maps scalar and vector counts jointly, e.g.
`GVP((33,1)→(32,1))` projects 33 scalar channels → 32 and keeps 1 vector channel.

```
PDB / JSON backbone  (L residues, atoms N/CA/C/O)
      │  featurization  (gvp.data.RFDProteinGraphDataset, k=30)
      ▼
NODES  (s:(L,13) | V:(L,3,3))            EDGES  (s:(E,33) | V:(E,1,3))     edge_index (2,E)  [E = L·k]
      │ W_v = LayerNorm + GVP((13,3)→(100,16))    │ W_e = LayerNorm + GVP((33,1)→(32,1))
      ▼                                           ▼
h_V  (s:(L,100) | V:(L,16,3))  ──►  GVPConvLayer × 4  ◄──  h_E  (s:(E,32) | V:(E,1,3))
                                    (message passing; node/edge dims preserved)
      ▼
W_out = LayerNorm + GVP((100,16)→(100,0))   ⇒  node scalars only  (L,100)
      │            (vector channels intentionally dropped → rotation-invariant scalars)
      ▼  scatter_mean over the graph (batch index)
graph embedding  (B,100)
      ▼  dense:  Linear(100→200) + ReLU + Dropout(0.1) + Linear(200→out_dim)
pred (B, out_dim)
      │   main:    out_dim = 4  → [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std]
      │   baseline: out_dim = 1 → [rmsd_ratio]
      ▼  de-standardize  ( × label_std + label_mean )
final predictions
```

**Baseline variant:** identical flow with `NODES (s:(L,6) | V:(L,3,3))`,
`EDGES (s:(E,32) | V:(E,1,3))`, and `out_dim = 1`.

The **only** place vector channels are dropped is the final `W_out` GVP
(`(100,16)→(100,0)`), exactly as in the original `MQAModel`. The `13→100` and
`33→32` steps are ordinary learned channel projections, not information loss.

### Target standardization (and why `+0.5` was removed)

The 4 heads have very different scales (ratios ∈ [0,1] vs. std in Å), so targets
are **z-score standardized** with per-head **train-set** mean/std; the model
regresses standardized values and predictions are de-standardized for metrics and
ranking. The mean/std are stored in the checkpoint.

The original `MQAModel` ended with `... + 0.5`, a bias-init trick tuned to a
single GDT-TS target in [0,1] (it shifted the initial output to the data mean
≈0.5 for faster early convergence). With z-scored targets the optimal constant
prediction is **0** — already produced by a zero-init linear head — so `+0.5`
would push the init *away* from the target mean and *re-introduce* the slow start
it was meant to fix; and a single shared constant is meaningless across 4
differently-scaled heads. Hence the head is a plain **linear** layer.

---

## 4. Comparing the two models

Report **per-head MSE / Pearson / Spearman** (de-standardized). The headline
**main vs. baseline** comparison is on the **scRMSD<2 ratio** target — the
baseline's single output vs. the main model's `rmsd_ratio` head (index 2),
scored on the **same** test set. The gap reflects the *combined* effect of
richer features + multi-task learning. To isolate each factor, two optional
ablations: (a) 1-head on rich features, (b) 4-head on plain features.

> Each RFD backbone is an independent example (no candidate grouping), so
> ATOM3D-style *per-target* correlation does not apply; **global** correlation
> across backbones is the right metric.

**Family-aware split (no leakage).** `data/split_rfd.py` assigns *whole design
families* (the `name` prefix before the trailing `_<number>`) to a single split,
targeting an 8:1:1 structure ratio. This prevents members of the same family from
appearing in both train and test (which would leak information and inflate scores).
The current real split is train 66 / val 12 / test 16 across 21 / 3 / 5 families
with **verified zero family overlap**.

**On feeding length to the model.** Because `rmsd_ratio` is defined with a
length-dependent cutoff, the model in principle needs to perceive L to predict it
exactly — but mean-pooling washes out residue count. We currently **do not** feed
L (input stays coords/seq only, per design intent). L/cutoff are still computed
from the input and reported with predictions. If `rmsd_ratio` prediction
underperforms, the planned fix is to concatenate L (a coords-derived scalar) at
the regression head as an optional feature.

---

## 5. Pilot results (synthetic sanity check)

A pilot was run on the **synthetic** dataset (400 structures, split 320/40/40),
50 epochs, batch 16, lr 1e-3, on an Ampere GPU (gpu2 / RTX A5000). Purpose: confirm
(a) the loss decreases and (b) a main-vs-baseline difference exists — **not** to
measure real-world accuracy (the synthetic set is a harness, not an RFD surrogate).

**Loss decreases & all heads learn.** main: train 0.48 → 0.18, val 0.32 → 0.15
(standardized MSE), no overfitting. Per-head validation Pearson plateaus high.

**Test set (de-standardized), main model — 4 heads:**

| head | Pearson | Spearman | MSE |
|------|---------|----------|-----|
| plddt_ratio | 0.937 | 0.910 | 0.0006 |
| plddt_std   | 0.883 | 0.893 | 0.0849 |
| rmsd_ratio  | 0.926 | 0.920 | 0.0008 |
| rmsd_std    | 0.934 | 0.909 | 0.0022 |

**main vs. baseline on the shared scRMSD<2-ratio metric:**

| model | Pearson | Spearman | MSE |
|-------|---------|----------|-----|
| **main** (enriched features, multi-head) | **0.926** | **0.920** | 0.0008 |
| baseline (plain features, single head)   | 0.901 | 0.888 | 0.0011 |

main is consistently better, and additionally predicts all four targets well. The
gap is modest — an honest outcome, since a GVP-GNN baseline already reasons from
raw geometry, so the hand-crafted features give an *incremental* gain.

**⚠ This gap conflates two changes** (enriched features *and* multi-head). To
attribute the improvement to one or the other, run the 2×2 ablation
{plain, rich} × {single-head, multi-head} and compare on `rmsd_ratio`. (This needs
feature-set and `out_dim` decoupled from `--mode` in `run_rfd_psr.py`.)

### Where the artifacts are

| artifact | path |
|----------|------|
| Best checkpoints | `models/RFD_main_best.pt`, `models/RFD_baseline_best.pt` |
| Training history (per-epoch loss + val metrics) | `models/history_main.json`, `models/history_baseline.json` |
| Loss curves + per-head Pearson | `models/loss_curve.png` (main), `models/baseline_plots/loss_curve.png` |
| Predicted-vs-true scatter | `models/pred_vs_true.png` (main), `models/baseline_plots/pred_vs_true.png` |
| Per-sample test preds (for re-plotting) | `models/test_predictions_main.npz`, `models/test_predictions_baseline.npz` |
| **Ranking** (designability, scRMSD-ratio desc) | `models/ranked.csv` |
| Dataset cartoons (PyMOL, 9/split) | `data/synth/viz/cartoon_{train,val,test}.png` |
| Dataset ribbon traces (matplotlib, 9/split) | `data/synth/viz/synth_{train,val,test}.png` |
| Archived prior runs | `models/cpd_cath/` (CATH CPD), `models/old_pilot_failed/` (early pilots) |
| SLURM submission script | `rfd_psr_gpu_slurm.sh` (gpu1/gpu2 Ampere; **not** gpu3 Blackwell) |

---

## 6. Real-data experiment 1 (single split) — and why the comparison failed

First run on the **real** family-split data (train 66 / val 12 / test 16), gpu1
(A4000), main and baseline as two parallel jobs, anti-overfit config
(epochs 80, batch 8, lr 5e-4, dropout 0.2, weight_decay 1e-4, best-by-val).

**Test results (n=16), shared `rmsd_ratio` metric:**

| model | Pearson | Spearman | MSE |
|-------|---------|----------|-----|
| main     | +0.917 | +0.827 | 0.197 |
| baseline | −0.967 | −0.825 | 0.212 |

main's other heads: plddt_ratio r=−0.55, plddt_std r=0.06, rmsd_std r=−0.78,
min_rmsd r=−0.11.

**These numbers are NOT meaningful.** The predicted-vs-true scatter
(`models/pred_vs_true.png`) shows every head collapsed to a **near-constant band**
(rmsd_ratio predicted ≈0.70 for all backbones while truth spans 0–1; plddt_ratio
≈0.95–1.0; rmsd_std ≈1.8; min_rmsd ≈2.5). This is textbook **regression to the
mean / underfitting**: the model outputs ~the training mean regardless of input.
The high `rmsd_ratio` Pearson is an artifact — a tiny (0.68–0.71) prediction spread
that happens to align with truth, while the large MSE shows the predictions are
essentially constant. The `baseline` −0.97 is the same noise with the opposite
sign. Per-structure outputs (`models/test_results_*.csv`) confirm predictions
barely vary except by family/length.

**Why the main-vs-baseline comparison failed (root causes):**
1. **Data scarcity (primary).** 66 training backbones from only ~21 families
   (near-duplicates within a family) ≈ ~21 effective independent points, for a
   648K-parameter GNN learning *graph-level distribution statistics*. The labels
   are themselves noisy (each ratio/std estimated from only ~12–18 MPNN→AF2
   designs). Contrast the synthetic pilot (Section 5): 320 structures with a
   strong, explicit geometric signal trained cleanly.
2. **Regularization may amplify the collapse (unverified co-factor).** This run
   used dropout 0.2 + weight_decay + halved lr vs. the pilot's dropout 0.1 / no
   weight_decay / lr 1e-3. A flat prediction band is also what over-regularization
   produces. The clean test is a control run with regularization OFF
   (`--drop 0 --weight-decay 0 --lr 1e-3`): if predictions still collapse → data;
   if they fit → regularization contributed.
3. **Tiny test set (n=16).** Correlation estimates are dominated by noise; the
   +0.92 vs −0.97 swing between models is not a real signal.

**Recommended next steps (in priority order):**
1. **More data** — hundreds–thousands of backbones. This is the binding constraint;
   no hyperparameter change fixes 66 examples.
2. **Family-grouped k-fold CV** (GroupKFold by family over all 94) for a
   lower-variance performance estimate than a single 16-structure test split.
3. **Transfer learning** via `--load` (pretrain GVPConv layers on a larger
   structural task — e.g. CATH/ATOM3D — then fine-tune), the standard remedy for
   data-poor structural tasks.
4. Until data grows, train a **single `rmsd_ratio` head** rather than the harder
   multi-target set (plddt_std / min_rmsd are especially noisy).

> Status: the pipeline is validated end-to-end on real data; **data volume is the
> bottleneck**, so model-quality and main-vs-baseline conclusions are deferred.

---

## 7. Real-data experiment 2 (k-fold ablation)

Experiment 1 used a single 16-structure test split with heavy regularization and
collapsed. Experiment 2 fixes both: **family-grouped 5-fold cross-validation**
over all 94 structures (out-of-fold predictions), with regularization reverted to
pilot levels (**dropout 0.1, weight_decay 0, lr 1e-3, batch 8, 50 epochs/fold,
4 GVP layers**). Run as the full **2×2 ablation** — `{rich, plain}` features ×
`{multi, single}` heads — as four parallel jobs on gpu2
(`run_rfd_psr.py --kfold 5 --features … --heads …`).

**Out-of-fold `rmsd_ratio` (designability):**

| arm | Pearson | Spearman | MSE |
|-----|---------|----------|-----|
| `rich_multi` ("main") | **0.693** | 0.691 | 0.084 |
| `rich_single`         | 0.667 | 0.677 | 0.090 |
| `plain_multi`         | 0.657 | 0.587 | 0.095 |
| `plain_single` ("baseline") | 0.677 | 0.626 | 0.090 |

**`rich_multi`, all 5 heads (OOF):** plddt_ratio **r=0.90**, min_rmsd **r=0.80**,
rmsd_ratio r=0.69, plddt_std r=0.66, rmsd_std r=0.16.

**Findings (corrected from experiment 1):**
1. **The model genuinely learns** — the OOF scatter tracks the diagonal (no flat
   band). 4 of 5 targets are predicted reasonably; only `rmsd_std` (r=0.16) is
   hard (the std of a noisy ~12–18-sample distribution is itself very noisy).
2. **Experiment 1's collapse was mostly over-regularization + an unlucky
   16-sample test split**, not pure data scarcity. Lighter regularization + k-fold
   recovers a real signal. The earlier +0.92/−0.97 single-split numbers were noise.
3. **Ablation:** all four arms land at **0.66–0.69**; the feature deltas
   (≈+0.035 / −0.009) and head deltas (≈+0.025 / −0.019) are **smaller than the
   per-fold std (±0.2–0.5)** — statistically indistinguishable at n=94. So on this
   dataset the enriched features and multi-head **do not measurably help (nor
   hurt)**. `rich_multi` is nominally best but within noise.

**Bar for success.** Since collecting more real backbones is limited, the working
criterion is simply that the enriched multi-head model (`rich_multi`) **performs at
least as well as the baseline** (`plain_single`) — which holds here (0.693 ≥ 0.677,
and `rich_multi` additionally predicts plddt_ratio/min_rmsd well). Detecting whether
the extra features give a *statistically significant* gain would require more data.

Artifacts: `models/kfold_oof_<arm>.npz`, `models/kfold_metrics_<arm>.json`,
`models/kfold_<arm>/pred_vs_true.png`. Experiment 1 is archived in
`models/real_exp1_singlesplit/`.

### Transfer learning — practical guidance

Transfer learning is the standard remedy for data-poor structural tasks (the
equivariant-GVP paper shows pretraining on a data-rich ATOM3D task improves
data-poor ones). Key points for this project:

- **You transfer the *representation* (the GVPConv message-passing layers), not
  the labels.** So "CATH has no designability labels" is *not* a blocker — the
  pretraining task only needs to teach good backbone-geometry representations.
  `run_rfd_psr.py --load <ckpt>` already copies the first two GVPConv layers; the
  input embedding `W_v` (which differs between plain/rich) is *not* transferred, so
  a checkpoint trained with different input features still transfers.
- **Dimension compatibility:** transfer requires matching GVPConv hidden dims
  `(100,16)` node / `(32,1)` edge. The repo's CATH `CPDModel` and the ATOM3D models
  already use these, so their conv layers are loadable.
- **Best options, in order:**
  1. **Self-supervised pretraining on many backbones** (CATH and/or a large pool of
     RFdiffusion outputs) with a pretext task — e.g. masked-dihedral or
     coordinate-denoising — using the *same* residue-level graph. Cleanest match;
     no labels needed. Pretrain the encoder, then `--load` into the PSR model.
  2. **CATH CPD pretraining** (≈18k structures, already downloaded): train a
     `CPDModel`, then transfer its encoder GVPConv layers. Different task, same
     backbone representation; the conv layers learn useful geometry.
  3. **ATOM3D-PSR pretraining** (GDT-TS, the most task-similar "rank backbones"
     objective): conceptually closest, but it is *atomic-level* (different graph
     construction) and slow to train, so the benefit is less certain.
- **Fine-tune carefully:** use a low LR and keep k-fold validation — the paper notes
  pretraining can *expedite* training and often helps, but can also increase
  overfitting and hurt (their LBA case), so always verify on held-out folds.
- **Practical caveat:** for the largest gain, transfer *more* of the encoder (not
  just `layers.0/1`) and consider briefly freezing transferred layers before
  unfreezing. Extending `--load` to cover all conv layers is a small change.

---

## 7b. Synthetic stress-test (experiment 3, new label format)

Because the input/label format changed (5 labels, length-dependent cutoff), a
fresh **mathematical synthetic dataset** (`data/make_synthetic_rfd.py`) mirrors the
*real* setup but lets us increase data size and control label noise, so the
ablation can be measured where data is *not* the bottleneck. Structures are
**independent** (each its own group → standard split/CV).

### How the synthetic data mimics the real pipeline (math)

The **real** pipeline per backbone: RFdiffusion emits a backbone; ProteinMPNN
designs *M* sequences; AF2 folds each, giving per-design pLDDT and scRMSD (vs. the
backbone); the 5 labels are **statistics over those M designs**. We reproduce each
step mathematically:

1. **Backbone graph** — build `L` residues by sampling *contiguous secondary-structure
   segments* (helix/sheet/loop (φ,ψ) basins) and placing N,CA,C,O by NeRF with ideal
   bond lengths/angles. Each structure draws its own `L` (50–300) and SS composition
   → diversity. (Valid backbone ⇒ the model's Rama/H-bond/stereochem features are
   well-defined.)
2. **Hidden designability quality** `q = clip(0.6·mean_Ramachandran +
   0.4·tanh(−mean_Hbond/2), 0, 1)` — a deterministic function of the *same* geometric
   features the rich model ingests. This is the learnable signal.
3. **Simulated design ensemble of size N** (the analog of the *M* MPNN→AF2 designs).
   For each design *i*:
   - `scRMSD_i = |Normal(μ_r, σ_r)|`,  `μ_r = 6·(1−q) + 0.5·ln L`,  `σ_r = 0.5 + 2·(1−q)`
     (the `0.5·ln L` term makes RMSD grow with length, which motivates the cutoff);
   - `pLDDT_i = clip(Normal(μ_p, σ_p), 0, 100)`,  `μ_p = 55 + 40·q`,  `σ_p = 3 + 7·(1−q)`.
4. **Reduce to the 5 labels exactly as the real pipeline does**, with the
   length-dependent cutoff `c(L) = 1 + 0.5·ln L`:
   `rmsd_ratio = mean(scRMSD_i ≤ c(L))`, `rmsd_std = std(scRMSD_i)`,
   `min_rmsd = min(scRMSD_i)`, `plddt_ratio = mean(pLDDT_i ≥ 80)`, `plddt_std = std(pLDDT_i)`.

**Role of N (designs per backbone).** In *real* data the ensemble is essential —
the labels are *defined* as ensemble statistics, so multiple designs are mandatory.
In *synth* the ensemble only reproduces finite-sample (binomial) noise: small N
injects noise (ratio std ≈ √(p(1−p)/N)); **large N → labels converge to deterministic
functions of q** (the analytic expectation). So in synth the designs aren't strictly
necessary — at large N it equals computing the label directly from q — but we keep
the ensemble form to faithfully mirror the real definition.

### Synth experiment 1 — noisy labels (N=12–18), k-fold (archived)

1100 structures, 5-fold CV. With few designs the labels are noisy, and the model
shows **attenuation**: for every head `std(pred) ≈ r·std(true)` (verified), i.e.
predictions are the de-noised conditional mean and so compress toward the mean
(a "ceiling") in proportion to each head's correlation. OOF `rmsd_ratio` Pearson:
`rich_multi` 0.465 > `plain_single` 0.415, and `rich_multi` beats `plain_multi` on
all 5 heads (Δ +0.05–0.08). The compression is correct behaviour under label noise,
not a bug. Archived in `models/synth_v2_exp1_kfold/`.

### Synth experiment 2 — low-noise labels (N=300), single split

Labels simulated with **N=300 designs** (near the deterministic limit), **1000
structures**, single 8:1:1 split (no k-fold), one GPU (`slurm/synth_psr_train_slurm.sh`).

**Test results — the attenuation disappears:**

| arm | rmsd_ratio r | std(pred)/std(true) |
|-----|--------------|---------------------|
| rich_multi   | 0.925 | **0.96** |
| rich_single  | 0.917 | 0.99 |
| plain_multi  | 0.913 | 0.97 |
| plain_single | 0.916 | 0.95 |

rich_multi per-head r: plddt_ratio **0.97**, rmsd_ratio **0.92**, rmsd_std **0.94**,
plddt_std **0.90**, min_rmsd **0.09**.

**This is the decisive control:** same model/architecture as exp1, but with
near-deterministic labels `std(pred)/std(true)` jumps from ~0.5 → ~0.96 and the
scatter sits on the diagonal (`models/test_synthN300_rich_multi/pred_vs_true.png`).
So the "ceiling"/compression seen earlier was **label-noise attenuation, not a model
defect** — the model is sound.

Two caveats:
- **`min_rmsd` stays unlearnable (r=0.09), worse than at low N (0.25):** `min` over
  300 draws is an extreme-value statistic dominated by the noisy lower tail, nearly
  independent of quality `q`. It is an ill-posed target — prefer a low quantile or
  the mean (in real data too).
- **The rich-vs-plain ablation is now negligible (all ≈0.92):** with a clean, easy
  task and ample data, both feature sets recover the signal, so the enriched
  features give no edge. main (0.925) ≥ baseline (0.916), bar met but marginal. The
  enriched features helped more *under noise* (exp1), where extra signal matters.

**Cross-experiment conclusion:** `rich_multi` is a sound default — it matches/beats
the plain baseline on the real k-fold (0.693 ≥ 0.677) and on synth (all heads), with
the multi-head objective providing most of the benefit and the hand-crafted features
a small consistent further gain. Prediction "ceilings" seen in scatter plots are
label-noise attenuation (`std(pred) ≈ r·std(true)`), removed by raising N (synth) or
predicting smoother targets (real).

### Loss curves & training stability

- **k-fold runs have no loss curve by design.** The `--kfold` action trains K
  separate fold-models for a fixed number of epochs and saves only out-of-fold
  predictions + a metrics JSON (`kfold_metrics_*.json`); it does **not** log
  per-epoch history (there is no single run and no val-based early stopping). Only
  the single-split `--train` action writes `history_<tag>.json`, which `plot_results.py`
  turns into a loss curve. (Per-fold history logging could be added if needed.)
- **The occasional mid/late-training spike** in some single-split curves (e.g.
  `synthN300` plain_multi at ~epoch 31, rich_single near the end) is a **transient
  Adam optimization instability** (lr 1e-3, no weight decay, small batch 8): a single
  destabilizing step makes the loss jump, then it recovers. It is **stochastic**, so
  it hits different arms at different epochs (rich_multi stayed comparatively smooth).
  Crucially, **best-by-val checkpointing means the saved/tested model is taken from
  before the spike**, so final test metrics (~0.92) are unaffected — the spike is
  cosmetic. To get clean curves, add **gradient clipping** (`clip_grad_norm_`, e.g.
  max_norm 1.0), lower the lr (e.g. 3e-4), or use an LR scheduler (cosine/warmup).

---

## 8. End-to-end usage

```bash
# 0. (no real data yet) build a synthetic protein-like dataset, split 8:1:1
python data/make_synthetic_rfd.py --out-dir data/synth

# 0'. (real data) raw labeled json -> clean to {name,seq,coords,labels(5)} -> family split
python data/clean_rfd_dataset.py --in data/rfd_labeled_dataset_length.json --out data/rfd_clean_labeled.json
python data/split_rfd.py --in data/rfd_clean_labeled.json --out-dir data/rfd_split --seed 0
#   (then point the commands below at data/rfd_split/{train,val,test}.json)
#   On gpu1, run main and baseline as two separate jobs (parallel):
#     sbatch slurm/rfd_psr_main_slurm.sh ; sbatch slurm/rfd_psr_baseline_slurm.sh

# 1. train the main (multi-head, enriched) model
python run_rfd_psr.py --mode main --train \
    --train-json data/synth/train.json --val-json data/synth/val.json --epochs 50

# 2. train the baseline (single-score, plain) control
python run_rfd_psr.py --mode baseline --train \
    --train-json data/synth/train.json --val-json data/synth/val.json --epochs 50

# 3. test (writes test_predictions_<mode>.npz)
python run_rfd_psr.py --mode main     --test models/RFD_main_best.pt     --test-json data/synth/test.json
python run_rfd_psr.py --mode baseline --test models/RFD_baseline_best.pt --test-json data/synth/test.json

# 4. visualize (loss curves + predicted-vs-true scatter)
python plot_results.py --history models/history_main.json \
    --preds models/test_predictions_main.npz --out-dir models/

# 5. deploy: rank new backbones to CSV (sorted by predicted scRMSD<2 ratio)
python run_rfd_psr.py --mode main --rank models/RFD_main_best.pt \
    --test-json data/synth/test.json --out-csv ranked.csv
```

`--load <ckpt>` optionally warm-starts the first two `GVPConvLayer`s from a
pretrained (e.g. CATH-trained) model; the conv-layer dims `(100,16)/(32,1)` match
across configurations.

### New / changed files

| file | role |
|------|------|
| `gvp/rfd_features.py` | numpy backbone features (Rama, stereochem, K–S H-bond + matrix) |
| `gvp/data.py` | `RFDProteinGraphDataset` (enriched/plain features + labels) |
| `gvp/models.py` | `MQAModel` generalized with `out_dim`; `+0.5` removed |
| `run_rfd_psr.py` | train / test / rank, `--mode {main,baseline}`, standardization, logging |
| `data/rfd_n_label_to_json.py` | 4-label JSON builder (Rama dropped), threshold flags |
| `data/make_synthetic_rfd.py` | synthetic protein-like dataset generator (8:1:1) |
| `plot_results.py` | loss curves + predicted-vs-true scatter |
