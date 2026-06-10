# GVP-GNN for RFdiffusion Backbone Designability

A fast surrogate for the expensive **RFdiffusion → ProteinMPNN → AlphaFold2**
self-consistency loop. Given a single RFdiffusion backbone (**backbone-only,
`seq_in=False`**), a GVP-GNN predicts — from backbone geometry alone —
distribution-level statistics of the MPNN→AF2 designs derived from that backbone,
so candidate backbones can be ranked/triaged **without** running the full pipeline.

> **Full methods, architecture diagram, experiments and results:
> see [`RFD_PSR.md`](RFD_PSR.md).** This README is a short overview.

This repository builds on the **GVP-GNN** implementation from
[`drorlab/gvp-pytorch`](https://github.com/drorlab/gvp-pytorch) (MIT License). The
original core modules in [`gvp/`](gvp/) (`__init__.py`, `data.py`, `models.py`,
`atom3d.py`) are retained and extended; the original license and copyright are kept
in [`LICENSE`](LICENSE). See **Acknowledgements & Citation** below.

---

## What's new here

- **Task:** predict per-backbone designability statistics (5 regression targets):
  `plddt_ratio`, `plddt_std`, `rmsd_ratio` (fraction of designs under a
  length-dependent scRMSD cutoff), `rmsd_std`, `min_rmsd`.
  *(min_rmsd is the one ill-posed target — see `RFD_PSR.md`; prefer a low quantile.)*
- **Features** (`gvp/rfd_features.py`): force-field-free backbone analysis added to
  the node embedding — **Ramachandran** favourability, **stereochemistry** detectors,
  **Kabsch–Sander H-bond** energy — plus a per-edge H-bond feature
  (node `6→13`, edge `32→33`).
- **Model** (`gvp/models.py`): `MQAModel` generalized to **multi-head** regression
  (`out_dim`), with z-score target standardization.
- **Two axes for ablation:** `--features {rich,plain}` × `--heads {multi,single}`.
- **Data:** real labeling pipeline (`data/rfd_n_label_to_json.py` →
  `data/clean_rfd_dataset.py`) and a mathematical synthetic generator that mimics
  the real ensemble (`data/make_synthetic_rfd.py`).
- **Training/eval** (`run_rfd_psr.py`): single split (`--train`) or family-grouped
  k-fold (`--kfold`), test metrics, ranking CSV; plots via `plot_results.py`;
  SLURM drivers in [`slurm/`](slurm/).

## Quickstart

```bash
# 1) build the dataset from RFD PDBs + AF2 outputs, then clean + split
python data/rfd_n_label_to_json.py --rfd_dir <rfd> --af2_dir <af2> --out_json data/rfd_labeled.json
python data/clean_rfd_dataset.py --in data/rfd_labeled.json --out data/rfd_clean_labeled.json
python data/split_rfd.py --in data/rfd_clean_labeled.json --out-dir data/rfd_split --seed 0

# 2) train the main model (enriched features, multi-head) and the plain baseline
python run_rfd_psr.py --train --features rich  --heads multi  \
    --train-json data/rfd_split/train.json --val-json data/rfd_split/val.json
python run_rfd_psr.py --train --features plain --heads single \
    --train-json data/rfd_split/train.json --val-json data/rfd_split/val.json

# 3) family-grouped k-fold ablation over the whole set
python run_rfd_psr.py --kfold 5 --features rich --heads multi --data data/rfd_clean_labeled.json

# 4) score + rank new backbones to CSV
python run_rfd_psr.py --rank models/RFD_rich_multi_best.pt --features rich --heads multi \
    --test-json data/rfd_split/test.json --out-csv ranked.csv
```

> **Note:** the `data/*_split/` train/val/test files are reproducible from the
> canonical JSONs with `data/split_rfd.py --seed 0` (byte-identical), so they are not
> committed. The large CATH datasets and ATOM3D LMDB are gitignored — fetch CATH via
> `data/getCATH.sh`.

## Repository layout

```
gvp/                core GVP-GNN (from drorlab/gvp-pytorch) + rfd_features.py
run_rfd_psr.py      train / k-fold / test / rank for the RFD scorer
run_cpd.py, run_atom3d.py   original GVP-GNN task scripts
data/               labeling, cleaning, splitting, synthetic generation, viz
plot_results.py     loss curves + predicted-vs-true scatter
slurm/              SLURM submission scripts and run logs
RFD_PSR.md          full documentation (methods, architecture, experiments)
```

---

## Acknowledgements & Citation

The core GVP-GNN architecture and `gvp/` modules are from Jing et al.; this project
extends them for RFdiffusion designability scoring. Please cite the original work:

```bibtex
@inproceedings{jing2021learning,
    title={Learning from Protein Structure with Geometric Vector Perceptrons},
    author={Bowen Jing and Stephan Eismann and Patricia Suriana and Raphael John Lamarre Townshend and Ron Dror},
    booktitle={International Conference on Learning Representations},
    year={2021},
    url={https://openreview.net/forum?id=1YLJDvSx6J4}
}

@article{jing2021equivariant,
  title={Equivariant Graph Neural Networks for 3D Macromolecular Structure},
  author={Jing, Bowen and Eismann, Stephan and Soni, Pratham N and Dror, Ron O},
  journal={arXiv preprint arXiv:2106.03843},
  year={2021}
}
```

Portions of the input data pipeline were adapted from
[Ingraham et al., NeurIPS 2019](https://github.com/jingraham/neurips19-graph-protein-design).

## License

MIT — see [`LICENSE`](LICENSE). Original copyright © 2020 Bowen Jing, Stephan
Eismann, Pratham Soni, Patricia Suriana, Raphael Townshend, Ron Dror. This
derivative work is distributed under the same MIT license.
