"""
clean_rfd_dataset.py

Normalize a raw RFD-labeled JSON into the minimal schema the model consumes:
each entry keeps only {name, seq, coords, labels}, where

    labels = [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std, min_rmsd]

- rmsd_ratio / rmsd_std / min_rmsd are RE-COMPUTED from the authoritative raw
  per-design list `rmsd_all` (and the stored `rmsd_cutoff_used`), so they are
  exact and self-consistent.
- plddt_ratio / plddt_std are copied from the existing labels[0:2] (the raw
  per-design pLDDT list is not stored, so they cannot be recomputed).
- All other keys (n_designs, rmsd_cutoff_used, rmsd_all, plddt_per_res,
  resdev_per_res, and any extra/unknown label slots) are dropped.

The original file is left untouched; a new cleaned file is written.

  python data/clean_rfd_dataset.py --in data/rfd_labeled_dataset_length.json \
      --out data/rfd_clean.json
"""

import argparse
import json

import numpy as np


def clean_entry(e):
    labels = e.get('labels', [])
    plddt_ratio = float(labels[0]) if len(labels) > 0 else 0.0
    plddt_std = float(labels[1]) if len(labels) > 1 else 0.0

    ra = e.get('rmsd_all')
    if ra:  # recompute from raw
        ra = np.asarray(ra, dtype=np.float64)
        cutoff = float(e.get('rmsd_cutoff_used', 2.0))
        rmsd_ratio = float(np.mean(ra <= cutoff))
        rmsd_std = float(ra.std())
        min_rmsd = float(ra.min())
    else:   # fall back to stored labels
        rmsd_ratio = float(labels[2]) if len(labels) > 2 else 0.0
        rmsd_std = float(labels[3]) if len(labels) > 3 else 0.0
        min_rmsd = float(e.get('min_rmsd', 0.0))

    return {
        'name': e['name'],
        'seq': e['seq'],
        'coords': e['coords'],
        'labels': [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std, min_rmsd],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='inp', required=True)
    p.add_argument('--out', dest='out', required=True)
    args = p.parse_args()

    with open(args.inp) as f:
        data = json.load(f)
    cleaned = [clean_entry(e) for e in data]
    with open(args.out, 'w') as f:
        json.dump(cleaned, f)

    labs = np.array([e['labels'] for e in cleaned])
    names = ['plddt_ratio', 'plddt_std', 'rmsd_ratio', 'rmsd_std', 'min_rmsd']
    print(f"Cleaned {len(cleaned)} entries -> {args.out}")
    print("kept keys per entry: name, seq, coords, labels(5)")
    for i, n in enumerate(names):
        print(f"  {n:12s} min {labs[:,i].min():.3f}  max {labs[:,i].max():.3f}  "
              f"mean {labs[:,i].mean():.3f}  std {labs[:,i].std():.3f}")


if __name__ == "__main__":
    main()
