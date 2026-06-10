"""
split_rfd.py

Family-aware train/val/test split for the cleaned RFD dataset.

Entries whose `name` shares a prefix (everything before the trailing `_<number>`)
come from the same design family; putting members of one family in different
splits would leak information. So we assign WHOLE families to splits, targeting
an 8:1:1 structure-count ratio.

  python data/split_rfd.py --in data/rfd_clean.json --out-dir data/rfd_split --seed 0
"""

import argparse
import json
import os
import re
import random
from collections import defaultdict


def family(name):
    return re.sub(r'_\d+$', '', name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='inp', required=True)
    p.add_argument('--out-dir', dest='out_dir', default='data/rfd_split')
    p.add_argument('--val-frac', type=float, default=0.1)
    p.add_argument('--test-frac', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    with open(args.inp) as f:
        data = json.load(f)
    by_fam = defaultdict(list)
    for e in data:
        by_fam[family(e['name'])].append(e)

    fams = sorted(by_fam.keys())
    random.Random(args.seed).shuffle(fams)

    n = len(data)
    n_test_target = round(n * args.test_frac)
    n_val_target = round(n * args.val_frac)

    splits = {'test': [], 'val': [], 'train': []}
    counts = {'test': 0, 'val': 0, 'train': 0}
    for fam in fams:
        members = by_fam[fam]
        if counts['test'] < n_test_target:
            tgt = 'test'
        elif counts['val'] < n_val_target:
            tgt = 'val'
        else:
            tgt = 'train'
        splits[tgt].extend(members)
        counts[tgt] += len(members)

    os.makedirs(args.out_dir, exist_ok=True)
    for split in ('train', 'val', 'test'):
        path = os.path.join(args.out_dir, f"{split}.json")
        with open(path, 'w') as f:
            json.dump(splits[split], f)
        fam_set = {family(e['name']) for e in splits[split]}
        print(f"[{split}] {len(splits[split])} structures, {len(fam_set)} families -> {path}")

    # leakage check
    fam_of = {s: {family(e['name']) for e in splits[s]} for s in splits}
    overlap = (fam_of['train'] & fam_of['val']) | (fam_of['train'] & fam_of['test']) \
        | (fam_of['val'] & fam_of['test'])
    print("family overlap across splits:", overlap if overlap else "none (OK)")


if __name__ == "__main__":
    main()
