"""
visualize_synth.py

Render synthetic backbones (train/val/test) as ribbon-style / graph-style 3D
figures so the synthetic dataset can be eyeballed.

For each split it draws a grid of sampled structures:
  * a smooth Cα "ribbon" trace (Catmull-Rom / spline), rainbow-coloured N -> C
  * optional faint kNN graph edges (the actual GVP message-passing graph)
The per-structure title shows the 4 labels.

  python data/visualize_synth.py --synth-dir data/synth --out-dir data/synth/viz
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

try:
    from scipy.interpolate import splprep, splev
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def _smooth(ca, n_out=None):
    """Catmull-Rom-ish smooth curve through Cα points (for the ribbon look)."""
    L = len(ca)
    if L < 4 or not _HAVE_SCIPY:
        return ca
    n_out = n_out or L * 6
    try:
        tck, u = splprep(ca.T, s=0, k=3)
        uu = np.linspace(0, 1, n_out)
        return np.stack(splev(uu, tck), axis=1)
    except Exception:
        return ca


def _color_segments(curve, cmap='turbo'):
    pts = curve.reshape(-1, 1, 3)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    c = plt.get_cmap(cmap)(np.linspace(0, 1, len(segs)))
    return segs, c


def _knn_edges(ca, k=30):
    d = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    k = min(k, len(ca) - 1)
    nn = np.argsort(d, axis=1)[:, :k]
    segs = []
    for i in range(len(ca)):
        for j in nn[i]:
            segs.append([ca[i], ca[j]])
    return np.array(segs)


def plot_split(entries, split, out_dir, n_show=9, k=30, show_graph=True):
    n_show = min(n_show, len(entries))
    idx = np.linspace(0, len(entries) - 1, n_show).astype(int)
    ncol = 3
    nrow = int(np.ceil(n_show / ncol))
    fig = plt.figure(figsize=(4.2 * ncol, 4.0 * nrow))

    for s, i in enumerate(idx):
        e = entries[i]
        coords = np.asarray(e['coords'], dtype=np.float32)   # (L,4,3)
        ca = coords[:, 1]                                     # Cα
        ax = fig.add_subplot(nrow, ncol, s + 1, projection='3d')

        if show_graph:
            ge = _knn_edges(ca, k=k)
            ax.add_collection3d(Line3DCollection(
                ge, colors=(0.6, 0.6, 0.6, 0.05), linewidths=0.3))

        curve = _smooth(ca)
        segs, cols = _color_segments(curve)
        ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=2.5))
        ax.scatter(ca[:, 0], ca[:, 1], ca[:, 2], c=np.linspace(0, 1, len(ca)),
                   cmap='turbo', s=6)

        # equal aspect
        c = ca.mean(0)
        r = (ca.max(0) - ca.min(0)).max() / 2 + 1
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        pl, ps, rr, rs = e['labels']
        ax.set_title(f"{e['name']} (L={len(ca)})\n"
                     f"rmsd_ratio={rr:.2f} plddt_ratio={pl:.2f}", fontsize=8)

    sub = "ribbon = Cα trace N→C" + ("; faint = kNN graph" if show_graph else "")
    fig.suptitle(f"Synthetic {split} backbones ({sub})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(out_dir, f"synth_{split}.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--synth-dir', dest='synth_dir', default='data/synth')
    p.add_argument('--out-dir', dest='out_dir', default='data/synth/viz')
    p.add_argument('--n-show', dest='n_show', type=int, default=9)
    p.add_argument('--k', type=int, default=30)
    p.add_argument('--no-graph', dest='no_graph', action='store_true',
                   help='hide the faint kNN graph edges')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for split in ('train', 'val', 'test'):
        path = os.path.join(args.synth_dir, f"{split}.json")
        if not os.path.isfile(path):
            print(f"skip {split}: {path} not found"); continue
        with open(path) as f:
            entries = json.load(f)
        plot_split(entries, split, args.out_dir, n_show=args.n_show,
                   k=args.k, show_graph=not args.no_graph)


if __name__ == "__main__":
    main()
