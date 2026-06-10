"""
plot_results.py

Visualize training / evaluation of the RFD designability scorer.

  --history models/history_main.json   -> loss curves + per-head val Pearson
  --preds   models/test_predictions_main.npz -> predicted-vs-true scatter

  python plot_results.py --history models/history_main.json \
      --preds models/test_predictions_main.npz --out-dir models/
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_history(history_path, out_dir):
    with open(history_path) as f:
        history = json.load(f)
    epochs = [h['epoch'] for h in history]
    train = [h['train_loss'] for h in history]
    val = [h['val_loss'] for h in history]

    # per-head val Pearson over epochs
    names = list(history[0].get('val_metrics', {}).keys())
    pear = {n: [h['val_metrics'][n]['pearson'] for h in history] for n in names}

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(epochs, train, label='train', lw=2)
    ax[0].plot(epochs, val, label='val', lw=2)
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss (standardized MSE)')
    ax[0].set_title('Loss curves'); ax[0].legend(); ax[0].grid(alpha=0.3)

    for n in names:
        ax[1].plot(epochs, pear[n], label=n, lw=2)
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('val Pearson r')
    ax[1].set_title('Per-head validation Pearson'); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_ylim(-0.1, 1.0)

    fig.tight_layout()
    path = os.path.join(out_dir, 'loss_curve.png')
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def plot_preds(preds_path, out_dir):
    d = np.load(preds_path, allow_pickle=True)
    preds, targets = d['preds'], d['targets']
    names = [str(x) for x in d['label_names']]
    k = len(names)

    fig, ax = plt.subplots(1, k, figsize=(4.2 * k, 4.2), squeeze=False)
    ax = ax[0]
    for i, name in enumerate(names):
        t, p = targets[:, i], preds[:, i]
        ax[i].scatter(t, p, s=10, alpha=0.5)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax[i].plot([lo, hi], [lo, hi], 'k--', lw=1)
        r = np.corrcoef(t, p)[0, 1] if np.std(p) > 0 and np.std(t) > 0 else 0.0
        mse = np.mean((t - p) ** 2)
        ax[i].set_title(f"{name}\nr={r:.3f}  MSE={mse:.4f}")
        ax[i].set_xlabel('true'); ax[i].set_ylabel('predicted'); ax[i].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, 'pred_vs_true.png')
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--history', default=None, help='history_<mode>.json')
    p.add_argument('--preds', default=None, help='test_predictions_<mode>.npz')
    p.add_argument('--out-dir', dest='out_dir', default='.')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.history:
        plot_history(args.history, args.out_dir)
    if args.preds:
        plot_preds(args.preds, args.out_dir)
    if not args.history and not args.preds:
        print("Provide --history and/or --preds")


if __name__ == "__main__":
    main()
