"""
run_rfd_psr.py

Train / evaluate a GVP-GNN designability scorer for RFdiffusion backbones.

Model configuration is decoupled into two axes so the 2x2 ablation can be run:
  --features {rich, plain}
       rich  : backbone-analysis node features (Ramachandran + stereochem +
               Kabsch-Sander H-bond) AND a per-edge H-bond feature.
               node_in=(13,3) edge_in=(33,1)
       plain : the stock GVP features only.  node_in=(6,3) edge_in=(32,1)
  --heads {multi, single}
       multi : predict all 5 labels [plddt_ratio, plddt_std, rmsd_ratio,
               rmsd_std, min_rmsd]   (out_dim=5)
       single: predict only rmsd_ratio (the designability metric)  (out_dim=1)

The four ablation arms:
  rich_multi  (= "main"),  rich_single,  plain_multi,  plain_single (= "baseline")

Actions (exactly one):
  --train        single train/val split -> best-by-val checkpoint
  --test PATH    evaluate a checkpoint on --test-json
  --rank PATH    score + rank backbones to CSV
  --kfold K      family-grouped K-fold CV over --data (out-of-fold metrics)

Labels are z-score standardized using train-fold statistics and de-standardized
for metrics / ranking. Length-dependent rmsd cutoff = 1 + 0.5*ln(L) is computed
from the input and reported alongside predictions (it is not a prediction target).
"""

import argparse
import os
import re
import time
import json
import csv
import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import tqdm
import scipy.stats as stats
import sklearn.metrics as sk_metrics
from sklearn.model_selection import GroupKFold
import torch_geometric

import gvp.data
import gvp.models

print = partial(print, flush=True)

# label layout produced by data/clean_rfd_dataset.py
LABEL_NAMES = ['plddt_ratio', 'plddt_std', 'rmsd_ratio', 'rmsd_std', 'min_rmsd']
RMSD_RATIO_IDX = 2  # headline designability metric (length-corrected scRMSD ratio)

NODE_H_DIM = (100, 16)
EDGE_H_DIM = (32, 1)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def make_cfg(features, heads):
    if features == 'rich':
        extra, node_in, edge_in = True, (13, 3), (33, 1)
    else:
        extra, node_in, edge_in = False, (6, 3), (32, 1)
    if heads == 'multi':
        out_dim, label_indices, label_names = len(LABEL_NAMES), None, list(LABEL_NAMES)
    else:  # single -> rmsd_ratio only
        out_dim, label_indices, label_names = 1, [RMSD_RATIO_IDX], [LABEL_NAMES[RMSD_RATIO_IDX]]
    return dict(extra=extra, node_in=node_in, edge_in=edge_in, out_dim=out_dim,
                label_indices=label_indices, label_names=label_names,
                features=features, heads=heads)


def family(name):
    return re.sub(r'_\d+$', '', name)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def dataset_from_entries(entries, cfg):
    return gvp.data.RFDProteinGraphDataset(
        entries, extra_node_features=cfg['extra'], label_indices=cfg['label_indices'])


def build_dataset(json_path, cfg):
    with open(json_path) as f:
        return dataset_from_entries(json.load(f), cfg)


def length_map(json_path):
    with open(json_path) as f:
        data = json.load(f)
    return {e['name']: len(e['coords']) for e in data}


def rmsd_cutoff(L):
    """Length-dependent scRMSD cutoff used to define rmsd_ratio: 1 + 0.5*ln(L)."""
    return 1.0 + 0.5 * math.log(L)


def label_matrix(dataset, cfg):
    labels = np.array([e['labels'] for e in dataset.data_list], dtype=np.float32)
    if cfg['label_indices'] is not None:
        labels = labels[:, cfg['label_indices']]
    return labels


def standardizers(train_set, cfg, device):
    labs = label_matrix(train_set, cfg)
    mean_np = labs.mean(0)
    std_np = labs.std(0)
    std_np[std_np < 1e-6] = 1.0
    return (mean_np, std_np,
            torch.tensor(mean_np, dtype=torch.float32, device=device),
            torch.tensor(std_np, dtype=torch.float32, device=device))


def build_model(cfg, device, drop_rate=0.1, num_layers=4):
    return gvp.models.MQAModel(
        cfg['node_in'], NODE_H_DIM, cfg['edge_in'], EDGE_H_DIM,
        seq_in=False, num_layers=num_layers, out_dim=cfg['out_dim'],
        drop_rate=drop_rate).to(device)


def forward_batch(model, batch, cfg, device):
    batch = batch.to(device)
    pred = model((batch.node_s, batch.node_v), batch.edge_index,
                 (batch.edge_s, batch.edge_v), batch=batch.batch)
    n = batch.num_graphs
    return pred.view(n, cfg['out_dim']), batch.y.view(n, cfg['out_dim'])


def loop(loader, model, cfg, device, mean, std, optimizer=None):
    loss_fn = nn.MSELoss()
    t = tqdm.tqdm(loader)
    total_loss, total_count = 0.0, 0
    for batch in t:
        if optimizer:
            optimizer.zero_grad()
        try:
            pred, y = forward_batch(model, batch, cfg, device)
            loss = loss_fn(pred, (y - mean) / std)
            if optimizer:
                loss.backward()
                optimizer.step()
        except RuntimeError as e:
            if "CUDA out of memory" not in str(e):
                raise
            torch.cuda.empty_cache()
            print('Skipped batch due to OOM')
            continue
        total_loss += float(loss)
        total_count += 1
        t.set_description(f"Loss: {total_loss / max(total_count, 1):.6f}")
    return total_loss / max(total_count, 1)


@torch.no_grad()
def collect_predictions(loader, model, cfg, device, mean, std):
    model.eval()
    preds, targets, names = [], [], []
    for batch in tqdm.tqdm(loader):
        pred, y = forward_batch(model, batch, cfg, device)
        preds.append((pred * std + mean).cpu().numpy())
        targets.append(y.cpu().numpy())
        names.extend(batch.name if isinstance(batch.name, list) else [batch.name])
    return np.concatenate(preds, 0), np.concatenate(targets, 0), names


def eval_metrics(preds, targets, cfg):
    out = {}
    for i, name in enumerate(cfg['label_names']):
        p, t = preds[:, i], targets[:, i]
        ok = np.std(p) > 0 and np.std(t) > 0
        out[name] = dict(
            mse=float(sk_metrics.mean_squared_error(t, p)),
            pearson=float(stats.pearsonr(t, p)[0]) if ok else 0.0,
            spearman=float(stats.spearmanr(t, p)[0]) if ok else 0.0)
    return out


# --------------------------------------------------------------------------- #
# actions
# --------------------------------------------------------------------------- #
def train(args, cfg, device):
    train_set = build_dataset(args.train_json, cfg)
    val_set = build_dataset(args.val_json, cfg)
    dl = partial(torch_geometric.data.DataLoader,
                 num_workers=args.num_workers, batch_size=args.batch)
    train_loader, val_loader = dl(train_set, shuffle=True), dl(val_set, shuffle=False)

    mean_np, std_np, mean, std = standardizers(train_set, cfg, device)
    print(f"Label mean: {mean_np}  std: {std_np}")

    model = build_model(cfg, device, drop_rate=args.drop, num_layers=args.gvp_layers)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    if args.load:
        transfer_weights(model, args.load)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(args.models_dir, exist_ok=True)
    best_path, best_val, history = None, np.inf, []

    def save(path):
        torch.save({'model_state_dict': model.state_dict(),
                    'label_mean': mean_np, 'label_std': std_np,
                    'tag': args.tag, 'features': cfg['features'], 'heads': cfg['heads'],
                    'out_dim': cfg['out_dim'], 'label_indices': cfg['label_indices'],
                    'args': vars(args)}, path)

    for epoch in range(args.epochs):
        model.train()
        tr_loss = loop(train_loader, model, cfg, device, mean, std, optimizer)
        model.eval()
        va_loss = loop(val_loader, model, cfg, device, mean, std)
        preds, targets, _ = collect_predictions(val_loader, model, cfg, device, mean, std)
        metrics = eval_metrics(preds, targets, cfg)

        if va_loss < best_val:
            best_val = va_loss
            best_path = f"{args.models_dir}/RFD_{args.tag}_best.pt"
            save(best_path)

        history.append({'epoch': epoch, 'train_loss': tr_loss, 'val_loss': va_loss,
                        'val_metrics': metrics})
        with open(f"{args.models_dir}/history_{args.tag}.json", 'w') as f:
            json.dump(history, f, indent=2)

        rmsd = metrics.get('rmsd_ratio', {})
        print(f"EPOCH {epoch:03d}  train={tr_loss:.5f}  val={va_loss:.5f}  "
              f"rmsd_ratio[pearson={rmsd.get('pearson', float('nan')):.3f} "
              f"mse={rmsd.get('mse', float('nan')):.4f}]  BEST={best_val:.5f}")

    print(f"\nBest model: {best_path} (val loss {best_val:.5f})")


def kfold(args, cfg, device):
    """Family-grouped K-fold CV: out-of-fold predictions over the whole dataset."""
    with open(args.data) as f:
        data = json.load(f)
    groups = np.array([family(e['name']) for e in data])
    n = len(data)
    n_groups = len(set(groups))
    K = min(args.kfold, n_groups)
    print(f"K-fold CV: tag={args.tag}  n={n}  families={n_groups}  folds={K}")

    gkf = GroupKFold(n_splits=K)
    dl = partial(torch_geometric.data.DataLoader,
                 num_workers=args.num_workers, batch_size=args.batch)
    oof_pred = np.zeros((n, cfg['out_dim']), dtype=np.float32)
    oof_true = np.zeros((n, cfg['out_dim']), dtype=np.float32)
    oof_name = [''] * n
    fold_metrics = []

    for fold, (tr, te) in enumerate(gkf.split(np.arange(n), groups=groups)):
        train_set = dataset_from_entries([data[i] for i in tr], cfg)
        test_set = dataset_from_entries([data[i] for i in te], cfg)
        mean_np, std_np, mean, std = standardizers(train_set, cfg, device)

        model = build_model(cfg, device, drop_rate=args.drop, num_layers=args.gvp_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
        train_loader = dl(train_set, shuffle=True)
        for _ in range(args.epochs):
            model.train()
            loop(train_loader, model, cfg, device, mean, std, optimizer)

        preds, targets, names = collect_predictions(
            dl(test_set, shuffle=False), model, cfg, device, mean, std)
        m = eval_metrics(preds, targets, cfg)
        fold_metrics.append(m)
        for k, gi in enumerate(te):
            oof_pred[gi] = preds[k]; oof_true[gi] = targets[k]; oof_name[gi] = names[k]
        rr = m.get('rmsd_ratio', {})
        print(f"[fold {fold + 1}/{K}] n_test={len(te)}  "
              f"rmsd_ratio pearson={rr.get('pearson', float('nan')):.3f} "
              f"mse={rr.get('mse', float('nan')):.4f}")

    oof_m = eval_metrics(oof_pred, oof_true, cfg)
    print("\n=== Out-of-fold (pooled) metrics ===")
    for name, mm in oof_m.items():
        marker = '  <-- designability metric' if name == 'rmsd_ratio' else ''
        print(f"{name:<12} | MSE {mm['mse']:.4f} | Pearson {mm['pearson']:.4f} | "
              f"Spearman {mm['spearman']:.4f}{marker}")
    if 'rmsd_ratio' in cfg['label_names']:
        pf = [fm['rmsd_ratio']['pearson'] for fm in fold_metrics]
        print(f"per-fold rmsd_ratio Pearson: {np.mean(pf):.3f} ± {np.std(pf):.3f}")

    os.makedirs(args.models_dir, exist_ok=True)
    npz = os.path.join(args.models_dir, f"kfold_oof_{args.tag}.npz")
    np.savez(npz, preds=oof_pred, targets=oof_true,
             label_names=np.array(cfg['label_names']),
             names=np.array(oof_name))
    with open(os.path.join(args.models_dir, f"kfold_metrics_{args.tag}.json"), 'w') as f:
        json.dump({'tag': args.tag, 'features': cfg['features'], 'heads': cfg['heads'],
                   'folds': K, 'oof': oof_m, 'per_fold': fold_metrics}, f, indent=2)
    print(f"\nSaved OOF predictions -> {npz}")


def test(args, cfg, device):
    ckpt = torch.load(args.test, map_location=device, weights_only=False)
    mean_np, std_np, model = restore(ckpt, cfg, device)
    mean = torch.tensor(mean_np, dtype=torch.float32, device=device)
    std = torch.tensor(std_np, dtype=torch.float32, device=device)

    test_loader = torch_geometric.data.DataLoader(
        build_dataset(args.test_json, cfg), num_workers=args.num_workers, batch_size=args.batch)
    preds, targets, names = collect_predictions(test_loader, model, cfg, device, mean, std)
    metrics = eval_metrics(preds, targets, cfg)

    print("\n--- Test Evaluation (de-standardized) ---")
    for name, m in metrics.items():
        marker = '  <-- shared comparison metric' if name == 'rmsd_ratio' else ''
        print(f"{name:<12} | MSE {m['mse']:.4f} | Pearson {m['pearson']:.4f} | "
              f"Spearman {m['spearman']:.4f}{marker}")

    os.makedirs(args.models_dir, exist_ok=True)
    npz = os.path.join(args.models_dir, f"test_predictions_{args.tag}.npz")
    np.savez(npz, preds=preds, targets=targets, label_names=np.array(cfg['label_names']))

    Lmap = length_map(args.test_json)
    out_csv = os.path.join(args.models_dir, f"test_results_{args.tag}.csv")
    cols = ['name', 'length', 'rmsd_cutoff']
    for nm in cfg['label_names']:
        cols += [f'{nm}_true', f'{nm}_pred']
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for i, nm in enumerate(names):
            L = Lmap.get(nm, 0)
            row = {'name': nm, 'length': L,
                   'rmsd_cutoff': round(rmsd_cutoff(L), 4) if L else ''}
            for j, lab in enumerate(cfg['label_names']):
                row[f'{lab}_true'] = round(float(targets[i, j]), 4)
                row[f'{lab}_pred'] = round(float(preds[i, j]), 4)
            w.writerow(row)
    print(f"\nSaved per-sample predictions -> {npz}")
    print(f"Saved per-structure results (with length + rmsd_cutoff) -> {out_csv}")


def rank(args, cfg, device):
    ckpt = torch.load(args.rank, map_location=device, weights_only=False)
    mean_np, std_np, model = restore(ckpt, cfg, device)
    mean = torch.tensor(mean_np, dtype=torch.float32, device=device)
    std = torch.tensor(std_np, dtype=torch.float32, device=device)

    loader = torch_geometric.data.DataLoader(
        build_dataset(args.test_json, cfg), num_workers=args.num_workers, batch_size=args.batch)
    preds, _, names = collect_predictions(loader, model, cfg, device, mean, std)
    Lmap = length_map(args.test_json)

    def meta(nm):
        L = Lmap.get(nm, 0)
        return {'name': nm, 'length': L, 'rmsd_cutoff': round(rmsd_cutoff(L), 4) if L else ''}

    if cfg['out_dim'] == 1:
        rows = [{**meta(n), 'pred_rmsd_ratio': float(preds[i, 0])} for i, n in enumerate(names)]
        cols = ['name', 'length', 'rmsd_cutoff', 'pred_rmsd_ratio']
    else:
        rows = [{**meta(n),
                 'pred_rmsd_ratio': float(preds[i, 2]), 'pred_rmsd_std': float(preds[i, 3]),
                 'pred_min_rmsd': float(preds[i, 4]), 'pred_plddt_ratio': float(preds[i, 0]),
                 'pred_plddt_std': float(preds[i, 1])} for i, n in enumerate(names)]
        cols = ['name', 'length', 'rmsd_cutoff', 'pred_rmsd_ratio', 'pred_rmsd_std',
                'pred_min_rmsd', 'pred_plddt_ratio', 'pred_plddt_std']

    rows.sort(key=lambda r: r['pred_rmsd_ratio'], reverse=True)
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"Ranked {len(rows)} backbones -> {args.out_csv} (desc by predicted rmsd_ratio)")


# --------------------------------------------------------------------------- #
# checkpoint utilities
# --------------------------------------------------------------------------- #
def restore(ckpt, cfg, device):
    mean_np = np.asarray(ckpt['label_mean'], dtype=np.float32)
    std_np = np.asarray(ckpt['label_std'], dtype=np.float32)
    nl = ckpt.get('args', {}).get('gvp_layers', 4)
    model = build_model(cfg, device, num_layers=nl)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return mean_np, std_np, model


def transfer_weights(model, path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    params = ckpt['model_state_dict'] if isinstance(ckpt, dict) and \
        'model_state_dict' in ckpt else ckpt
    state_dict = model.state_dict()
    with torch.no_grad():
        for name, p in params.items():
            if name in state_dict and name[:8] in ['layers.0', 'layers.1'] \
                    and state_dict[name].shape == p.shape:
                print("Transferring weight:", name)
                state_dict[name].copy_(p)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="GVP-GNN RFdiffusion designability scorer")
    p.add_argument('--features', choices=['rich', 'plain'], default='rich')
    p.add_argument('--heads', choices=['multi', 'single'], default='multi')
    p.add_argument('--tag', type=str, default=None, help='output name; default {features}_{heads}')
    p.add_argument('--data', type=str, default=None, help='full json for --kfold')
    p.add_argument('--train-json', dest='train_json', type=str, default=None)
    p.add_argument('--val-json', dest='val_json', type=str, default=None)
    p.add_argument('--test-json', dest='test_json', type=str, default=None)
    p.add_argument('--models-dir', dest='models_dir', type=str, default='./models/')
    p.add_argument('--num-workers', dest='num_workers', type=int, default=4)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--weight-decay', dest='weight_decay', type=float, default=0.0)
    p.add_argument('--gvp-layers', dest='gvp_layers', type=int, default=4)
    p.add_argument('--train', action='store_true')
    p.add_argument('--kfold', type=int, default=0, help='family-grouped K-fold CV (K splits)')
    p.add_argument('--test', metavar='PATH', default=None)
    p.add_argument('--rank', metavar='PATH', default=None)
    p.add_argument('--out-csv', dest='out_csv', type=str, default='ranked.csv')
    p.add_argument('--load', metavar='PATH', default=None,
                   help='initialize first 2 GVPConv layers with pretrained weights')
    args = p.parse_args()

    n_actions = sum(map(bool, [args.train, args.kfold, args.test, args.rank]))
    assert n_actions == 1, "Specify exactly one of --train, --kfold, --test, --rank"
    args.tag = args.tag or f"{args.features}_{args.heads}"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = make_cfg(args.features, args.heads)
    print(f"Device: {device}  tag: {args.tag}  features: {args.features}  heads: {args.heads}  "
          f"node_in: {cfg['node_in']}  edge_in: {cfg['edge_in']}  out_dim: {cfg['out_dim']}")

    if args.train:
        assert args.train_json and args.val_json, "--train needs --train-json and --val-json"
        train(args, cfg, device)
    elif args.kfold:
        assert args.data, "--kfold needs --data (full json)"
        kfold(args, cfg, device)
    elif args.test:
        assert args.test_json, "--test needs --test-json"
        test(args, cfg, device)
    elif args.rank:
        assert args.test_json, "--rank needs --test-json"
        rank(args, cfg, device)


if __name__ == "__main__":
    main()
