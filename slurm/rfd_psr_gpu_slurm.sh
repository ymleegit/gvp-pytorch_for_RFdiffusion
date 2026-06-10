#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8        # CPU cores (dataloading)
#SBATCH --partition=gpu2           # gpu2 = node n032, GPU type a5000 (Ampere)
#SBATCH --mem=32g
#SBATCH --job-name=rfd_psr
#SBATCH --time=06:00:00
#SBATCH -o %x.%j.out               # STDOUT
#SBATCH -e %x.%j.err               # STDERR
#SBATCH --gres=gpu:a5000:1         # single GPU is sufficient (model is ~0.65M params)
# NOTE: gpu3 (Blackwell sm_120) is incompatible with this env's torch 2.6+cu124;
#       use gpu1/gpu2 (Ampere) which the gvp env supports.

# The GVP-GNN runs on ONE GPU; extra nodes/GPUs would not be used, so we request 1.
set -e
cd /home/ymlee/software/gvp-pytorch
source /TGM/Apps/ANACONDA/2024.10.1/etc/profile.d/conda.sh
conda activate gvp
export PYTHONWARNINGS=ignore

echo "Host: $(hostname)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| device:', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'))"

# REAL data: family-aware split in data/rfd_split (from data/rfd_clean.json).
# 5 labels: [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std, min_rmsd].
# NOTE: small dataset (train 66 / val 12 / test 16) -> proof-of-concept; expect
# high variance. Re-run data/clean_rfd_dataset.py + data/split_rfd.py to refresh.
DATA=data/rfd_split
echo "===== data contents ====="
ls -la $DATA/*.json

echo "===== TRAIN main (multi-head, enriched features) ====="
python run_rfd_psr.py --mode main --train \
    --train-json $DATA/train.json --val-json $DATA/val.json \
    --epochs 100 --batch 8 --lr 1e-3 --num-workers 8

echo "===== TRAIN baseline (single-score, plain features) ====="
python run_rfd_psr.py --mode baseline --train \
    --train-json $DATA/train.json --val-json $DATA/val.json \
    --epochs 100 --batch 8 --lr 1e-3 --num-workers 8

echo "===== TEST main ====="
python run_rfd_psr.py --mode main --test models/RFD_main_best.pt \
    --test-json $DATA/test.json --batch 8 --num-workers 8

echo "===== TEST baseline ====="
python run_rfd_psr.py --mode baseline --test models/RFD_baseline_best.pt \
    --test-json $DATA/test.json --batch 8 --num-workers 8

echo "===== PLOTS ====="
python plot_results.py --history models/history_main.json \
    --preds models/test_predictions_main.npz --out-dir models/
python plot_results.py --history models/history_baseline.json \
    --preds models/test_predictions_baseline.npz --out-dir models/baseline_plots

echo "===== RANK main -> CSV ====="
python run_rfd_psr.py --mode main --rank models/RFD_main_best.pt \
    --test-json $DATA/test.json --out-csv models/ranked.csv --batch 8 --num-workers 8

echo "===== DONE ====="
