#!/bin/bash
# Verification driver for the RFD designability scorer.
# Runs on whatever node executes this script; uses GPU automatically if torch
# sees CUDA, else CPU. Uses the small synthetic dataset for a quick end-to-end check.
set -e
cd /home/ymlee/software/gvp-pytorch
source /TGM/Apps/ANACONDA/2024.10.1/etc/profile.d/conda.sh
conda activate gvp
export PYTHONWARNINGS=ignore

python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| device count:', torch.cuda.device_count())"

echo "===== 0. synthetic data (8:1:1) ====="
python data/make_synthetic_rfd.py --n-total 300 --out-dir data/synth --seed 0

echo "===== 1. TRAIN main (multi-head, enriched) ====="
python run_rfd_psr.py --mode main --train \
    --train-json data/synth/train.json --val-json data/synth/val.json \
    --epochs 10 --batch 8 --num-workers 0 2>/dev/null | grep -E "Device|Label mean|parameters|EPOCH|Best"

echo "===== 2. TRAIN baseline (single-score, plain) ====="
python run_rfd_psr.py --mode baseline --train \
    --train-json data/synth/train.json --val-json data/synth/val.json \
    --epochs 10 --batch 8 --num-workers 0 2>/dev/null | grep -E "Device|Label mean|parameters|EPOCH|Best"

echo "===== 3. TEST main ====="
python run_rfd_psr.py --mode main --test models/RFD_main_best.pt \
    --test-json data/synth/test.json --batch 8 --num-workers 0 2>/dev/null | grep -E "MSE|Saved|Evaluation"

echo "===== 4. TEST baseline ====="
python run_rfd_psr.py --mode baseline --test models/RFD_baseline_best.pt \
    --test-json data/synth/test.json --batch 8 --num-workers 0 2>/dev/null | grep -E "MSE|Saved|Evaluation"

echo "===== 5. PLOTS ====="
python plot_results.py --history models/history_main.json \
    --preds models/test_predictions_main.npz --out-dir models/

echo "===== 6. RANK main -> CSV ====="
python run_rfd_psr.py --mode main --rank models/RFD_main_best.pt \
    --test-json data/synth/test.json --out-csv models/ranked.csv --batch 8 --num-workers 0 2>/dev/null | grep -E "Ranked"
echo "--- ranked.csv (head) ---"
head -4 models/ranked.csv

echo "===== DONE ====="
