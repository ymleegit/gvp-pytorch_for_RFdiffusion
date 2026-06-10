#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --partition=gpu1           # gpu1 = n031, a4000 (Ampere); gpu3 Blackwell is incompatible
#SBATCH --mem=32g
#SBATCH --job-name=rfd_base
#SBATCH --time=04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#SBATCH --gres=gpu:a4000:1

# BASELINE model (single-score, plain features) on the real family-split data.
# Target = rmsd_ratio (length-corrected). Same anti-overfit config as main.
set -e
cd /home/ymlee/software/gvp-pytorch
source /TGM/Apps/ANACONDA/2024.10.1/etc/profile.d/conda.sh
conda activate gvp
export PYTHONWARNINGS=ignore
DATA=data/rfd_split

python -c "import torch;print('CUDA:',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "===== TRAIN baseline ====="
python run_rfd_psr.py --mode baseline --train \
    --train-json $DATA/train.json --val-json $DATA/val.json \
    --epochs 80 --batch 8 --lr 5e-4 --drop 0.2 --weight-decay 1e-4 --num-workers 8

echo "===== TEST baseline ====="
python run_rfd_psr.py --mode baseline --test models/RFD_baseline_best.pt \
    --test-json $DATA/test.json --batch 8 --num-workers 8

echo "===== PLOTS baseline ====="
python plot_results.py --history models/history_baseline.json \
    --preds models/test_predictions_baseline.npz --out-dir models/baseline_plots

echo "===== DONE baseline ====="
