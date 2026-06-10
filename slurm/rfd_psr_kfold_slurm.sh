#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --partition=gpu2           # gpu2 = n032, a5000 (Ampere)
#SBATCH --mem=32g
#SBATCH --time=04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#SBATCH --gres=gpu:a5000:1
#
# Family-grouped 5-fold CV for ONE ablation arm.
# Usage:  sbatch --job-name=rfd_rm rfd_psr_kfold_slurm.sh rich  multi
#         sbatch --job-name=rfd_rs rfd_psr_kfold_slurm.sh rich  single
#         sbatch --job-name=rfd_pm rfd_psr_kfold_slurm.sh plain multi
#         sbatch --job-name=rfd_ps rfd_psr_kfold_slurm.sh plain single
# Hyperparameters reverted to pilot levels (drop 0.1, wd 0, lr 1e-3) to also test
# whether the earlier single-split collapse was over-regularization vs. data scarcity.
set -e
FEATURES=${1:-rich}
HEADS=${2:-multi}
DATA=${3:-data/rfd_clean_labeled.json}     # full json for k-fold
PREFIX=${4:-}                              # tag prefix, e.g. "synthv2_"
TAG=${PREFIX}${FEATURES}_${HEADS}

cd /home/ymlee/software/gvp-pytorch
source /TGM/Apps/ANACONDA/2024.10.1/etc/profile.d/conda.sh
conda activate gvp
export PYTHONWARNINGS=ignore

python -c "import torch;print('CUDA:',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "===== K-fold CV: $TAG  (data=$DATA) ====="
python run_rfd_psr.py --kfold 5 --features $FEATURES --heads $HEADS \
    --data $DATA --tag $TAG \
    --epochs 50 --batch 8 --lr 1e-3 --drop 0.1 --weight-decay 0 \
    --gvp-layers 4 --num-workers 8

echo "===== OOF scatter ====="
python plot_results.py --preds models/kfold_oof_${TAG}.npz --out-dir models/kfold_${TAG}

echo "===== DONE $TAG ====="
