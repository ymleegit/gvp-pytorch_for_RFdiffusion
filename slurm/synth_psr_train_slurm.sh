#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --partition=gpu2           # gpu2 = n032, a5000 (Ampere); one GPU
#SBATCH --mem=16g
#SBATCH --job-name=syn_train
#SBATCH --time=03:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
#SBATCH --gres=gpu:a5000:1
#
# Low-noise synthetic experiment (N=300 designs): single 8:1:1 split, NO k-fold.
# All four ablation arms run sequentially on ONE GPU (low CPU/GPU footprint).
set -e
cd /home/ymlee/software/gvp-pytorch
source /TGM/Apps/ANACONDA/2024.10.1/etc/profile.d/conda.sh
conda activate gvp
export PYTHONWARNINGS=ignore

DATA=data/synth_v2_split
PREFIX=synthN300_
python -c "import torch;print('CUDA:',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

for arm in "rich multi" "rich single" "plain multi" "plain single"; do
    set -- $arm; F=$1; H=$2; TAG=${PREFIX}${F}_${H}
    echo "===== TRAIN $TAG ====="
    python run_rfd_psr.py --train --features $F --heads $H --tag $TAG \
        --train-json $DATA/train.json --val-json $DATA/val.json \
        --epochs 50 --batch 8 --lr 1e-3 --drop 0.1 --weight-decay 0 \
        --gvp-layers 4 --num-workers 4
    echo "===== TEST $TAG ====="
    python run_rfd_psr.py --test models/RFD_${TAG}_best.pt --features $F --heads $H --tag $TAG \
        --test-json $DATA/test.json --batch 8 --num-workers 4
    echo "===== PLOT $TAG ====="
    python plot_results.py --history models/history_${TAG}.json \
        --preds models/test_predictions_${TAG}.npz --out-dir models/test_${TAG}
done
echo "===== DONE all arms ====="
