#!/bin/bash
#SBATCH --job-name=filter_test_ep5
#SBATCH --partition=ouhep_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tanay/logs/filter_test_ep5_%j.out
#SBATCH --error=/scratch/tanay/logs/filter_test_ep5_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=tanay.ayiliath@gmail.com

module load CUDA/12.9.1
export CUDA_HOME=/usr/local/cuda
export COMET_API_KEY="lhv29u0K2bifW1VJVGRaNUVa6"
export PYTHONUNBUFFERED=1

REPO=/home/tanay/hepattn
cd "$REPO/src/hepattn/experiments/trackml/"
mkdir -p /scratch/tanay/logs

CKPT=/home/tanay/hepattn/src/hepattn/experiments/trackml/logs/HF-900MeV-eta4_20261025-T181422/ckpts/epoch=005-val_loss=0.42125.ckpt

# Train set → train_eval.h5
pixi run python run_filtering.py test \
    --config configs/filtering.yaml \
    --ckpt_path "$CKPT" \
    --data.test_dir /ourdisk/hpc/ouhep/tanay/dont_archive/data_all/train/

# Val set → val_eval.h5
pixi run python run_filtering.py test \
    --config configs/filtering.yaml \
    --ckpt_path "$CKPT" \
    --data.test_dir /ourdisk/hpc/ouhep/tanay/dont_archive/data_all/val/
