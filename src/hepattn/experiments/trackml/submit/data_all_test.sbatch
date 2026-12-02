#!/bin/bash
#SBATCH --job-name=data_all_test
#SBATCH --partition=ouhep_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tanay/logs/data_all_test_%j.out
#SBATCH --error=/scratch/tanay/logs/data_all_test_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=tanay.ayiliath@gmail.com

module load CUDA/12.9.1
export CUDA_HOME=/usr/local/cuda
export COMET_API_KEY="lhv29u0K2bifW1VJVGRaNUVa6"
export PYTHONUNBUFFERED=1

REPO=/home/tanay/hepattn
cd "$REPO/src/hepattn/experiments/trackml/"
mkdir -p /scratch/tanay/logs

CKPT=/scratch/tanay/logs/TRK-v8-3l-fast-fix-vec_20261026-T012642/ckpts/epoch=029-val_loss=0.36061.ckpt

pixi run python run_tracking.py test \
    --config configs/tracking.yaml \
    --ckpt_path "$CKPT" \
    --trainer.devices=1
