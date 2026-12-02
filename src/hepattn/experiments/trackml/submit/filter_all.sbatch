#!/bin/bash
#SBATCH --job-name=filter_all
#SBATCH --partition=ouhep_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=UNLIMITED
#SBATCH --output=/scratch/tanay/logs/filter_all_%j.out
#SBATCH --error=/scratch/tanay/logs/filter_all_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=tanay.ayiliath@gmail.com

module load CUDA/12.9.1
export CUDA_HOME=/usr/local/cuda
export COMET_API_KEY="lhv29u0K2bifW1VJVGRaNUVa6"
export PYTHONUNBUFFERED=1

REPO=/home/tanay/hepattn
cd "$REPO/src/hepattn/experiments/trackml/"
mkdir -p /scratch/tanay/logs

pixi run python run_filtering.py fit \
    --config configs/filtering.yaml \
    --trainer.max_epochs=80
