#!/bin/bash
#SBATCH --job-name=data_all_train
#SBATCH --partition=ouhep_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=UNLIMITED
#SBATCH --output=/scratch/tanay/logs/data_all_train_%j.out
#SBATCH --error=/scratch/tanay/logs/data_all_train_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=tanay.ayiliath@gmail.com

module load CUDA/12.9.1
export CUDA_HOME=/usr/local/cuda
export COMET_API_KEY="lhv29u0K2bifW1VJVGRaNUVa6"
export PYTHONUNBUFFERED=1

REPO=/home/tanay/hepattn
cd "$REPO/src/hepattn/experiments/trackml/"
mkdir -p /scratch/tanay/logs

pixi run python run_tracking.py fit \
    --config configs/tracking.yaml \
    --trainer.max_epochs=3 \
    --data.train_dir=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/train/ \
    --data.val_dir=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/val/ \
    --data.test_dir=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/val/
