#!/bin/bash
#SBATCH --job-name=mamba_train
#SBATCH --partition=ouhep_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=UNLIMITED
#SBATCH --output=/scratch/tanay/logs/mamba_train_%j.out
#SBATCH --error=/scratch/tanay/logs/mamba_train_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=tanay.ayiliath@gmail.com

export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/scratch/tanay/tmp/triton
export TMPDIR=/scratch/tanay/tmp
ENV=$(ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba)

# warm the cold Ceph cache (see smoke test)
find $ENV/lib/python3.12/site-packages/{torch,nvidia,triton,mamba_ssm,quack,tilelang} -type f -print0 2>/dev/null | xargs -0 -P 16 -n 50 cat > /dev/null

mkdir -p /scratch/tanay/logs
cd ~/hepattn-ouhep/src/hepattn/experiments/trackml/
$ENV/bin/python run_tracking.py fit --config configs/tracking-mamba.yaml
