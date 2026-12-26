#!/bin/bash
#SBATCH --job-name=train-g3
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --account=p2026_0014_neu
#SBATCH --output=/scratch/li_qiany_neu/hallo3_logs/train_g3_%j.log
#
# G3: Original wav2vec2-base encoder, 2700 English clips, 7000 steps
# Control baseline for G1 comparison
# ~9s/step × 7000 = ~17.5h, 24h time limit is sufficient

module load miniforge3
module load cuda
source activate hallo3

cd ~/hallo3/hallo3
ln -sf /scratch/li_qiany_neu/pretrained_models pretrained_models

mkdir -p /scratch/li_qiany_neu/hallo3_logs /scratch/li_qiany_neu/train_output_g3

echo "=========================================="
echo " G3: wav2vec2-base Control Baseline (1x RTX GPU)"
echo " Start: $(date)"
echo " Node:  $(hostname)"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export WANDB_DIR="/scratch/li_qiany_neu/hallo3_logs"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=1 \
    train_video.py \
    --base ../configs/cogvideox_5b_i2v_s2.yaml ../configs/sft_g3_train.yaml \
    --seed 42 \
    --wandb

echo "=========================================="
echo " Exit code: $?"
echo " End: $(date)"
echo "=========================================="
