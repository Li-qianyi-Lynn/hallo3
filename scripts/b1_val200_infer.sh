#!/bin/bash
#SBATCH --job-name=b1_val200
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --account=p2026_0014_neu
#SBATCH --output=/scratch/li_qiany_neu/logs/b1_val200_%j.out
#SBATCH --error=/scratch/li_qiany_neu/logs/b1_val200_%j.err

echo "=== B1 val200 inference ==="
echo "Node: $(hostname), GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

mkdir -p /scratch/li_qiany_neu/logs

cd ~/hallo3_orig

source activate hallo3

export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1

python hallo3/sample_video.py \
  --base ./configs/cogvideox_5b_i2v_s2.yaml ./configs/inference.yaml \
  --seed 42 \
  --input-file ~/hallo3/my_inference/input_val200.txt \
  --output-dir /scratch/li_qiany_neu/infer_out/orig_hallo3_val200

echo "=== Done: $(date) ==="
echo "Completed: $(ls /scratch/li_qiany_neu/infer_out/orig_hallo3_val200/*/000000_with_audio.mp4 2>/dev/null | wc -l) / 200"
