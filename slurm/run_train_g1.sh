#!/bin/bash
#SBATCH --job-name=train-g1-1gpu
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --account=p2026_0014_neu
#SBATCH --output=/scratch/li_qiany_neu/hallo3_logs/train_g1_%j.log
#
# G1: Omnilingual wav2vec2 + adapter (1×RTX GPU, 7000 steps)
#   2700 clips / 1 GPU = 2700 steps/epoch
#   ~2.6 epochs ≈ 7000 steps ≈ ~17.5h @ ~9s/step
#   支持续训：超时后自动重提交，RESUME_OPTIM=1 恢复 Adam optimizer 状态
# 提交: sbatch slurm/run_train_g1.sh

REPO_DIR="${HOME}/hallo3"
THIS_SCRIPT="${REPO_DIR}/slurm/run_train_g1.sh"
SAVE_ROOT="/scratch/li_qiany_neu/train_output_g1_v3"
PRETRAINED="/scratch/li_qiany_neu/pretrained_models/hallo3"
LOG_DIR="/scratch/li_qiany_neu/hallo3_logs"
TRAIN_ITERS=7000
JOB_NAME="train-g1-1gpu"

mkdir -p "$LOG_DIR" "$SAVE_ROOT"

# ---- 超时前自动重提交 ----
RESUBMITTED=0
safe_resubmit() {
    if [ "$RESUBMITTED" = "1" ]; then return; fi
    if [ "${NO_RESUBMIT:-0}" = "1" ]; then
        echo "[resubmit] NO_RESUBMIT=1，跳过"
        return
    fi
    already=$(squeue -u "$USER" -h -n "$JOB_NAME" -o "%i" 2>/dev/null \
        | grep -v "^${SLURM_JOB_ID}$" | wc -l | tr -d ' ')
    if [ "${already:-0}" -ge 1 ]; then
        echo "[resubmit] 队列中已有 ${JOB_NAME}，跳过"
        return
    fi
    echo "[resubmit] sbatch ${THIS_SCRIPT}  $(date)"
    sbatch --dependency=afterany:${SLURM_JOB_ID} "$THIS_SCRIPT"
    RESUBMITTED=1
}
trap 'echo "USR1: 距超时约 3 分钟，排队下一轮 $(date)"; safe_resubmit' USR1

# ---- 找最新 checkpoint ----
find_latest_ckpt() {
    LOAD_DIR=""
    LATEST_ITER=0
    local f iter m newest=0
    while IFS= read -r f; do
        [ -f "$f" ] || continue
        iter=$(tr -d '[:space:]' < "$f")
        [[ "$iter" =~ ^[0-9]+$ ]] || continue
        [ "$iter" -gt 0 ] || continue
        m=$(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f")
        if [ "$m" -ge "$newest" ]; then
            newest=$m
            LOAD_DIR=$(dirname "$f")
            LATEST_ITER=$iter
        fi
    done < <(find "$SAVE_ROOT" -name latest -type f 2>/dev/null)
}

find_latest_ckpt
REMAINING=$((TRAIN_ITERS - LATEST_ITER))

if [ "$REMAINING" -le 0 ]; then
    echo "训练已完成: ${LATEST_ITER}/${TRAIN_ITERS}"
    exit 0
fi

module load miniforge3
module load cuda
source activate hallo3

cd "${REPO_DIR}/hallo3"
ln -sf /scratch/li_qiany_neu/pretrained_models pretrained_models

BASE_YAMLS="../configs/cogvideox_5b_i2v_s2.yaml ../configs/sft_g1_train.yaml"
OVERLAY="${LOG_DIR}/sft_g1_overlay_${SLURM_JOB_ID}.yaml"
if [ -n "$LOAD_DIR" ] && [ "$LATEST_ITER" -gt 0 ]; then
    echo "续训: load=${LOAD_DIR}  已完成 ${LATEST_ITER}/${TRAIN_ITERS}，本轮 ${REMAINING} 步"
    cat > "$OVERLAY" << EOF
args:
  load: ${LOAD_DIR}
  train_iters: ${REMAINING}
EOF
    BASE_YAMLS="${BASE_YAMLS} ${OVERLAY}"
    # 续训时恢复 optimizer 状态，避免 Adam 冷启动
    export RESUME_OPTIM=1
else
    echo "从头训练: load=${PRETRAINED}，目标 ${TRAIN_ITERS} 步"
fi

echo "=========================================="
echo " G1: Omnilingual + Adapter Training (1x RTX GPU)"
echo " Start: $(date)"
echo " Node:  $(hostname)"
echo " GPUs:  1"
echo " Iters: ${LATEST_ITER}/${TRAIN_ITERS}，本轮 ${REMAINING}"
echo " Save:  ${SAVE_ROOT}"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1000
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
unset HALLO3_AUDIO_DEBUG

# Adapter-only training: freeze all non-adapter params, 10x lr for adapter
# base lr=1e-5 × 10 = effective adapter lr=1e-4
export ADAPTER_ONLY=1
export ADAPTER_LR_SCALE=10

# wandb: 默认开启，NO_WANDB=1 sbatch slurm/run_train_g1.sh 可关闭
WANDB_ARGS="--wandb"
export WANDB_DIR="${LOG_DIR}"
if [ "${NO_WANDB:-0}" = "1" ]; then
    WANDB_ARGS=""
    echo "wandb: 已关闭"
else
    echo "wandb: 开启 (WANDB_MODE=${WANDB_MODE:-online}, WANDB_DIR=${WANDB_DIR})"
fi

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TORCH_DISABLE_ADDR2LINE=1 \
torchrun --standalone --nproc_per_node=1 \
    train_video.py \
    --base $BASE_YAMLS \
    --seed 42 \
    $WANDB_ARGS &
TRAIN_PID=$!

TRAIN_EXIT=0
while true; do
    wait "$TRAIN_PID"
    rc=$?
    if kill -0 "$TRAIN_PID" 2>/dev/null; then
        continue
    fi
    TRAIN_EXIT=$rc
    break
done

echo "=========================================="
echo " Exit code: $TRAIN_EXIT"
echo " End: $(date)"
echo "=========================================="

find_latest_ckpt
echo "Checkpoints: ${SAVE_ROOT}"
echo "最新: ${LOAD_DIR}  ${LATEST_ITER}/${TRAIN_ITERS}"
ls -lh "$SAVE_ROOT" 2>/dev/null || true

if [ "$LATEST_ITER" -ge "$TRAIN_ITERS" ]; then
    echo "7000 steps 完成，不再重提交"
    exit 0
fi

if [ "$TRAIN_EXIT" -ne 0 ]; then
    echo "训练异常退出 (exit ${TRAIN_EXIT})，不自动重提交，请检查日志"
    exit "$TRAIN_EXIT"
fi

echo "尚未到 ${TRAIN_ITERS} steps，提交下一轮"
safe_resubmit
exit 0
