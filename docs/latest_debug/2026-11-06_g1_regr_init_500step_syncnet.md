# 2026-11-06：G1 regression init 500 步 SyncNet 打分（val5）

承接 [2026-10-23 研究计划](../research_plan/2026-10-23_rp.md) A3（checkpoint 步数趋势）。

## 一、结论

| 项 | 结果 |
|----|------|
| 实验 | G1（Omnilingual wav2vec2 + adapter，regression init） |
| Checkpoint | `train-g1-omnilingual-adapter-10-30-12-49`，500 步 |
| Confidence 平均 | **1.185**（5 条），远低于及格线 3，与 G4（LTX-2 VAE 7000 步）的 1.04 处于同一水平 |
| Min dist 平均 | **13.542**，与 G4 的 13.65 接近 |
| AV offset | 乱跳（-12 ~ +12），无稳定对齐 |
| 判断 | 500 步训练量不足以判断方案是否有效。需要继续训练到更多步数，观察 conf 是否随步数上升 |

## 二、逐条结果

| clip | AV offset | Min dist | Confidence |
|------|-----------|----------|------------|
| 4610_qJNcXjKzC0I-scene4-scene1 | 0 | 13.513 | 1.094 |
| 4V21SWg1V9Q-scene5-scene2 | -12 | 13.261 | 1.375 |
| 988_Rx-xZfFjVDQ-scene5-scene4 | -4 | 14.526 | 1.017 |
| GXJQQqfB-ew-scene203-scene5 | 12 | 13.689 | 0.969 |
| _nllSIHloqz8-scene40-scene1 | 6 | 12.719 | 1.471 |

## 三、对比历史数据（val5）

| 条件 | Confidence 平均 | Min dist 平均 | AV offset |
|------|----------------|-------------|-----------|
| B0 真值视频 | 7.12 | 7.55 | 稳定 −1…−2 |
| B1 原版 Hallo3 | 6.33 | 9.29 | 稳定 −1…−2 |
| **G1 regr init 500 步** | **1.185** | **13.542** | **乱跳 −12…+12** |
| G4 LTX-2 VAE 7000 步 | 1.04 | 13.65 | 乱跳 ±15 |
| G4 LTX-2 VAE 9800 步 | 0.749 | 14.05 | 乱跳 |

## 四、下一步

- 继续 G1 训练，按 save_interval=1000 存 checkpoint
- 在 1000、2000、3000、5000、7000 步各推理 val5 打分
- 画出 conf vs step 趋势线（A3 消融）
  - conf 随步数稳步上升 → 方案有效，继续训练
  - conf 在 ~1 附近不动 → adapter/encoder 方案本身有问题，需重新排查

## 五、命令记录

### 推理

```bash
printf '%s\n' 'args:' \
  '  load: /scratch/li_qiany_neu/train_output_g1/train-g1-omnilingual-adapter-10-30-12-49' \
  '  wav2vec_model_path: /scratch/li_qiany_neu/pretrained_models/omnilingual-w2v2-300m' \
  '  wav2vec_features: all' > /tmp/infer_g1.yaml

conda activate hallo3 && cd ~/hallo3/hallo3

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 \
python sample_video.py \
    --base ../configs/cogvideox_5b_i2v_s2.yaml ../configs/inference.yaml /tmp/infer_g1.yaml \
    --seed 42 \
    --input-file ../my_inference/input_val5.txt \
    --output-dir /scratch/li_qiany_neu/infer_out/g1_regr_init_500step_val5
```

### SyncNet 打分

```bash
conda activate syncnet
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd ~/syncnet_python
OUT=/scratch/li_qiany_neu/syncnet_out

for dir in /scratch/li_qiany_neu/infer_out/g1_regr_init_500step_val5/000000-*-seed_42; do
  stem=$(basename "$dir" | sed 's/^000000-//; s/-seed_42$//')
  vid="$dir/000000_with_audio.mp4"
  [ -f "$vid" ] || continue
  echo "=== g1_regr_500_$stem"
  python run_pipeline.py --videofile "$vid" --reference "g1_regr_500_$stem" --data_dir "$OUT" </dev/null
  python run_syncnet.py  --videofile "$vid" --reference "g1_regr_500_$stem" --data_dir "$OUT" </dev/null
done 2>&1 | tee "$OUT/g1_regr_500.log" | grep -E "^===|AV offset|Min dist|Confidence|Error"
```
