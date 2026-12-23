# 2026-12-22：Scratch 数据恢复

集群 `/scratch/li_qiany_neu/` 被清空，需要重新恢复预训练模型、训练数据和依赖环境。

---

## 一、目录结构

```bash
mkdir -p /scratch/li_qiany_neu/{pretrained_models,hallo3_logs,train_output_g1}
```

---

## 二、预训练模型

### 2.1 Hallo3 全套模型（~20-30GB）

集群无外网，需要本地下载后 rsync。

```bash
# 本地 Mac
pip install "huggingface_hub[cli]"
huggingface-cli download fudan-generative-ai/hallo3 --local-dir /Volumes/T7/pretrained_models

# 上传到集群
rsync -avP /Volumes/T7/pretrained_models/ li_qiany_neu@aicr:/scratch/li_qiany_neu/pretrained_models/
```

下载完后 `pretrained_models/` 下应包含：
- `hallo3/` — 主 checkpoint
- `cogvideox-5b-i2v-sat/` — transformer + 3D VAE
- `t5-v1_1-xxl/` — text encoder
- `audio_separator/` — Kim_Vocal_2.onnx
- `wav2vec/wav2vec2-base-960h/` — 原版 wav2vec2
- `face_analysis/models/` — insightface + mediapipe

### 2.2 Omnilingual wav2vec2（G1 实验专用）

```bash
# 本地下载原始 fairseq 权重
curl -L -o /Volumes/T7/pretrained_models/omniASR-W2V-300M.pt https://dl.fbaipublicfiles.com/mms/omniASR-W2V-300M.pt

# 上传到集群后转换为 HuggingFace 格式
# （在集群 GPU 节点上执行）
conda activate hallo3
cd ~/hallo3
python scripts/convert_omnilingual_to_hf.py \
    --input /scratch/li_qiany_neu/pretrained_models/omniASR-W2V-300M.pt \
    --output /scratch/li_qiany_neu/pretrained_models/omnilingual-w2v2-300m
```

来源：https://github.com/facebookresearch/omnilingual-asr

---

## 三、训练数据（2700 条）

### 3.1 数据来源

T7 硬盘 `/Volumes/T7/TalkVid_8k_clips/`（实际 4896 条 video + audio）。
排除 val (291) + eval (350) 后有 4255 条可用，随机抽取 2700 条训练。

### 3.2 本地：拷贝选中的 2700 条

```bash
cd ~/Desktop/ResearchNEU/hallo3
bash scripts/copy_train_2700.sh
```

输出到 `/Volumes/T7/train_2700_subset/`（videos/ + audios/）。

### 3.3 上传到集群

```bash
rsync -avP /Volumes/T7/train_2700_subset/ li_qiany_neu@aicr:/scratch/li_qiany_neu/talkvid_8k/
```

### 3.4 训练 JSON

已在本地生成：`data/talkvid_train_2700.json`（2700 条，路径指向集群 `/scratch/li_qiany_neu/talkvid_8k/`）。
通过 `git pull` 同步到集群即可。

---

## 四、数据预处理（集群 GPU 节点上执行）

上传 videos + audios 后，需要提取特征：

### 4.1 人脸特征 + mask + images

```bash
python scripts/process_4k_data.py \
    --data_dir /scratch/li_qiany_neu/talkvid_8k \
    --face_model_path /scratch/li_qiany_neu/pretrained_models/face_analysis
```

生成：`images/`, `face_emb/`, `face_mask/`, `caption/`

### 4.2 G1 专用：Omnilingual audio embedding

```bash
cd ~/hallo3/hallo3
PYTHONPATH=. python ../scripts/re_extract_audio_emb.py \
    --json ../data/talkvid_train_2700.json \
    --encoder /scratch/li_qiany_neu/pretrained_models/omnilingual-w2v2-300m \
    --output-dir /scratch/li_qiany_neu/talkvid_8k/audio_emb_omnilingual \
    --output-json ../data/talkvid_train_2700_omnilingual.json
```

---

## 五、评估数据

### 5.1 多语种评估集（195 条）

```bash
# 本地从 T7 重新切 clip
cd ~/Desktop/ResearchNEU/hallo3
python scripts/make_multilingual_eval.py

# 上传到集群
rsync -avP data/multilingual_eval/ li_qiany_neu@aicr:/scratch/li_qiany_neu/multilingual_eval/
```

### 5.2 val5 / val200

推理输入文件在 `my_inference/` 目录下，通过 git 同步。对应的视频/音频/首帧需要从 T7 重新处理上传。

---

## 六、adapter_init.pt（G1 regression init）

集群 home 目录下已确认存在（不会被 purge）：

```bash
ls -lh ~/hallo3/configs/adapter_init.pt
# 219M, Oct 30 15:02
```

如果丢失，需要重新生成：

```bash
# 集群上执行
python scripts/fit_adapter_init.py \
    --base-model /scratch/li_qiany_neu/pretrained_models/wav2vec/wav2vec2-base-960h \
    --omni-model /scratch/li_qiany_neu/pretrained_models/omnilingual-w2v2-300m
```

---

## 七、T7 硬盘现有模型状态

| 模型 | 路径 | 大小 | 状态 |
|------|------|------|------|
| hallo3 checkpoint | `pretrained_models/hallo3/` | 27G | ✅ 已下载 |
| cogvideox transformer | `pretrained_models/cogvideox-5b-i2v-sat/transformer/` | 11G | ✅ 已下载 |
| cogvideox 3D VAE | `pretrained_models/cogvideox-5b-i2v-sat/vae/` | 1.1G | ✅ 已下载 |
| t5-v1_1-xxl | `pretrained_models/t5-v1_1-xxl/` | 8.9G | ✅ 已下载 |
| wav2vec2-base-960h | `pretrained_models/wav2vec/wav2vec2-base-960h/` | 360M | ✅ 已下载 |
| face_analysis | `pretrained_models/face_analysis/models/` | ~410M | ✅ 已下载 |
| audio_separator | `pretrained_models/audio_separator/` | — | 需确认 |
| omniASR-W2V-300M.pt | `pretrained_models/omniASR-W2V-300M.pt` | 1.2G | ✅ 已下载 |

## 八、恢复顺序 Checklist

- [x] 本地下载 Hallo3 预训练模型到 T7（已完成）
- [x] 本地下载 omniASR-W2V-300M.pt 到 T7（已完成）
- [x] 本地拷贝 2700 条训练 clips 到 T7 子目录（`bash scripts/copy_train_2700.sh`）
- [ ] rsync pretrained_models 到集群
- [ ] rsync train_2700_subset 到集群
- [ ] 集群上转换 omnilingual 权重
- [ ] 集群上跑数据预处理（face_emb, face_mask, audio_emb）
- [ ] 集群上跑 omnilingual audio embedding 提取
- [x] 确认 adapter_init.pt 存在（home 目录，219M）
- [ ] git pull 同步代码和训练 JSON 到集群
- [ ] 提交 G1 训练（`sbatch slurm/run_train_g1.sh`）
