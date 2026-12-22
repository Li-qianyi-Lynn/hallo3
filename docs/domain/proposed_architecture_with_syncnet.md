# 改进后的完整模型架构

> 日期: 2026-11-20
> 基于: Hallo3 (CogVideoX-5B DiT) + wav2vec2 Omnilingual
> 改进: 去除 T5 文本依赖 + SyncNet 唇形监督

---

## 〇、文本分支去留：两种方案及分析

原版 Hallo3 使用 T5-v1.1-xxl 编码文本描述（如 "A person talking to camera"），投影后和视频 token 拼接送入 DiT self-attention。但在 talking head 任务中，文本描述的信息增量很小——参考图已包含外观/场景信息，音频已驱动口型/动作。

### 方案 A：直接删除 T5（推荐先做）

完全去掉文本分支，模型只靠音频 + 人脸 + 参考图驱动。

**改动**:
- config: 删除 `conditioner_config` 中的 T5 embedder
- `dit_video_concat.py`: `ImagePatchEmbeddingMixin` 跳过 `text_proj` 拼接
- dataset: 不再需要 `"txt"` / `"caption"` 字段
- 推理: input.txt 不再需要文本描述

**优势**:
- 改动最小，快速验证
- 省掉 T5-xxl 显存（~22GB 推理时）和计算开销
- 数据准备更简单，不需要为每条视频生成 caption
- 对论文是卖点：纯 audio-driven，不需要人工标注

**风险**:
- CogVideoX-5B 预训练时 T5 是主要驱动信号，fine-tune 后丢掉可能影响背景一致性
- 但现有训练已用 `ucg_rate: 0.1`（10% drop 文本），说明模型已学会无文本也能工作

**验证方法（无需重新训练）**:
```
实验 1: 现有模型推理时把文本设为空字符串 ""
实验 2: 现有模型推理时用正常文本
比较两组 SyncNet conf、FVD、视觉质量
→ 差距小 = 方案A够了；差距大 = 需要方案B补偿
```

### 方案 B：用 Vision Encoder 替代 T5

用 image captioning / vision encoder（如 CLIP ViT-L、SigLIP、InternVL）从参考图提取特征，投影后替代 T5 文本 token 的位置。

```
参考图 → Vision Encoder (冻结) → vision_proj → (B, N_vis, 3072) → 拼接到视频 token 前
```

**改动**:
- 新建 `FrozenVisionEmbedder` 类（类似现有 `FrozenT5Embedder`）
- config: 把 T5 embedder 换成 vision embedder，`input_key` 从 `"txt"` 改为 `"ref_image"`
- `dit_video_concat.py`: `text_proj` 换成 `vision_proj`（调整输入维度）

**优势**:
- 保留场景理解能力，不需要人工写文本
- 推理时零额外输入

**劣势**:
- 参考图已有 CLIP ViT (face embedding) + Reference DiT (外观注入) 两路信息，再加 vision encoder **信息高度重叠**
- 显存节省不如方案A大（vision encoder ~1-2GB vs T5 ~22GB，但多了一个模型）
- 预训练的 `text_proj` 权重废掉，需要重训投影层

### 方案选择建议

**先做方案A** → 跑验证实验 → 如果背景一致性明显下降再升级到方案B。

对 talking head 任务，参考图 + CLIP face embedding + Reference DiT 已经提供了充分的视觉条件，文本分支大概率是冗余的。

---

## 一、总体架构图

以方案A（去除T5）为基础，加入 SyncNet 监督：

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            输入 (Inputs)                                │
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐                    ┌────────────┐  │
│  │ 参考人脸图片  │  │  音频 (WAV)   │                    │ GT视频帧   │  │
│  │ 480×720      │  │  16kHz       │                    │ 480×720    │  │
│  └──────┬───────┘  └──────┬───────┘                    └─────┬──────┘  │
└─────────┼─────────────────┼──────────────────────────────────┼──────────┘
          │                 │                                  │
          ▼                 ▼                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        编码器 (Encoders)                                │
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐                    ┌────────────┐  │
│  │ CLIP ViT     │  │ wav2vec2     │                    │ 3D VAE     │  │
│  │ (冻结)       │  │ Omnilingual  │                    │ Encoder    │  │
│  │              │  │ 1024d, 冻结  │                    │ (冻结)     │  │
│  └──────┬───────┘  └──────┬───────┘                    └─────┬──────┘  │
│         │                 │                                  │          │
│         ▼                 ▼                                  ▼          │
│  ┌──────────────┐  ┌──────────────┐                   ┌────────────┐   │
│  │ FaceProjModel│  │AudioProjModel│                   │ 视频 latent │   │
│  │ 512→4×768    │  │ (见下方详解)  │                   │ (B,13,16,  │   │
│  └──────┬───────┘  └──────┬───────┘                   │  60,90)    │   │
│         │                 │                           └─────┬──────┘   │
└─────────┼─────────────────┼─────────────────────────────────┼──────────┘
          │                 │                                 │
          ▼                 ▼                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   视频生成 (Diffusion Process)                          │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │                  Diffusion Transformer (DiT)                    │    │
│  │                  42层 Transformer, 48 heads                     │    │
│  │                  hidden_size = 3072                              │    │
│  │                                                                 │    │
│  │  输入: noised video latent + concat(参考图latent + motion帧)    │    │
│  │                                                                 │    │
│  │  条件注入方式:                                                   │    │
│  │    • 音频 → Cross-Attention (audio_proj 输出, 13×32×768)       │    │
│  │    • 人脸 → Cross-Attention (face_proj 输出, 4×768)            │    │
│  │    • 参考图 → Reference DiT bank注入 (逐层 clone)              │    │
│  │    • [已移除] 文本 → T5 编码                                   │    │
│  │                                                                 │    │
│  │  输出: 预测的去噪 video latent                                  │    │
│  └─────────────────────────────────────┬───────────────────────────┘    │
│                                        │                                │
│  采样: DDPM++ (50步, CFG scale=6)      │                                │
└────────────────────────────────────────┼────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       解码 + 损失计算                                    │
│                                                                         │
│                    ┌──────────────┐                                      │
│                    │ 3D VAE       │                                      │
│                    │ Decoder      │                                      │
│                    │ (冻结)       │                                      │
│                    └──────┬───────┘                                      │
│                           │                                              │
│                           ▼                                              │
│                 生成的视频帧 (pixel space)                                │
│                    480×720 × 49帧                                        │
│                           │                                              │
│              ┌────────────┴────────────┐                                 │
│              │                         │                                 │
│              ▼                         ▼                                 │
│  ┌────────────────────┐   ┌─────────────────────────┐                   │
│  │ L_diffusion        │   │ L_sync (新增)            │                   │
│  │ 扩散去噪损失       │   │ SyncNet 唇形同步损失     │                   │
│  │ (原有, latent空间)  │   │ (pixel空间, 嘴部区域)    │                   │
│  └────────┬───────────┘   └────────────┬────────────┘                   │
│           │                            │                                 │
│           ▼                            ▼                                 │
│       ┌──────────────────────────────────┐                               │
│       │  L_total = L_diffusion + λ·L_sync│                               │
│       └──────────────────────────────────┘                               │
└─────────────────────────────────────────────────────────────────────────┘
```

如果选方案B（Vision Encoder 替代 T5），则在编码器部分增加：

```
┌──────────────────┐
│ Vision Encoder   │  (如 CLIP ViT-L / SigLIP, 冻结)
│ (替代 T5)        │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ vision_proj      │  Linear(vis_dim → 3072)
│ (可训练)         │
└──────┬───────────┘
       │
       ▼
  (B, N_vis, 3072) → 拼接到视频 token 序列前，送入 DiT self-attention
```

---

## 二、各模块详解

### 2.1 音频编码分支

```
输入: 原始音频 WAV (16kHz)
  │
  ▼
┌──────────────────────────────────────────────┐
│ wav2vec2 Omnilingual (MMS, 冻结)              │
│   输出: (B, T, 12层, 1024d)                   │
│   - T = 音频帧数 (50Hz, 每秒50帧)            │
│   - 12层 = wav2vec2 的 12 个 transformer 层   │
│   - 1024d = Omnilingual 隐藏维度              │
└──────────────────┬───────────────────────────┘
                   │ 窗口切分: 每 5 帧一组
                   ▼
┌──────────────────────────────────────────────┐
│ AudioProjModel (可训练)                       │
│                                               │
│  1. Adapter: Linear(1024 → 768)               │
│     (线性回归初始化, R²≈0.70)                 │
│     (B, F, 5, 12, 1024) → (B, F, 5, 12, 768)│
│                                               │
│  2. Flatten: (B×F, 5×12×768) = (B×F, 46080)  │
│                                               │
│  3. MLP:                                      │
│     proj1: 46080 → 512, ReLU                 │
│     proj2: 512 → 512, ReLU                   │
│     proj3: 512 → 32×768 = 24576              │
│     → reshape: (B×F, 32, 768)                │
│                                               │
│  4. 时序下采样: 2× Conv1d stride=2            │
│     49帧 → 25 → 13 (匹配 DiT 时序维度)      │
│                                               │
│  5. LayerNorm(768)                            │
│                                               │
│  输出: (B, 13, 32, 768)                       │
│  含义: 13个时间步, 每步32个context token       │
└──────────────────────────────────────────────┘
```

### 2.2 人脸编码分支

```
输入: 参考人脸图片 (480×720)
  │
  ├──→ CLIP ViT (冻结) → 512d embedding
  │      │
  │      ▼
  │    FaceProjModel: Linear(512 → 4×768)
  │      │
  │      ▼
  │    输出: (B, 4, 768) — 4个face context tokens
  │
  └──→ 3D VAE Encoder (冻结) → ref_image latent
         │
         ▼
       Reference DiT: 42层, 注入 bank 到主 DiT 每层
```

### 2.3 文本编码分支 → 已移除 / 替换

**方案A (推荐)**: 直接删除，不再有此分支。DiT 序列中只有视频 patch token，不再拼接文本 token。

**方案B (备选)**: 替换为 Vision Encoder：

```
输入: 参考人脸图片 (与 2.2 共用同一张图)
  │
  ▼
Vision Encoder (如 CLIP ViT-L/14, 冻结)
  │
  ▼
vision_proj: Linear(1024 → 3072) (可训练)
  │
  ▼
输出: (B, 257, 3072) → 拼接到视频 token 序列前, 参与 DiT self-attention
  - 257 = 1 CLS token + 256 patch tokens (ViT-L/14, 224×224)
  - 相当于替代了原来 T5 的 226 个 text token 的位置
```

**代码改动位置** (`dit_video_concat.py` line 57-59):
```python
# 原来 (T5):
text_emb = self.text_proj(kwargs["encoder_outputs"])   # (B, 226, 4096) → (B, 226, 3072)
emb = torch.cat((text_emb, emb), dim=1)

# 方案A: 直接删除这两行

# 方案B: 替换为
vis_emb = self.vision_proj(kwargs["encoder_outputs"])  # (B, 257, 1024) → (B, 257, 3072)
emb = torch.cat((vis_emb, emb), dim=1)
```

### 2.4 视频 Latent 编码

```
输入: GT视频帧 (B, C, 49, 480, 720)
  │
  ▼
3D VAE Encoder (冻结, 8×8×8 压缩)
  │
  ▼
输出: video latent (B, 13, 16, 60, 90)
  - 时间: 49帧 → 13
  - 空间: 480×720 → 60×90
  - 通道: RGB 3 → latent 16
```

---

## 三、训练流程（加入 SyncNet 后）

### 3.1 现有训练流程（不变的部分）

```
每个训练 step:

1. 数据加载
   - 加载 GT 视频帧、音频 WAV、参考图片
   - [已移除] 不再需要文本描述

2. 编码
   - wav2vec2 Omnilingual → 音频特征 → AudioProjModel → audio tokens
   - CLIP → face embedding → FaceProjModel → face tokens
   - [方案A] 无文本编码 / [方案B] Vision Encoder → vision tokens
   - 3D VAE → video latent (x)
   - 3D VAE → ref image latent → 加噪 + mask

3. 加噪
   - 对 video latent 加随机噪声: noised_x = x * α + noise * √(1-α²)

4. 去噪预测
   - Reference DiT 提取参考图特征, 注入主 DiT 各层 bank
   - 主 DiT 接收:
     · noised_x + concat(ref_latent, motion_frames)
     · cross-attn: audio tokens + face tokens (+ vision tokens if 方案B)
   - 输出: predicted clean latent (model_output)

5. L_diffusion = MSE(model_output, x) × weight
   (当前这就是唯一的 loss)
```

### 3.2 新增: SyncNet 损失分支

```
新增步骤 (在 step 4 之后):

6. 从预测的 clean latent 恢复 pixel 视频
   - predicted_latent → 3D VAE Decoder → predicted_video_pixels
   (注意: 需要对 VAE decoder 做 no_grad, 但让梯度通过 latent)

7. 裁剪嘴部区域
   - 用人脸检测 (或固定 ROI) 从 predicted_video_pixels 中裁剪下半脸
   - 裁剪结果: mouth_frames (B, T, 96, 96) 或类似尺寸

8. SyncNet 前向 (冻结, 不训练)
   ┌─────────────────────────────────────────────────┐
   │ SyncNet (预训练, 冻结)                           │
   │                                                   │
   │  视觉分支: mouth_frames → 视觉特征 v             │
   │  音频分支: mel_spectrogram → 音频特征 a           │
   │                                                   │
   │  L_sync = 1 - cosine_similarity(v, a)             │
   │  (或 BCE loss, 看具体 SyncNet 实现)               │
   └─────────────────────────────────────────────────┘

9. 合并损失
   L_total = L_diffusion + λ · L_sync

   λ = 权重超参数 (需要调, 典型值 0.01~0.1)
   - λ 太大: 视频质量下降, 只顾口型
   - λ 太小: 等于没加
```

---

## 四、具体模块的输入/输出规格汇总

### 训练时

| 模块 | 输入 | 输出 | 状态 |
|------|------|------|------|
| **wav2vec2 Omnilingual** | 音频 WAV (B, 16000×sec) | (B, T, 12, 1024) | 冻结 |
| **AudioProjModel** | (B, F, 5, 12, 1024) | (B, 13, 32, 768) | **可训练** |
| **CLIP ViT** | 参考图 (B, 3, 224, 224) | (B, 512) | 冻结 |
| **FaceProjModel** | (B, 512) | (B, 4, 768) | **可训练** |
| ~~T5-v1.1-xxl~~ | ~~文本 token ids~~ | ~~(B, 226, 4096)~~ | **已移除 (方案A)** |
| **Vision Encoder** *(方案B)* | 参考图 (B, 3, 224, 224) | (B, 257, 1024) | 冻结 (方案B才有) |
| **vision_proj** *(方案B)* | (B, 257, 1024) | (B, 257, 3072) | **可训练** (方案B才有) |
| **3D VAE Encoder** | 视频 (B, 3, 49, 480, 720) | (B, 16, 13, 60, 90) | 冻结 |
| **Reference DiT** | ref latent + 条件 | 42层 bank 特征 | S1冻结/S2可训练 |
| **Main DiT** | noised latent + 条件 | predicted clean latent | **可训练** (部分层) |
| **3D VAE Decoder** | predicted latent | 生成视频 (B, 3, 49, 480, 720) | 冻结, 仅SyncNet分支用 |
| **SyncNet** *(新增)* | 嘴部帧 + mel-spectrogram | sync score / loss | **冻结** |

### 推理时

| 步骤 | 操作 | 输出 |
|------|------|------|
| 1 | 音频 → wav2vec2 → AudioProjModel | audio tokens (13, 32, 768) |
| 2 | 参考图 → CLIP → FaceProjModel | face tokens (4, 768) |
| 3 | 参考图 → VAE Encoder → Ref DiT | 各层 bank 特征 |
| 4 | 文本 → T5 | text tokens (226, 4096) |
| 5 | 随机噪声 → DiT 迭代去噪 50步 (CFG=6) | clean latent |
| 6 | clean latent → VAE Decoder | 生成视频 49帧 480×720 |

> 推理时不需要 SyncNet, 它只在训练时提供监督信号。

---

## 五、SyncNet 监督的技术细节

### 5.1 SyncNet 模型本身

SyncNet 是一个预训练的音视频同步判别器:

```
视觉分支:
  输入: 连续 5 帧的嘴部灰度图 (5, 96, 96) 或类似
  → 多层 Conv2D → 全连接 → 视觉 embedding (512d)

音频分支:
  输入: 对应时间段的 mel-spectrogram (1, 80, T_mel)
  → 多层 Conv1D → 全连接 → 音频 embedding (512d)

判别:
  cosine_similarity(visual_emb, audio_emb)
  > 0 → 同步 (嘴巴和声音匹配)
  < 0 → 不同步
```

### 5.2 梯度流

```
                     L_diffusion
                         ↑
                         │ 反向传播 (latent 空间)
                         │
predicted latent ────────┤
                         │
                         │ 通过 VAE Decoder (冻结但允许梯度穿过)
                         ↓
                  predicted pixels
                         │
                         │ 裁剪嘴部
                         ↓
                    mouth region
                         │
                         │ SyncNet 视觉分支 (冻结但允许梯度穿过)
                         ↓
                    visual emb ←── cosine_sim ──→ audio emb
                                       │
                                       ↓
                                    L_sync
                                       ↑
                                  λ × L_sync 反向传播
                                  梯度回传到 DiT 参数
```

关键点: SyncNet 和 VAE Decoder 的参数都冻结, 但**梯度要能穿过**它们回到 DiT。这样 DiT 才能收到"你的口型不对"的信号。

### 5.3 实现上的难点

| 难点 | 说明 | 可能的解决方案 |
|------|------|--------------|
| **VAE Decoder 开销** | 每步都要解码回 pixel 空间, 显存和计算量大 | 不是每步都算 L_sync, 比如每 N 步算一次; 或只解码嘴部区域对应的 latent patch |
| **人脸/嘴部检测** | 需要从生成帧中定位嘴巴 | 用参考图的 landmark 位置做固定 ROI (因为头不会大幅移动); 或用轻量 face detector |
| **SyncNet 预训练** | 现成的 SyncNet 是在真实视频上训练的, 对 diffusion 生成的视频可能不准 | 参考 LatentSync 训练 StableSyncNet (在 HDTF 上达 94% accuracy) |
| **训练不稳定** | 两个 loss 量级和梯度方向可能冲突 | 用 GradNorm 或手动调 λ; 先只用 L_diffusion 训 N 步, 再加入 L_sync |
| **显存** | VAE Decoder + SyncNet 额外占显存 | SyncNet 本身很小 (~10M 参数); VAE Decoder 可用 gradient checkpointing |

---

## 六、两阶段训练策略（建议）

### Stage 1: 纯扩散训练 (现有)
```
L_total = L_diffusion
目的: 学会基本的视频生成能力
步数: ~7000 步 (现有配置)
```

### Stage 2: 加入 SyncNet 监督 (新增)
```
L_total = L_diffusion + λ · L_sync
目的: 在已有生成能力基础上, 显式优化口型精度
λ: 从小到大 warmup (0 → 0.05), 避免初期震荡
步数: 额外 3000-5000 步
```

或者也可以从头开始就联合训练, 但 warmup λ:
```
step 0~2000:    λ = 0 (纯扩散)
step 2000~4000: λ = 0 → 0.05 (线性 warmup)
step 4000+:     λ = 0.05 (固定)
```

---

## 七、和现有代码的对应关系

| 架构组件 | 现有代码位置 | 改动 |
|---------|-------------|------|
| 总训练循环 | `train_video.py` → `forward_step()` | 需要在这里加 SyncNet loss |
| 扩散损失 | `sgm/modules/diffusionmodules/loss.py` → `VideoDiffusionLoss` | L_sync 加到这里的 `__call__` 返回值 |
| 主模型 | `diffusion_video.py` → `SATVideoDiffusionEngine.forward()` | `loss_mean` 要包含 L_sync |
| AudioProjModel | `sgm/models/transformer.py:348` | 不变 |
| VAE Decoder | `diffusion_video.py` → `decode_first_stage()` | 需要去掉 `@torch.no_grad()`, 或新建一个允许梯度的版本 |
| SyncNet | **新增文件** | 加载预训练 SyncNet, 冻结参数, 提供 `compute_sync_loss()` |
