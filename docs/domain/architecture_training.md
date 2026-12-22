# 训练架构

> 日期: 2026-11-20
> 基于: Hallo3 (CogVideoX-5B DiT) + wav2vec2 Omnilingual
> 改进: 去除 T5 文本依赖

---

## 一、总体架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            输入 (Inputs)                                │
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐                    ┌────────────┐  │
│  │ 参考人脸图片  │  │  音频 (WAV)   │                    │ GT视频帧   │  │
│  │ 480×720      │  │  16kHz       │                    │ 480×720    │  │
│  │              │  │              │                    │ (训练目标)  │  │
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
│  │ FaceProjModel│  │AudioProjModel│                   │ GT video   │   │
│  │ 512→4×768    │  │ (可训练)     │                   │ latent (x) │   │
│  │ (可训练)     │  │              │                   │(B,13,16,   │   │
│  └──────┬───────┘  └──────┬───────┘                   │ 60,90)     │   │
│         │                 │                           └──┬──┬──────┘   │
└─────────┼─────────────────┼──────────────────────────────┼──┼──────────┘
          │                 │                              │  │
          │                 │                     加噪声   │  │ 训练目标
          │                 │                     ┌────────┘  │
          │                 │                     ▼           │
          │                 │              noised_x           │
          ▼                 ▼                     │           │
┌─────────────────────────────────────────────────┼───────────┼───────────┐
│              视频生成 (Diffusion Denoising)      │           │           │
│                                                  │           │           │
│  参考图 → Ref DiT → bank 注入主 DiT 各层         │           │           │
│                                                  ▼           │           │
│  ┌─────────────────────────────────────────────────────┐     │           │
│  │            Diffusion Transformer (DiT)              │     │           │
│  │            42层, 48 heads, hidden=3072               │     │           │
│  │                                                     │     │           │
│  │  序列输入: video patch tokens (from noised_x)       │     │           │
│  │                                                     │     │           │
│  │  条件注入 (Cross-Attention):                        │     │           │
│  │    • audio tokens  (13×32×768, from AudioProjModel) │     │           │
│  │    • face tokens   (4×768, from FaceProjModel)      │     │           │
│  │                                                     │     │           │
│  │  条件注入 (Concat):                                 │     │           │
│  │    • ref_image latent + motion frames               │     │           │
│  │                                                     │     │           │
│  │  条件注入 (Bank):                                   │     │           │
│  │    • Reference DiT 各层输出                         │     │           │
│  │                                                     │     │           │
│  │  输出: predicted clean latent (model_output)        │     │           │
│  └──────────────────────────┬──────────────────────────┘     │           │
│                             │                                │           │
└─────────────────────────────┼────────────────────────────────┼───────────┘
                              │                                │
                              ▼                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          损失计算 (Loss)                                │
│                                                                         │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ L_diffusion = MSE(model_output, x) × weight                     │   │
│  │ (latent 空间, 对比预测值和 GT latent)                            │   │
│  └──────────────────────────────┬───────────────────────────────────┘   │
│                                 │                                       │
│                                 ▼                                       │
│                          反向传播, 更新:                                │
│                          • Main DiT 参数                                │
│                          • AudioProjModel 参数                          │
│                          • FaceProjModel 参数                           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 二、输入详解

| 输入 | 格式 | 来源 | 说明 |
|------|------|------|------|
| **参考人脸图片** | (B, 3, 480, 720) | 从训练视频中随机抽一帧 | 告诉模型"这个人长什么样" |
| **音频 WAV** | 16kHz 单声道 | 训练视频对应的音频轨 | 驱动口型和表情 |
| **GT 视频帧** | (B, 3, 49, 480, 720) | 训练视频中连续49帧 | **训练目标 (标准答案)**，模型学着去还原它；推理时不存在 |

> GT = Ground Truth，就是数据集里的真实视频片段。模型的任务是：给定参考图+音频，生成和 GT 一样的说话视频。

---

## 三、各模块详解

### 3.1 音频编码分支

```
原始音频 WAV (16kHz)
  │
  ▼
wav2vec2 Omnilingual (MMS, 冻结, 1024d)
  输出: (B, T, 12层, 1024d)
  │
  │ 窗口切分: 每 5 帧一组
  ▼
AudioProjModel (可训练):
  1. Adapter: Linear(1024 → 768), 线性回归初始化
  2. Flatten: (B×F, 46080)
  3. MLP: 46080 → 512 → 512 → 32×768
  4. 时序下采样: 2× Conv1d stride=2 (49帧→25→13)
  5. LayerNorm(768)
  │
  ▼
输出: (B, 13, 32, 768) — 13个时间步, 每步32个audio context tokens
  → 送入 DiT Cross-Attention
```

### 3.2 人脸编码分支 (双路)

```
参考人脸图片 (480×720)
  │
  ├─── 路线1: 身份特征
  │    CLIP ViT (冻结) → 512d embedding
  │    → FaceProjModel (可训练): Linear(512 → 4×768)
  │    → (B, 4, 768) — 4个face context tokens
  │    → 送入 DiT Cross-Attention
  │
  └─── 路线2: 外观细节
       3D VAE Encoder (冻结) → ref_image latent
       → 加噪 + mask (25% 像素 mask)
       → Reference DiT (42层, S1冻结/S2可训练)
       → 每层输出存入 bank
       → 注入主 DiT 对应层 (逐层 clone)
```

### 3.3 文本分支 → 已移除

原版 Hallo3 有 T5-v1.1-xxl 编码文本描述，投影后拼到 DiT 序列里。

**移除原因**: talking head 任务中，参考图+CLIP+Reference DiT 已提供充分视觉信息，文本描述的信息增量小。现有训练 `ucg_rate: 0.1` (10% drop) 已验证模型无文本也能工作。

**两种移除方案**:
- **方案A (推荐)**: 直接删除，不做任何替换。省 ~22GB 显存。
- **方案B (备选)**: 换成 Vision Encoder (如 CLIP ViT-L) 从参考图提取特征，投影后替代 T5 token 位置。在方案A效果不好时再考虑。

详见 `proposed_architecture_with_syncnet.md` 第〇节。

### 3.4 GT 视频编码

```
GT 视频帧 (B, 3, 49, 480, 720)
  │
  ▼
3D VAE Encoder (冻结, 8×8×8 时空压缩)
  │
  ▼
GT video latent x: (B, 13, 16, 60, 90)
  - 时间: 49帧 → 13
  - 空间: 480×720 → 60×90
  - 通道: RGB 3 → latent 16
```

这个 latent x 有两个用途:
1. **加噪声** → noised_x → 送入 DiT 做去噪预测
2. **作为 MSE target** → 和 DiT 的输出算 L_diffusion

---

## 四、训练步骤详细流程

```
每个训练 step:

Step 1: 数据加载
  从 DataLoader 拿到 batch:
    batch["mp4"]       = GT 视频帧      (B, 49, 3, 480, 720)
    batch["ref_image"]  = 参考图         (B, 1, 3, 480, 720)
    batch["face_emb"]   = CLIP face emb  (B, 512)
    batch["audio_emb"]  = wav2vec2 特征  (B, F, 5, 12, 1024)
    batch["mask_ref"]   = 人脸mask参考图  (B, 1, 3, 480, 720)

Step 2: 编码
  x = VAE_Encoder(GT视频)                        → (B, 13, 16, 60, 90)
  audio_tokens = AudioProjModel(audio_emb)        → (B, 13, 32, 768)
  face_tokens = FaceProjModel(face_emb)           → (B, 4, 768)
  ref_latent = VAE_Encoder(ref_image + mask)      → ref latent
  ref_latent → 加噪 + mask

Step 3: 加噪
  采样 α (噪声强度)
  noise = randn_like(x)
  noised_x = x * α + noise * √(1-α²)

Step 4: Reference DiT 前向
  Reference DiT 处理 ref_latent
  → 42层每层的 bank 特征 clone 到主 DiT 对应层

Step 5: 主 DiT 前向
  输入: noised_x, concat(ref_latent, motion_frames)
  条件: audio_tokens (cross-attn), face_tokens (cross-attn), bank (逐层注入)
  输出: model_output (predicted clean latent)

Step 6: 损失计算 + 反向传播
  L_diffusion = MSE(model_output, x) × weight(α)
  L_diffusion.backward()
  optimizer.step()
```

---

## 五、模块输入/输出规格汇总

| 模块 | 输入 | 输出 | 参数量 | 状态 |
|------|------|------|--------|------|
| **wav2vec2 Omnilingual** | 音频 WAV (B, 16000×sec) | (B, T, 12, 1024) | ~300M | 冻结 |
| **AudioProjModel** | (B, F, 5, 12, 1024) | (B, 13, 32, 768) | ~24M | **可训练** |
| **CLIP ViT** | 参考图 (B, 3, 224, 224) | (B, 512) | ~87M | 冻结 |
| **FaceProjModel** | (B, 512) | (B, 4, 768) | ~1.6M | **可训练** |
| **3D VAE Encoder** | 视频 (B, 3, 49, 480, 720) | (B, 16, 13, 60, 90) | ~170M | 冻结 |
| **Reference DiT** | ref latent + 条件 | 42层 bank 特征 | ~5B | S1冻结/S2可训练 |
| **Main DiT** | noised latent + 条件 | predicted clean latent | ~5B | **可训练** (部分层) |

---

## 六、代码改动位置

| 架构组件 | 现有代码位置 | 改动 |
|---------|-------------|------|
| T5 移除 | `configs/cogvideox_5b_i2v_s2.yaml:131-137` | 删除 conditioner_config 中 T5 embedder |
| T5 移除 | `dit_video_concat.py:57-59` | 跳过 text_proj 拼接 |
| T5 移除 | `data_video.py:523,590` | 移除 caption 字段读取 |
