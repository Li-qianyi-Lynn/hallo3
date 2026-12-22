# Hallo3 核心架构 Pipeline

> 基于 CogVideoX-5B I2V 的音频驱动肖像动画系统，当前分支已将音频编码器从 wav2vec2-base (英文) 替换为 Omnilingual/MMS wav2vec2 (多语言, 1024维)。

---

## 1. 整体 Pipeline 总览

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        SATVideoDiffusionEngine                         │
│                        (diffusion_video.py)                            │
│                                                                        │
│  ┌──────────┐   ┌──────────────┐   ┌────────────┐   ┌──────────────┐  │
│  │ Conditioner│  │  RefModel    │   │   Model    │   │ First Stage  │  │
│  │ (T5 text) │  │ (Ref DiT)   │   │  (Main DiT)│   │  (3D VAE)    │  │
│  └──────────┘   └──────────────┘   └────────────┘   └──────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

**输入**: 参考图像 + 驱动音频 (+ 文本 caption)
**输出**: 480×720 的说话视频 (49帧 → 3D VAE 压缩后 13帧 latent)

---

## 2. 数据预处理阶段

```
原始视频
  │
  ├──→ 视频帧提取 (OpenCV/Decord)
  │       └──→ 参考帧 (ref_image) ──→ 3D VAE encode
  │
  ├──→ 人脸检测 & 嵌入 (InsightFace: SCRFD + GlintR100)
  │       ├──→ face_emb: [512] 维人脸嵌入
  │       └──→ face_mask: 人脸掩码 (MediaPipe 468点)
  │
  └──→ 音频提取 & 嵌入 (AudioProcessor)
          ├──→ (可选) 人声分离 (MDX-Net)
          ├──→ 重采样至 16kHz
          ├──→ Wav2Vec2FeatureExtractor
          └──→ Wav2VecModel (Omnilingual/MMS)
                  └──→ audio_emb: [T, 12, 1024]
                        (T=时间帧数, 12=最后12层hidden states, 1024=特征维度)
```

**关键文件**:
- `hallo3/data_preprocess.py` — 预处理入口
- `hallo3/sgm/utils/audio_processor.py` — `AudioProcessor` 类
- `hallo3/sgm/utils/image_processor.py` — `ImageProcessor` 类
- `hallo3/data_video.py` — `SFTDataset` / `Stage2_SFTDataset`

---

## 3. 音频编码器 Pipeline (已修改: Omnilingual wav2vec2)

这是当前分支的核心改动。原始 Hallo3 使用 `wav2vec2-base-960h` (英文, 768维, 12层 Transformer)，现替换为 `Omnilingual/MMS wav2vec2` (多语言, 1024维, 24层 Transformer)。

```
                        音频编码器链路
                        ═══════════

原始音频 (WAV, 16kHz)
  │
  ▼
Wav2Vec2FeatureExtractor            ← HuggingFace tokenizer
  │  (normalize + padding)
  ▼
audio_feature: [1, num_samples]     ← 原始波形 tensor
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│  Wav2VecModel (Omnilingual/MMS, wav2vec.py)                 │
│                                                             │
│  1. feature_extractor (7层 CNN)                              │
│     [1, num_samples] → [1, C_cnn, T_cnn]                   │
│                                                             │
│  2. transpose + linear_interpolation                         │
│     → [1, seq_len, C_cnn]  (seq_len = ceil(samples/sr*fps)) │
│                                                             │
│  3. feature_projection                                       │
│     → [1, seq_len, 1024]  (投影到 encoder 隐藏维度)          │
│                                                             │
│  4. encoder (24层 Transformer)                               │
│     → hidden_states: 25个 [1, seq_len, 1024]                │
│     → 取最后12层: [12, seq_len, 1024]                        │
│                                                             │
│  5. rearrange("b s d -> s b d")                              │
│     → audio_emb: [seq_len, 12, 1024]                        │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
audio_emb: [T, 12, 1024]
(T = 音频帧数, 对齐到视频帧率)
```

**与原始版本的区别**:

| 属性 | 原始 (wav2vec2-base) | 当前 (Omnilingual/MMS) |
|------|---------------------|----------------------|
| 语言支持 | 仅英文 | 1162种语言 |
| 编码器层数 | 12层 Transformer | 24层 Transformer |
| 隐藏维度 | 768 | 1024 |
| 输出维度 | [T, 12, 768] | [T, 12, 1024] |
| hidden_states 选取 | 全部12层 | 最后12层 (of 24) |

**关键代码**: `audio_processor.py:131-140`
```python
all_hidden = embeddings.hidden_states[1:]  # skip embedding layer
num_layers = len(all_hidden)               # 24 for Omnilingual
use_layers = 12
selected = all_hidden[num_layers - use_layers:]  # last 12 layers
audio_emb = torch.stack(selected, dim=1).squeeze(0)  # [12, T, 1024]
audio_emb = rearrange(audio_emb, "b s d -> s b d")   # [T, 12, 1024]
```

---

## 4. AudioProjModel — 音频特征投影 (已修改: 增加 Adapter)

`AudioProjModel` 负责将 wav2vec2 的多层特征映射到 DiT 的 cross-attention 维度。为适配 1024→768 的维度变化，新增了一个线性 adapter 层。

```
audio_emb: [B, F, 5, 12, 1024]
(B=batch, F=视频帧数, 5=窗口大小, 12=层数, 1024=Omnilingual维度)
  │
  ▼
┌──────────────────────────────────────────────────────────────┐
│  AudioProjModel (transformer.py:348-452)                     │
│                                                              │
│  ★ adapter: Linear(1024 → 768)   ← 新增! 仅~790K参数随机初始化 │
│     [B, F, 5, 12, 1024] → [B, F, 5, 12, 768]               │
│                                                              │
│  rearrange("bz f w b c -> (bz*f) w b c")                    │
│     → [(B*F), 5, 12, 768]                                   │
│                                                              │
│  flatten: view(batch, 5*12*768)                              │
│     → [(B*F), 46080]                                         │
│                                                              │
│  proj1: Linear(46080 → 512) + ReLU     ← 保留原始预训练权重   │
│  proj2: Linear(512   → 512) + ReLU     ← 保留原始预训练权重   │
│  proj3: Linear(512   → 32*768)         ← 保留原始预训练权重   │
│     → [(B*F), 32, 768]  (32个 context tokens)                │
│                                                              │
│  rearrange 回 batch 维度                                      │
│     → [B, F, 32*768]                                         │
│                                                              │
│  2× Conv1d(kernel=2, stride=2)   ← 时间维度下采样 4×          │
│     F=49帧 → 13帧 (匹配 latent 时间维度)                     │
│                                                              │
│  rearrange + LayerNorm                                       │
│     → [B, 13, 32, 768]                                      │
│       (B, latent帧数, context_tokens, output_dim)             │
└──────────────────────────────────────────────────────────────┘
  │
  ▼
audio_context: [B, 13, 32, 768]
→ rearrange to [(B*13), 32, 768] 送入每层 Transformer 的 cross-attention
```

**设计思路**: adapter 是唯一新增的随机初始化层，proj1/proj2/proj3 保留原始预训练权重，最大限度减少需要从头训练的参数量。

---

## 5. Main DiT (Diffusion Transformer) — 42层

```
┌───────────────────────────────────────────────────────────────────────────┐
│  BaseTransformer (transformer.py:643-976)                                │
│  hidden_size=3072, num_heads=48, num_layers=42                           │
│                                                                          │
│  输入:                                                                    │
│  ├─ video_latent patches: [B, T*H*W, 3072]  (3D sincos pos embed)       │
│  ├─ audio_context (经 audio_proj): [B*13, 32, 768]                       │
│  ├─ face_emb (经 face_proj): [B*13, 4, 1024]                            │
│  └─ ref_features (从 RefModel bank): 每层的参考图特征                      │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────┐  ×42 layers │
│  │  BaseTransformerLayer                                   │             │
│  │                                                         │             │
│  │  1. input_layernorm                                     │             │
│  │  2. SelfAttention (Multi-Query, 48 heads)               │             │
│  │     + 参考图特征拼接 (from RefModel bank)                │             │
│  │                                                         │             │
│  │  3. face_input_layernorm                                │             │
│  │  4. face_attn: CrossAttention(Q=hidden, KV=face_emb)    │             │
│  │     face_cross_attn_hidden_size=1024                    │             │
│  │                                                         │             │
│  │  5. audio_input_layernorm  (仅 Stage 2)                 │             │
│  │  6. audio_attn: CrossAttention(Q=hidden, KV=audio_ctx)  │             │
│  │     cross_attn_hidden_size=768                          │             │
│  │                                                         │             │
│  │  7. post_attention_layernorm                            │             │
│  │  8. MLP (Gated, 3072 → inner → 3072)                   │             │
│  └─────────────────────────────────────────────────────────┘             │
│                                                                          │
│  final_layernorm → output                                                │
└───────────────────────────────────────────────────────────────────────────┘
```

**每层包含3种 attention**:
1. **Self-Attention**: 视频 latent patches 自注意力 + 参考图特征
2. **Face Cross-Attention**: 以人脸嵌入 (512→1024维) 为 KV
3. **Audio Cross-Attention**: 以音频 context tokens (768维) 为 KV (仅 Stage 2)

---

## 6. Reference Model (RefModel) — 42层

RefModel 结构与 Main DiT 相同但不含音频模块，用于提取参考图像的深层特征。

```
参考图像 (ref_image)
  │
  ▼
3D VAE Encode → ref_latent
  │
  ▼
RefModel(ref_latent, timestep=0, cond)
  │
  ├──→ layer[0].bank = [特征]
  ├──→ layer[1].bank = [特征]
  ├──→ ...
  └──→ layer[41].bank = [特征]
         │
         ▼
   复制到 MainModel 对应层的 bank
   (在 self-attention 时与 video latent 拼接)
```

---

## 7. 3D VAE (First Stage Model)

```
视频帧 (B, C, T, H, W)         编码             latent (B, 16, T', H', W')
  480×720×49帧        ──────────→       60×90×13帧
                      ←──────────
                        解码
                                   压缩率: 空间 8×, 时间 4×
                                   latent_channels=16, scale_factor=0.7
```

---

## 8. FaceProjModel — 人脸嵌入投影

```
face_emb: [B, 512]  (InsightFace GlintR100 输出)
  │
  ▼
FaceProjModel (transformer.py:454-476)
  │
  proj: Linear(512 → 4*1024)
  reshape → [B, 4, 1024]  (4个 context tokens)
  LayerNorm
  │
  ▼
repeat 到 13帧 → [B*13, 4, 1024]
送入每层的 face_attn CrossAttention
```

---

## 9. 两阶段训练策略

### Stage 1: 图像编码 (无音频)

```yaml
# cogvideox_5b_i2v_s1.yaml
add_audio_module: False
not_trainable_prefixes: ['audio']       # 冻结音频相关参数
train_prefix:
  ref_model: ['attention']              # 训练 RefModel 的 attention
  model: ['face', 'attention']          # 训练 MainModel 的 face + attention
```

- 目标: 学习从参考图像生成视频的基础能力
- RefModel 从 CogVideoX-5B 预训练权重初始化
- 不加载音频模块

### Stage 2: 音频驱动 (加载 S1 权重)

```yaml
# cogvideox_5b_i2v_s2.yaml
add_audio_module: True
not_trainable_prefixes: ['ref_model']   # 冻结 RefModel
train_prefix:
  model: ['audio']                      # 仅训练音频相关参数
```

- 目标: 学习音频到唇形/表情的映射
- 加载 Stage 1 checkpoint
- 仅训练: `AudioProjModel` (含 adapter) + 每层的 `audio_attn` + `audio_input_layernorm`
- RefModel 完全冻结

---

## 10. 推理 Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  sample_video.py / app.py                                       │
│                                                                 │
│  用户输入: image_path @@ audio_path (仅两列即可)                  │
│                                                                 │
│  1. ImageProcessor.preprocess(ref_image)                        │
│     → face_emb [512], face_mask, ref_image_tensor               │
│                                                                 │
│  2. AudioProcessor.preprocess(audio.wav)                        │
│     → audio_emb [T, 12, 1024], audio_length                    │
│                                                                 │
│  3. ImageCaptioner (BLIP-2, 可选)                                │
│     ref_image → "A young woman sitting near the sea"            │
│     (若输入文件已有 caption 则跳过; 未配置则使用空字符串)           │
│                                                                 │
│  4. T5 TextEncoder(caption)                                     │
│     → text_emb (条件 / 无条件)                                   │
│                                                                 │
│  5. 3D VAE encode(ref_image) → ref_latent                       │
│                                                                 │
│  6. RefModel(ref_latent, t=0) → 填充每层 bank                   │
│                                                                 │
│  7. 扩散采样循环 (25-50步):                                      │
│     randn noise → Denoiser(MainDiT, noise, cond,                │
│                            audio_emb, face_emb,                 │
│                            concat_images) → denoised latent     │
│                                                                 │
│  8. 3D VAE decode(latent) → video frames                        │
│                                                                 │
│  9. 合成音频 → 输出 MP4                                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 11. 关键文件索引

| 模块 | 文件路径 | 核心类/函数 |
|------|---------|------------|
| 扩散引擎 | `hallo3/diffusion_video.py` | `SATVideoDiffusionEngine` |
| DiT 主模型 | `hallo3/dit_video_concat.py` | `DiffusionTransformer` (Mixin) |
| Transformer | `hallo3/sgm/models/transformer.py` | `BaseTransformer`, `AudioProjModel`, `FaceProjModel` |
| RefModel | `hallo3/sgm/models/ref_transformer.py` | Ref DiT |
| wav2vec2 封装 | `hallo3/sgm/models/wav2vec.py` | `Wav2VecModel` |
| 音频处理 | `hallo3/sgm/utils/audio_processor.py` | `AudioProcessor` |
| 图像处理 | `hallo3/sgm/utils/image_processor.py` | `ImageProcessor` |
| 自动 Caption | `hallo3/sample_video.py` | `ImageCaptioner` (BLIP-2) |
| 3D VAE | `hallo3/sgm/modules/autoencoding/temporal_ae.py` | `VideoDecoder` |
| 训练入口 | `hallo3/train_video.py` | `main()` |
| 推理入口 | `hallo3/sample_video.py` | 批量推理 |
| 数据集 | `hallo3/data_video.py` | `SFTDataset`, `Stage2_SFTDataset` |
| Omnilingual 权重转换 | `scripts/convert_omnilingual_to_hf.py` | 权重 key 映射 |
| Adapter 初始化 | `scripts/fit_adapter_init.py` | 线性回归拟合 |
| S1 训练配置 | `configs/cogvideox_5b_i2v_s1.yaml` | `add_audio_module: False` |
| S2 训练配置 | `configs/cogvideox_5b_i2v_s2.yaml` | `add_audio_module: True` |
| S1 超参数 | `configs/sft_s1.yaml` | lr, batch, iters 等 |
| S2 超参数 | `configs/sft_s2.yaml` | lr, batch, iters 等 |

---

## 12. 技术栈

- **基座模型**: CogVideoX-5B I2V (SAT 框架)
- **分布式训练**: DeepSpeed ZeRO Stage 2 + Gradient Checkpointing
- **精度**: bfloat16
- **音频编码器**: Omnilingual/MMS wav2vec2 (1024维, 24层)
- **人脸分析**: InsightFace (SCRFD + GlintR100) + MediaPipe
- **视频编解码**: 3D VAE (16ch latent, scale_factor=0.7)
- **扩散**: DDPM (ZeroSNR, 1000步离散化, eps weighting)
- **实验追踪**: Weights & Biases
