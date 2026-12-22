# Language-Conditioned Layer Attention (LCLA)

> Date: 2026-11-20
> Status: Proposed

---

## 一、动机

### 问题 1：Omnilingual wav2vec2 的 24 层包含不同层次的信息

Omnilingual wav2vec2 300M 有 **24 层** Transformer（`num_hidden_layers=24`，`hidden_size=1024`）。不同层捕获的信息层次不同：

```
底层  (1-5):   acoustic 特征 → 频谱、pitch/energy、speaker identity、录音条件
中层  (6-18):  phonetic 特征 → 音素区分（嘴型最需要的信息），逐渐出现 word 级信息
高层  (19-24): 取决于 checkpoint:
               - SSL (自监督, 如原始 wav2vec2): 退化回局部 acoustic 表征 (autoencoder-like)
               - CTC (有监督 ASR fine-tune):   字符/token 预测，带 script/language 偏置
```

> Omnilingual wav2vec2 300M 是 SSL 预训练的 checkpoint，因此高层更可能是 autoencoder-like 的退化表征，而非语义特征。这意味着**中层 (6-18) 是对口型驱动最有价值的层**——它们编码了音素级区分度。

**当前做法的两个问题**：
1. 24 层只取了最后 12 层（`re_extract_audio_emb.py:49` 写死 `use_layers=12`），即层 13-24。**底层 1-5 的 acoustic 特征和中层 6-12 的 phonetic 特征被直接丢弃**——而中层恰恰是口型驱动最需要的
2. 取到的 12 层被全部 flatten 成一个大向量 (5×12×768 = 46080)，等权对待，模型无法区分哪些层更重要

### 问题 2：不同语言对不同层的依赖程度不同

| 语言特征 | 举例 | 更依赖的层 | 原因 |
|---------|------|-----------|------|
| 声调语言 | 中文（4 个声调决定语义） | 中层偏上 (10-18) | 声调编码在 phonetic→word 过渡层 |
| 辅音密集 | 印地语、阿拉伯语 | 中层偏下 (6-12) | 辅音的精细音素区分在 phonetic 底部 |
| 元音为主 | 西班牙语（5 个纯元音） | 中层 (6-14) | 元音口型 + 音节节奏 |
| 重音计时 | 英语 | 中层 (8-16) | 重音和节奏模式在 phonetic→word 层 |

**当前做法**：不知道输入是什么语言，对取到的 12 层（且丢了底层+中层前半段）用完全相同的等权聚合。

### 核心想法

**使用全部 24 层 + 检测语言 → 根据语言生成 24 层的权重 → 自适应聚合**

```
音频 → wav2vec2 Omnilingual → 全部 24层 hidden states (B, T, 24, 1024)
                            ↘
                             语言检测 → lang_id
                                         ↓
                             Language-Conditioned Layer Attention
                                         ↓
                             per-layer weights: (24,)  ← 由语言决定
                                         ↓
                             加权聚合 24 层 → (B, T, 1024)
                                         ↓
                             → Adapter → proj1/proj2/proj3 → DiT
```

**优势**：LCLA 先将 24 层加权聚合为 1 层，下游的 proj1 输入维度为 5×768 = 3840，不受层数影响。这意味着使用全部 24 层**零额外计算开销**（相比只用 12 层的 flatten 方式，proj1 输入维度反而更小）。

---

## 二、和现有做法的对比

```
原版 Hallo3 (wav2vec2-base, 12层):
  12层 (768d) → 等权 flatten → (5×12×768 = 46080) → proj1(46080→512) → ...
  注: wav2vec2-base 只有 12 层，全部使用

当前做法 (Omnilingual, 取最后12层):
  24层取后12层 (即层13-24, 1024d) → adapter(1024→768) → 等权 flatten → (5×12×768 = 46080) → proj1 → ...
  问题: 丢掉了层1-12 (acoustic + phonetic前半段); 层13-24包含phonetic后半段+SSL退化层，等权对待

LCLA 方案 (Omnilingual, 全部24层):
  全部24层 (1024d) → LCLA 语言自适应加权聚合 → (1024d) → adapter(1024→768) → flatten → (5×768 = 3840) → proj1(3840→512) → ...
  优势: 不丢层，完整覆盖 acoustic+phonetic+高层; 语言决定聚合权重; 预期自动学会聚焦 phonetic 中层
```

| | 原版 Hallo3 | 当前做法 | LCLA 方案 |
|---|---|---|---|
| Encoder | wav2vec2-base (12层, 768d) | Omnilingual (24层, 取后12层, 1024d) | Omnilingual (全部24层, 1024d) |
| 实际使用层 | 全部 12 层 | 层 13-24 (phonetic后半+SSL退化) | **全部 24 层** |
| 覆盖 phonetic 中层 (6-18) | 部分 (6-12) | 部分 (13-18) | **完整** |
| 聚合方式 | 等权 flatten | 等权 flatten | **语言条件化加权** |
| proj1 输入维度 | 46,080 | 46,080 | **3,840** (小 12 倍) |
| 语言感知 | 无 | 无 | **有** |

---

## 三、方法详解

### 3.1 总体流程

```
输入: 音频 WAV (16kHz)

Step 1: wav2vec2 Omnilingual (冻结)
  → all_hidden_states: (B, T, 24, 1024)   ← 全部 24 层 hidden states
  → 语言检测: lang_id ∈ {0, 1, ..., N-1}  ← 从数据标签(训练) 或 MMS-LID(推理)

Step 2: Language Embedding
  lang_emb = LangEmbedding(lang_id)         → (B, lang_dim)

Step 3: Layer Attention (由语言 embedding 生成)
  layer_weights = LayerAttn(lang_emb)        → (B, 24)   softmax 归一化

Step 4: 加权聚合
  weighted = (all_hidden_states × layer_weights).sum(dim=layer_axis)
  → (B, T, 1024)                            ← 语言自适应的单层表示

Step 5: 窗口切分 + AudioProjModel 后续流程
  → 窗口切分 (每 5 帧一组)
  → Adapter (1024→768)
  → proj1(3840→512) → proj2 → proj3
  → Conv1d 下采样
  → (B, 13, 32, 768) → DiT Cross-Attention
```

### 3.2 核心模块：LanguageConditionedLayerAttention

```python
class LanguageConditionedLayerAttention(nn.Module):
    def __init__(self, num_languages=15, lang_dim=64, num_layers=24):
        super().__init__()
        # 语言 embedding 表：每种语言一个可学习向量
        self.lang_embedding = nn.Embedding(num_languages, lang_dim)

        # 从语言 embedding 生成 24 层的权重
        self.layer_attn = nn.Sequential(
            nn.Linear(lang_dim, 48),
            nn.ReLU(),
            nn.Linear(48, num_layers),  # → 24 个权重
        )

    def forward(self, hidden_states, lang_id):
        """
        hidden_states: (B, T, num_layers, hidden_dim)  e.g., (B, T, 24, 1024)
        lang_id:       (B,)  语言 index

        Returns:       (B, T, hidden_dim)  加权聚合后的单层表示
        """
        # Step 1: 获取语言 embedding
        lang_emb = self.lang_embedding(lang_id)       # (B, lang_dim)

        # Step 2: 生成 per-layer 权重
        weights = self.layer_attn(lang_emb)            # (B, 24)
        weights = F.softmax(weights, dim=-1)           # 归一化

        # Step 3: 加权聚合
        # weights: (B, 1, 24, 1) broadcast to (B, T, 24, 1024)
        weights = weights[:, None, :, None]
        output = (hidden_states * weights).sum(dim=2)  # (B, T, 1024)

        return output
```

### 3.3 参数量

```
LangEmbedding: 15 × 64        =    960
LayerAttn:     64 × 48 + 48   =  3,120
               48 × 24 + 24   =  1,176
─────────────────────────────────
总计:                           ≈ 5,256 参数
```

**几乎为零**。~5K 参数就实现了语言条件化的 24 层自适应聚合。

---

## 四、集成到 AudioProjModel

### 4.1 现有 AudioProjModel forward 流程

```python
def forward(self, audio_embeds):
    # audio_embeds: (B, F, 5, 12, 1024)  ← 只有最后 12 层, 等权 flatten
    if self.adapter is not None:
        audio_embeds = self.adapter(audio_embeds)        # (B, F, 5, 12, 768)
    audio_embeds = rearrange(audio_embeds, "bz f w b c -> (bz f) w b c")
    audio_embeds = audio_embeds.view(batch_size, w * b * c)  # flatten 全部 → 46080
    audio_embeds = relu(self.proj1(audio_embeds))        # 46080 → 512
    ...
```

### 4.2 改后的 forward 流程

```python
def forward(self, audio_embeds, lang_id):
    # audio_embeds: (B, F, 5, 24, 1024)  ← 全部 24 层
    # lang_id:      (B,)

    # 新增: Language-Conditioned Layer Attention
    # 在窗口内对 24 层做加权聚合
    # (B, F, 5, 24, 1024) → (B, F, 5, 1024)
    B, F, W, L, C = audio_embeds.shape
    audio_flat = audio_embeds.view(B, F * W, L, C)             # (B, F*5, 24, 1024)
    audio_weighted = self.lang_layer_attn(audio_flat, lang_id)  # (B, F*5, 1024)
    audio_weighted = audio_weighted.view(B, F, W, C)            # (B, F, 5, 1024)

    # Adapter: 1024 → 768
    if self.adapter is not None:
        audio_weighted = self.adapter(audio_weighted)            # (B, F, 5, 768)

    # 后续流程不变
    audio_embeds = rearrange(audio_weighted, "bz f w c -> (bz f) (w c)")  # flatten
    # 注意: 现在 input_dim = 5 × 768 = 3840 (不再乘层数)
    audio_embeds = relu(self.proj1(audio_embeds))                # 3840 → 512
    ...
```

### 4.3 维度变化对比

```
改前 (取后12层, 等权 flatten):
  (B, F, 5, 12, 1024) → adapter(1024→768) → flatten → (B×F, 46080) → proj1(46080→512)

改后 (全24层, LCLA):
  (B, F, 5, 24, 1024) → LCLA(24→1) → (B, F, 5, 1024) → adapter(1024→768) → flatten → (B×F, 3840) → proj1(3840→512)
```

**关键**：LCLA 把 24 层聚合成 1 层后，proj1 的输入维度从 46080 降到 3840（12 倍缩小）。proj1 的预训练权重不能直接复用，但 proj1 本身很小，重新训练成本低。

---

## 五、数据改动：提取全部 24 层

### 5.1 修改 audio embedding 提取脚本

`scripts/re_extract_audio_emb.py` 第 49 行：

```python
# 改前
use_layers = 12
selected = all_hidden[num_layers - use_layers:]  # 只取最后 12 层

# 改后
use_layers = 24  # 或直接 use_layers = num_layers
selected = all_hidden[num_layers - use_layers:]  # 取全部 24 层
```

### 5.2 输出维度变化

```
改前: audio_emb.pt shape = (T, 12, 1024)  ← 每个训练样本
改后: audio_emb.pt shape = (T, 24, 1024)  ← 每个训练样本, 大小 ×2
```

### 5.3 需要重新提取所有训练数据的 audio embedding

```bash
python scripts/re_extract_audio_emb.py \
    --json data/talkvid_train_2700.json \
    --encoder /scratch/li_qiany_neu/pretrained_models/omnilingual-w2v2-300m \
    --output-dir /scratch/li_qiany_neu/talkvid_4k/audio_emb_omnilingual_24layers \
    --output-json data/talkvid_4k_omnilingual_24layers.json
```

存储开销：每条 audio_emb 大小 ×2（12层→24层），2700 条训练数据大约多占 ~几 GB。

---

## 六、训练时语言标签来源

### 训练时：Ground Truth 标签（零开销）

TalkVid 数据集的 JSON 每条都有语言标签：

```json
{
  "info": {
    "Language": "English"
  }
}
```

在 `data_video.py` 的 `__getitem__` 中读取，加入 batch：

```python
item = {
    "mp4":        tensor_frms,
    "ref_image":  tensor_ref,
    "face_emb":   face_emb,
    "audio_emb":  audio_emb,     # shape 变为 (T, 24, 1024)
    "mask_ref":   mask_ref,
    "lang_id":    lang_id,        # ← 新增: 语言 index (int)
}
```

语言到 index 的映射：

```python
LANG2ID = {
    "English": 0, "Chinese": 1, "Spanish": 2, "Hindi": 3,
    "Japanese": 4, "Korean": 5, "Russian": 6, "French": 7,
    "Portuguese": 8, "Arabic": 9, "Polish": 10, "German": 11,
    "Thai": 12, "Italian": 13, "Other": 14,
}
```

### 推理时：自动检测（MMS-LID）

两种方式：

**方式 1（推荐）：用户指定**
推理 input.txt 中加一列语言标识：
```
image.jpg@@audio.wav@@Chinese
```

**方式 2：自动检测**
从 MMS-LID 分类头做检测。由于 MMS-LID 和我们的 Omnilingual wav2vec2 共享同一个 encoder backbone，可以直接在已有 hidden states 上加一个轻量分类头：

```python
# 加载 MMS-LID 分类头权重 (仅 pooling + linear, 几 KB)
lid_head = load_mms_lid_head("facebook/mms-lid-256")

# 推理时: 复用已有的 hidden states
last_hidden = wav2vec2_hidden_states[:, -1, :, :]  # 取最后一层 (第24层)
pooled = last_hidden.mean(dim=1)                    # (B, 1024)
lang_logits = lid_head(pooled)                      # (B, 256)
lang_id = lang_logits.argmax(dim=-1)                # (B,)
```

零额外 forward pass，零额外模型。

---

## 七、论文故事

### 7.1 Novelty claim

> **Language-Conditioned Layer Attention (LCLA)**: 我们提出了一种语言条件化的层级自适应音频特征聚合机制。利用 wav2vec2 Omnilingual 全部 24 层 hidden states（而非现有方法只用最后 12 层），自动检测输入语言，并根据语言动态调整 24 层的聚合权重。不同语言的面部运动模式不同（声调语言更依赖韵律层，辅音密集语言更依赖声学层），LCLA 让模型自动学习这种语言-层级对应关系，仅用 ~5K 额外参数实现了跨语言的口型精度提升。

### 7.2 和现有工作的区别

| 方法 | 架构 | Encoder 层数 | 层级处理 | 语言感知 |
|------|------|-------------|---------|---------|
| Hallo/EMO/V-Express | SD 1.5 UNet | 12 (wav2vec2-base) | 12 层等权 flatten | 无 |
| Hallo3 原版 | DiT (CogVideoX) | 12 (wav2vec2-base) | 12 层等权 flatten | 无 |
| MultiTalk (Interspeech 2024) | VQ-VAE + Transformer | — | 未使用多层 | language-specific style embedding |
| MuseTalk | SD 1.5 UNet | — | Whisper (单层输出) | 无 |
| LatentSync | SD 1.5 UNet | — | Whisper (单层输出) | 无 |
| **Ours** | **DiT (CogVideoX)** | **24 (Omnilingual)** | **Language-conditioned layer attention** | **自动检测 + 自适应聚合** |

**关键差异**：
1. 我们是唯一在 **DiT 架构**上做多语言 talking head 的
2. 我们是唯一使用 **全部 24 层** wav2vec2 特征的（其他方法最多用 12 层，或用 Whisper 只取最后一层）
3. 我们是唯一对 wav2vec2 层做**语言条件化自适应聚合**的
4. MultiTalk 的 language embedding 只是一个 style 修饰，不影响音频特征提取；我们的 LCLA 直接改变了音频特征的构成

### 7.3 可视化（论文中有说服力的图）

训练完成后，提取每种语言学到的 layer weights，画热力图：

```
            Layer 1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
            ├── acoustic ──┤├────────── phonetic (口型核心) ──────────────┤├─ SSL退化 ─┤
English      ░  ░  ░  ░  ░  ░  ░  ██ ██ ██ ██ ██ ██ ░  ░  ░  ░  ░  ░  ░  ░  ░  ░  ░
Chinese      ░  ░  ░  ░  ░  ░  ░  ░  ░  ██ ██ ██ ██ ██ ██ ██ ██ ██ ░  ░  ░  ░  ░  ░
Hindi        ░  ░  ░  ░  ░  ██ ██ ██ ██ ██ ██ ██ ░  ░  ░  ░  ░  ░  ░  ░  ░  ░  ░  ░
Spanish      ░  ░  ░  ░  ░  ░  ██ ██ ██ ██ ██ ██ ██ ██ ░  ░  ░  ░  ░  ░  ░  ░  ░  ░
```

**预期模式**：
- 所有语言都主要关注**中层 (6-18)**，因为那是 phonetic 信息所在（口型驱动的核心）
- 底层 (1-5) 和高层 (19-24) 权重较低——acoustic/speaker 信息和 SSL 退化表征对口型帮助不大
- **语言间差异出现在中层的偏移**：声调语言（中文）偏向中层上半段（10-18，word 级声调信息），辅音密集语言（印地语）偏向中层下半段（6-12，精细音素区分）

如果确实出现了这种模式，这就是一个非常有说服力的 figure——直接证明了：
1. LCLA 学会了集中在 phonetic 层（合理性验证）
2. 不同语言在 phonetic 层内有不同偏好（novelty 验证）

---

## 八、实验设计

### 8.1 Ablation 实验

| 实验 | Encoder 层数 | 层级处理 | 语言条件 | 说明 |
|------|-------------|---------|---------|------|
| Baseline | 12 (后12层) | 等权 flatten | 无 | 当前做法 |
| All24-Flatten | 24 (全部) | 等权 flatten | 无 | 只验证"用全部层"的收益 |
| LayerAttn-24 | 24 (全部) | 可学习 weights (24个标量) | 无 | 只有层自适应，不分语言 |
| LangEmb-Only | 12 (后12层) | 等权 flatten | lang emb 加到 DiT | 只有语言条件化，不改层聚合 |
| **LCLA (Ours)** | **24 (全部)** | **语言条件化 weights** | **语言驱动层聚合** | **完整方案** |

关键对比：
- **LCLA vs Baseline**: 完整方案 vs 无任何改进 → 总体收益
- **LCLA vs All24-Flatten**: 24 层等权 vs 24 层语言自适应 → LCLA 机制的收益
- **LCLA vs LayerAttn-24**: 语言条件是否有帮助 → 语言感知 vs 语言无关的层权重
- **LCLA vs LangEmb-Only**: 层级自适应是否有帮助 → 作用在音频特征 vs 作用在 DiT
- **All24-Flatten vs Baseline**: 使用全部 24 层 vs 只用后 12 层 → 底层信息的价值

### 8.2 评估

在 TalkVid-Bench (500 clips, 15 语言) 上评估，按语言分组报告：
- SyncNet Confidence (口型精度)
- SyncNet Min Distance
- FVD (视频质量)

---

## 九、代码改动清单

| 文件 | 改动 | 说明 |
|------|------|------|
| `scripts/re_extract_audio_emb.py:49` | `use_layers = 12` → `use_layers = 24` | 提取全部 24 层 |
| `sgm/models/transformer.py` | 新增 `LanguageConditionedLayerAttention` 类 | ~5.3K 参数 |
| `sgm/models/transformer.py` | `AudioProjModel.__init__`: `blocks` 参数移除, 加 `num_languages`; `proj1` 输入维度改为 `seq_len * channels` (3840) | — |
| `sgm/models/transformer.py` | `AudioProjModel.forward`: 加 `lang_id` 参数, 先 LCLA 聚合再 flatten | — |
| `data_video.py` | `__getitem__` 读取 `info.Language` → `lang_id`, 加入 batch | — |
| `configs/*.yaml` | `AudioProjModel` 参数更新: 去掉 `blocks=12`, 加 `num_languages=15` | — |
| `diffusion_video.py` | `forward` / `shared_step` 传递 `lang_id` | — |
| `sample_video.py` | 推理时读取语言标识或自动检测 | — |
| **数据** | 重新提取所有训练数据的 audio embedding (12层→24层) | 存储 ×2 |
