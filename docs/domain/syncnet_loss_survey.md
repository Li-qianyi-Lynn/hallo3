# SyncNet 做训练 Loss 的文献调研

> 日期: 2026-11-20
> 问题: SyncNet 作为训练损失（而非仅评估指标）在 talking face 生成中的使用现状

---

## 一、结论先行

1. **SyncNet 做训练 loss 在 GAN 时代是标配**（2020-2023），Wav2Lip 开创，大量后续工作沿用
2. **扩散模型里只有 LatentSync (字节, 2024.12) 一家真正这么做了**，且踩了大量坑
3. **2025 年趋势是去掉 SyncNet loss**——HighSync、StableDub、OmniSync 均不用 SyncNet 训练，靠更强的音频编码器 (Whisper) 和架构改进达到同等或更好效果
4. ECCV 2024 论文指出标准 SyncNet loss 本身就不稳定，即使 GT 视频也经常拿低分

---

## 二、GAN 时代：SyncNet Loss 是标配

### Wav2Lip (ACM MM 2020) — 开创者

- **论文**: "A Lip Sync Expert Is All You Need for Speech to Lip Generation In the Wild"
- **arXiv**: 2008.10010
- **做法**: 预训练一个加深版 SyncNet (在 LRS2 上训练)，冻结后做判别器
  - 输入: 连续 5 帧下半脸 + 对应 mel-spectrogram
  - Loss: `L_sync = (1/N) Σ -log(P_sync)`, P_sync 是 cosine sim 过 BCE
  - SyncNet 权重冻结，只训练生成器
- **地位**: 所有后续 SyncNet loss 工作的基础

### PC-AVS (CVPR 2021)

- **论文**: "Pose-Controllable Talking Face Generation by Implicitly Modularized Audio-Visual Representation"
- **arXiv**: 2104.11116
- **做法**: 预训练 SyncNet 提供 sync loss，增强唇部表示

### SyncTalkFace (AAAI 2022)

- **论文**: "Talking Face Generation with Precise Lip-Syncing via Audio-Lip Memory"
- **做法**: 双 sync loss
  - 音频-视觉 sync loss（标准 SyncNet）
  - 视觉-视觉 sync loss（生成唇部 vs audio-lip memory 召回的唇部）
  - 两者结合效果最好

### VideoReTalking (SIGGRAPH Asia 2022)

- **论文**: "VideoReTalking: Audio-based Lip Synchronization for Talking Head Video Editing In the Wild"
- **arXiv**: 2211.14758
- **做法**: SyncNet 做 lip-sync discriminator，配合 LPIPS 感知损失

### DINet (AAAI 2023)

- **论文**: "DINet: Deformation Inpainting Network for Realistic Face Visually Dubbing on High Resolution Video"
- **做法**: 两阶段训练
  - Stage 1 (帧级): 只用感知损失 + GAN loss
  - Stage 2 (片段级): 加入冻结 SyncNet 的 sync loss

### TalkLip (2023)

- **论文**: "Seeing What You Said: Talking Face Generation Guided by a Lip Reading Expert"
- **arXiv**: 2303.17480
- **做法**: 变体——用 AV-HuBERT (唇读模型) 替代 SyncNet 做 contrastive loss
  - 音频 embedding 和对应帧的视觉特征拉近，不对应帧的拉远

### AVSyncNet (ECCV 2024) — 指出 SyncNet Loss 不稳定

- **论文**: "Audio-Driven Talking Face Generation with Stabilized Synchronization Loss"
- **关键发现**: 标准 SyncNet 的 cosine similarity **非常不稳定**——即使是 GT 音视频对也经常拿低分
- **做法**: 提出 AVSyncNet（shift-invariant 的改进版）+ stabilized sync loss
- **意义**: 如果我们要用 SyncNet loss，应参考此文的改进方案，不要用原版

---

## 三、扩散模型时代：只有 LatentSync 一家

### LatentSync (字节跳动, 2024.12) — 唯一的扩散 + SyncNet Loss

- **论文**: "LatentSync: Taming Audio-Conditioned Latent Diffusion Models for Lip Sync with SyncNet Supervision"
- **arXiv**: 2412.09262
- **GitHub**: github.com/bytedance/LatentSync
- **架构**: SD 1.5 UNet + Whisper 音频编码器

**核心做法**:
1. 训练中用 one-step 方法从预测噪声估算 clean latent
2. 通过 VAE Decoder 解码回 pixel 空间
3. 在 pixel 空间对嘴部区域施加 SyncNet loss
4. `L_sync = E[SyncNet(Decode(z_hat_0)_{f:f+16}, audio_{f:f+16})]`

**两阶段训练**:
- Stage 1: 只用 `L_simple`（标准扩散损失）
- Stage 2: `L_total = λ1·L_simple + λ2·L_sync + λ3·L_lpips + λ4·L_trepa`

**踩过的关键坑**:

| 坑 | 细节 | 解决方案 |
|----|------|---------|
| **latent 空间 SyncNet 不收敛** | 直接在 latent 上算 SyncNet loss，loss 卡在 0.69（=随机猜） | 必须解码回 pixel 空间 |
| **标准 SyncNet 高分辨率不收敛** | 用原版 SyncNet 在高分辨率上训不动 | 重新训练 StableSyncNet (HDTF 94% acc) |
| **shortcut learning** | 模型发现让嘴巴模糊/静止反而 SyncNet 惩罚不大 | 加 TREPA 时序一致性约束 |
| **计算开销大** | 每步都要跑 VAE Decoder | 这是无法回避的代价 |

**这是我们最直接的参考文献**，但要注意他们是 SD 1.5 UNet，我们是 DiT，架构差异较大。

---

## 四、2025 年趋势：去掉 SyncNet Loss

### HighSync (2025) — 不用 SyncNet 达到 SOTA

- **论文**: "HighSync: High-Quality Lip Synchronization via Latent Diffusion Models"
- **arXiv**: 2605.16918
- **做法**: 只用 Whisper 音频 cross-attention + Reference U-Net，不加 SyncNet loss
- **结果**: LSE-C 7.02 (VFHQ), 7.72 (HDTF)，超过所有扩散和 GAN 方法
- **意义**: 证明了更强的音频编码器 + 更好的架构设计 > SyncNet loss

### StableDub (2025) — 明确反对 SyncNet Loss

- **论文**: "StableDub: Taming Diffusion Prior for Generalized and Efficient Visual Dubbing"
- **arXiv**: 2509.21887
- **核心论点**: SyncNet 要求在 RGB pixel 层面反向传播，和 latent diffusion 不兼容
  - 训练开销大（每步多一次 VAE decode）
  - 梯度信号质量差（穿过冻结 VAE Decoder 后梯度衰减）
- **做法**: 完全在 latent 空间算 loss，不用 SyncNet
- **结果**: 同等 sync 效果，更快收敛，更低显存

### OmniSync (NeurIPS 2025) — 不用 SyncNet

- **论文**: "OmniSync: Towards Universal Lip Synchronization via Diffusion Transformers"
- **arXiv**: 2505.21448
- **做法**: Flow matching + 动态时空 CFG，SyncNet 只做评估
- **架构**: DiT（和我们同类型），但不用 SyncNet loss

---

## 五、对我们架构决策的影响

### 如果坚持加 SyncNet Loss

最直接的参考：
1. **LatentSync** (arXiv:2412.09262) — 扩散模型 + SyncNet loss 的唯一完整方案
2. **Wav2Lip** (arXiv:2008.10010) — SyncNet loss 的原始公式
3. **AVSyncNet** (ECCV 2024) — 改进版 SyncNet，解决不稳定问题

需要注意的风险：
- VAE Decoder 每步解码的计算开销
- 标准 SyncNet loss 不稳定（ECCV 2024 已证明）
- latent 空间不能直接用，必须解码回 pixel（LatentSync 已证明）
- 2025 年主流在往反方向走

### 替代路线（2025 主流）

不加 SyncNet loss，改用更强的音频编码器和架构改进：

| 方向 | 参考 | 说明 |
|------|------|------|
| Whisper 替代/补充 wav2vec2 | HighSync, LatentSync, MuseTalk | 97 语言，音频理解更强 |
| 更好的 audio cross-attention | HighSync | 层级化音频注入 |
| Latent 空间直接优化 | StableDub | 避开 pixel-space 解码开销 |
| Flow matching | OmniSync, FLOAT | 替代 DDPM，时序更平滑 |
| Phoneme-aware 编码 | PASE (arXiv:2504.05803) | 显式 phoneme-viseme 对齐，+13-14% |

### 建议的优先级

```
优先级 1 (低风险, 高收益):
  → 更强的音频编码器 (Whisper 或 Whisper+wav2vec2 双编码器)
  → 参考: HighSync, MuseTalk

优先级 2 (中风险, 中收益):
  → Phoneme-aware 对齐
  → 参考: PASE, MuEx

优先级 3 (高风险, 收益不确定):
  → SyncNet training loss
  → 参考: LatentSync (唯一扩散模型先例)
  → 2025 年趋势在反方向
```

---

## 六、完整参考文献列表

| # | 论文 | 年份 | 会议/来源 | arXiv | 与 SyncNet 的关系 |
|---|------|------|-----------|-------|-------------------|
| 1 | Wav2Lip | 2020 | ACM MM | 2008.10010 | 开创 SyncNet 做训练 loss |
| 2 | PC-AVS | 2021 | CVPR | 2104.11116 | SyncNet sync loss |
| 3 | SyncTalkFace | 2022 | AAAI | - | 双 sync loss (AV + VV) |
| 4 | VideoReTalking | 2022 | SIGGRAPH Asia | 2211.14758 | SyncNet 判别器 |
| 5 | DINet | 2023 | AAAI | - | 两阶段，Stage 2 加 SyncNet |
| 6 | TalkLip | 2023 | - | 2303.17480 | AV-HuBERT 替代 SyncNet |
| 7 | AVSyncNet | 2024 | ECCV | - | 指出 SyncNet 不稳定，提出改进 |
| 8 | LPIPS-AttnWav2Lip | 2024 | - | 2602.00189 | Wav2Lip SyncNet + LPIPS |
| 9 | **LatentSync** | 2024 | arXiv | **2412.09262** | **扩散模型唯一用 SyncNet loss** |
| 10 | SyncDiff | 2025 | WACV | 2503.13371 | SyncNet 仅评估，架构改进 |
| 11 | HighSync | 2025 | arXiv | 2605.16918 | 不用 SyncNet 达 SOTA |
| 12 | StableDub | 2025 | arXiv | 2509.21887 | 明确反对 SyncNet loss |
| 13 | OmniSync | 2025 | NeurIPS | 2505.21448 | 不用 SyncNet，DiT + Flow matching |
