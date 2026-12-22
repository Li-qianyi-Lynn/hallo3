# Defense PPT / Paper / Proposal 框架（2026-11-05）

**Deadline**: 2026-12-20 oral defense  
**交付物**: (1) 50-60 页 paper work, (2) 8-10 页 thesis proposal, (3) defense PPT

---

# Part I: Defense PPT 框架（~20 slides + 3 backup）

## Slide 结构总览

```
Section 1: Introduction & Problem             4 slides  (S1-S4)
Section 2: Method                             5 slides  (S5-S9)
Section 3: Experiments & Results              5 slides  (S10-S14)
Section 4: Discussion & Conclusion            3 slides  (S15-S17)
Backup                                        3 slides
─────────────────────────────────────
Total                                         ~20 slides
```

> 原则：每张 slide 只讲一个点，内容密度高，Background/Related Work 不单独成 section 而是融入 Introduction 和 Method。

---

### Section 1: Introduction & Problem（4 slides）

**Slide 1 — Title Slide**
- 标题：*Multilingual Audio-Driven Talking Head Generation via Omnilingual Speech Encoder on Video Diffusion Transformer*
- 你的名字、导师、学校、日期

**Slide 2 — Problem & Motivation**
- 一句话：现有 Video DiT talking head 依赖英语 wav2vec2-base，非英语口型严重退化
- 左右对比图：英语 → conf 6-7（口型正确）vs 非英语 → conf ~1（口型错乱）
- 根因：wav2vec2-base-960h 仅在 960h 英语上预训练 → 非英语音素特征丢失
- 应用一句话：多语言虚拟主播、跨语言视频翻译、数字人

**Slide 3 — Research Gap & Related Work**
- 空白矩阵图（核心视觉）：

```
                    3DMM/NeRF/UNet              Video DiT
单语言               VASA-1, EchoMimic...        Hallo3/4, OmniSync
多语言               MultiTalk, MuEx, Polyglot   ← 空白（我们）
```

- 现有多语言方案全在旧架构上；现有 DiT 全做英语
- 底部一行：vs LongCat 1.5（Whisper 有监督，~100语言）的差异化定位

**Slide 4 — Contributions**
1. 首个在 Video DiT 上做多语言 talking head
2. Omnilingual 自监督编码器 + adapter 线性回归初始化
3. 2×2 消融矩阵系统拆分编码器 vs 数据贡献
4. 基于 TalkVid 的多语言评估基准

---

### Section 2: Background & Related Work（8 slides）

**Slide 9 — Audio-Driven Talking Head: Task Definition**
- 输入：一张参考人脸图 + 一段音频
- 输出：口型与音频同步的说话视频
- 关键挑战：音画同步（lip sync）、身份保持、运动自然度

**Slide 10 — Hallo3: Our Base Model**
- CogVideoX-5B DiT backbone
- 两阶段训练：Stage 1 人脸外观 → Stage 2 音频驱动
- 核心组件：wav2vec2 → AudioProjModel（proj1→proj2→proj3）→ 32 context tokens → cross-attention at every DiT layer
- 图：Hallo3 架构图

**Slide 11 — wav2vec2: How Audio Encoding Works**
- 自监督对比学习：masked prediction on speech
- 12 层金字塔：底层=声学、中层=音素/韵律、高层=语义
- 原版 wav2vec2-base-960h：仅在 960 小时英语上预训练

**Slide 12 — Omnilingual wav2vec2**
- Meta 2025.11 发布，1600+ 语言，430 万小时预训练
- 同为 wav2vec2 架构（24 层 × 1024 维 vs 原版 12 层 × 768 维）
- 自监督，不依赖转录标签 → 语言无关的音素/韵律表征

**Slide 13 — Multilingual Talking Head: Prior Art**
- MultiTalk (Interspeech 2024)：20 语言，3DMM + NeRF
- MuEx (arXiv 2025.10)：Phoneme-Guided MoE，12 语言，音素-视素桥梁
- Polyglot (arXiv 2026.04)：扩散模型 + 3DMM
- 共同点：全部基于旧架构，没有人用 Video DiT

**Slide 14 — Audio Encoder Replacement: Prior Art**
- LongCat-Video-Avatar 1.5 (美团 2026.05)：wav2vec2 → Whisper-Large-v3 (1.5B, 有监督)
- PASE (2025.04)：Phoneme-Aware Speech Encoder，plug-and-play
- Wav2Sem (CVPR 2025)：wav2vec2 语义解耦
- 我们的差异：自监督 vs 有监督、1600+ vs ~100 语言、315M vs 1.5B

**Slide 15 — DiT Talking Head: State of the Art（2026）**
- READ (AAAI 2026)、PC-Talk (CVPR 2026)、OmniSync (NeurIPS 2025)、Hallo4 (SIGGRAPH Asia 2025)
- 趋势：DiT 已成主流，但全部只做英语
- Hallo 系列路线：Hallo3→Hallo4(质量)→Hallo-Live(实时)，没有做多语言

**Slide 16 — Evaluation: SyncNet**
- SyncNet 原理：音频-视觉同步性检测网络
- 核心指标：Confidence（越高越好）、Min dist（越低越好）、AV offset（接近 0）
- 参照分数：真值视频 conf=7.05、原版 Hallo3 conf=6.33
- 局限性：PVSync (2026.10) 显示 SyncNet 与人类评估相关性仅 0.34

---

### Section 3: Method（10 slides）

**Slide 17 — System Overview**
- 完整架构图（带颜色标注）：
  - 蓝色=冻结（DiT backbone）
  - 绿色=加载预训练权重并微调（proj1-3, conv, norm）
  - 橙色=新增随机初始化（adapter）
- 数据流：音频 → Omnilingual wav2vec2 → 取最后 12 层 → adapter(1024→768) → flatten → proj1→proj2→proj3 → 32 tokens → cross-attention

**Slide 18 — Challenge 1: Dimension Mismatch**
- 原版：12 层 × 768 维 = proj1 输入 46,080
- Omnilingual：24 层 × 1024 维 → 取最后 12 层 → 12 × 1024 → 如果直接 flatten = 61,440 ≠ 46,080
- 解决：Linear(1024→768) adapter 在 flatten 前降维 → proj1 输入仍为 46,080

**Slide 19 — Challenge 2: Pretrained Weight Preservation**
- 教训（G4 失败）：LTX-2 VAE 维度不匹配 → proj1 shape (512×46080 vs 512×640) 被跳过 → 整个 AudioProjModel 从随机初始化 → 7000 步 conf 仍=1.04
- 我们的设计：adapter 吸收维度差异，proj1/proj2/proj3 shape 完全不变 → 全部加载预训练权重
- 图示：左（G4 失败路径）vs 右（G1 正确路径）

**Slide 20 — Challenge 3: Adapter Initialization Matters**
- 问题：随机初始化的 adapter 输出 ≠ wav2vec2-base 特征分布 → proj1 的预训练权重收到"垃圾"输入
- 验证：G1 500 步 conf=1.069（和 G4 7000 步一样差）
- 图示：随机 adapter 输出的特征分布 vs wav2vec2-base 的特征分布

**Slide 21 — Solution: Linear Regression Initialization**
- 核心思路：两个 wav2vec2 模型的特征空间线性相关
- 方法：取 50 条音频，同时提取 Omnilingual 和 wav2vec2-base 特征，拟合线性映射
- 公式：`W, b = argmin || X_omni @ W^T + b - X_base ||²`
- adapter 的数学形式 `y = xW^T + b` 和线性回归完全一致 → 拟合结果就是 adapter 能表达的最优初始映射
- 拟合本身只需几秒，主要成本是特征提取（~10 分钟）

**Slide 22 — Layer Selection Strategy**
- wav2vec2 的层级信息分布（引用 Pasad et al. 2021）：
  - 浅层 → 声学特征
  - 中层 → 音素/语义峰值（最有区分度）
  - 深层 → 自编码器回归
- Omnilingual 24 层，取最后 12 层（第 13-24）→ 覆盖中层+深层
- 与 MMS 48 层对比：最后 12 层落在回归区，信息退化

**Slide 23 — Training Configuration**
- 训练数据：2700 条 TalkVid clips（英语 8K quality 集，seed=42）
- 训练步数：7000 步
- 优化器：AdamW lr=1e-5, bf16, DeepSpeed ZeRO-2
- 硬件：2× RTX Pro 6000 Blackwell
- 关键设计：audio embedding 预提取为 .pt 文件，训练时直接 load

**Slide 24 — Evaluation Design**
- 评估集构成：
  - val5（5 条）：快速迭代
  - val200（200 条，英语）：正式评估
  - eval_multilingual（200 条，中/西/印）：多语言评估（Phase 2）
- 评估指标：SyncNet Confidence / Min dist / AV offset
- Ground truth 上限：val200 conf=7.055

**Slide 25 — 2×2 Ablation Matrix Design**
- 表格：

```
                     英语 2700 条        多语言混合 2700 条
wav2vec2-base        G3 (对照)           M1 (隔离数据贡献)
Omnilingual          G1 (主实验)⭐        M2 (完整方案)⭐⭐
```

- 关键对比逻辑图（箭头连接）
- 控制变量表

**Slide 26 — Engineering Contributions**
- fairseq2 → HuggingFace 模型转换（422/430 keys）
- subprocess isolation 解决 decord 内存泄漏
- scratch 清理防护（touch_scratch.sh）
- B1 baseline 推理环境搭建

---

### Section 4: Experiments & Results（10 slides）

**Slide 27 — Experiment Timeline**
- Phase 0: Pipeline 验证 + LTX-2 VAE 实验 → 失败
- Phase 1: Omnilingual + adapter → G1 训练
- Phase 2: 多语言消融（如有结果）

**Slide 28 — G4: LTX-2 VAE Encoder — Failed Attempt**
- 表格：

| | GT | B1 (原版) | G4 (LTX-2, 7K步) | G4 (LTX-2, 9.8K步) |
|--|--|--|--|--|
| Conf | 7.12 | 6.33 | 1.04 | 0.749 |

- 口型完全没被音频驱动
- 三个根因：(1) 信息瓶颈 73x, (2) 重建 vs 判别表征, (3) 预训练权重丢失

**Slide 29 — Root Cause Deep Dive: Why LTX-2 Failed**
- 信息维度对比图：46,080 → 640（73x 压缩）
- 表征目标对比：self-supervised contrastive (wav2vec) vs reconstruction (VAE)
- 12 层 hierarchy vs 1 层 latent

**Slide 30 — G1 Early Result: Random Adapter Init**
- G1 500 步 conf=1.069（和 G4 一样差）
- 说明随机初始化 adapter → 预训练权重被"毒化"
- 引出线性回归初始化的必要性

**Slide 31 — G1 with Regression Init: [结果]**
- （如有结果填入；如无，标注 "Expected by 12/20"）
- 预期：500 步 conf > 3 → 方案可行
- 预期：7000 步 conf 接近 B1 的 6.33

**Slide 32 — B1 Baseline (val200)**
- 原版 Hallo3 val200 结果（已有 95/200，conf=6.001 avg）
- 完整结果（如可用）

**Slide 33 — G3: wav2vec2-base Retrained（对照）**
- （如有结果填入）
- 目的：隔离编码器 vs 数据量
- G3 ≈ B1 → 数据量足够；G3 << B1 → 数据量是瓶颈

**Slide 34 — Phase 2: Multilingual Ablation Results**
- 2×2 矩阵结果表（如有）
- 分语言报告（中文/西班牙语/印地语）
- （如无完整结果，展示实验设计 + 已有的部分结果 + 预期）

**Slide 35 — Qualitative Examples**
- 生成视频截图 / demo 视频链接
- 英语 vs 非英语对比
- B1 vs G1 对比

**Slide 36 — Summary Table**
- 所有实验组的汇总表：

| 实验 | Encoder | Data | Adapter | val200 Conf | eval_ml Conf |
|------|---------|------|---------|-------------|--------------|
| B0 GT | - | - | - | 7.055 | TBD |
| B1 原版 | wav2vec2-base | 大规模 | 无 | 6.001 | TBD |
| G4 LTX-2 | LTX-2 VAE | 英 2700 | 无 | 1.04 | - |
| G1 | Omnilingual | 英 2700 | ✅ 回归 | TBD | TBD |
| G3 | wav2vec2-base | 英 2700 | 无 | TBD | TBD |
| M1 | wav2vec2-base | 多 2700 | 无 | TBD | TBD |
| M2 | Omnilingual | 多 2700 | ✅ 回归 | TBD | TBD |

---

### Section 5: Analysis & Discussion（6 slides）

**Slide 37 — Why Self-Supervised > Supervised for This Task**
- Omnilingual（自监督）vs Whisper（有监督 ASR）
- 自监督保留完整的 12 层音素/韵律/语义金字塔
- ASR 编码器为转录优化 → 可能丢失韵律细节
- 参数量：315M vs 1.5B → 推理成本差 5x
- 语言覆盖：1600+ vs ~100

**Slide 38 — Adapter Init: Linear Regression vs Random**
- 对比实验：random init G1 vs regression init G1
- 数学直觉：adapter IS linear regression（相同函数形式）
- 更广泛的意义：任何编码器替换场景的通用方法论

**Slide 39 — Failure Analysis: What We Learned from G4**
- G4 失败不是浪费，而是关键发现：
  - 音频编码器的预训练目标决定适配性
  - 预训练权重保留是必要条件
  - 信息瓶颈分析框架可以预判编码器替换是否可行

**Slide 40 — Comparison with Concurrent Work**
- vs MuEx：离散音素-视素 vs 连续自监督表征
- vs LongCat 1.5：有监督 Whisper vs 自监督 Omnilingual
- vs Polyglot：3DMM vs 2D 端到端 Video DiT
- 定位图（2 轴：架构新/旧 × 多语言程度）

**Slide 41 — Limitations**
- 训练数据仅 2700 条（3.8h），远小于原版 Hallo3 的训练规模
- SyncNet 与人类评估相关性较低（PVSync 2026.10 显示 ρ=0.34）
- 多语言数据以中文为主（86%），小语种验证有限
- 仅做了 lip sync 评估，未做视觉质量（FID/FVD）和人工评估

**Slide 42 — Threats to Validity**
- 内部威胁：adapter 初始化策略可能对不同编码器组合不适用
- 外部威胁：结果基于 CogVideoX-5B DiT，不保证迁移到其他 DiT 架构
- 构造威胁：SyncNet 评估集 200 条可能不够代表性

---

### Section 6: Conclusion & Future Work（3 slides）

**Slide 43 — Contributions Summary**
- 重申 4 条 novelty（每条一句话 + 已有的定量证据）

**Slide 44 — Future Work**
- 短期：完成 2×2 消融矩阵（G3, M1, M2）
- 中期：扩大训练数据量（26K 非英语 + 8K 英语 → 更大规模训练）
- 中期：补充人工评估 + FVD/FID 视觉质量指标
- 长期：结合 DPO（Hallo4 思路）优化多语言生成质量
- 长期：探索层选取消融（A2）和 adapter 结构变体（非线性 adapter）

**Slide 45 — Thank You / Q&A**
- 联系方式
- 代码仓库链接

---

### Backup Slides（5 slides）

**Backup 1 — AudioProjModel 完整数据流**
- 完整 tensor shape 追踪表

**Backup 2 — fairseq2 → HuggingFace 转换细节**
- 422/430 key mapping 汇总

**Backup 3 — Decord Hang 根因和 subprocess isolation**
- py-spy stack trace + fork 方案

**Backup 4 — TalkVid 数据集统计**
- 语言分布、时长、质量分级

**Backup 5 — SyncNet 评估流程细节**
- 完整 pipeline：视频 → 人脸检测 → 裁剪 → 音画同步打分

---
---

# Part II: Paper Work 框架（50-60 页）

## 结构总览

```
Title Page                                    1 页
Abstract                                      1 页
Table of Contents                             1 页
List of Figures / Tables                      1 页
Chapter 1: Introduction                       5-6 页
Chapter 2: Background & Related Work          10-12 页
Chapter 3: Method                             10-12 页
Chapter 4: Experimental Setup                 5-6 页
Chapter 5: Results & Analysis                 8-10 页
Chapter 6: Discussion                         4-5 页
Chapter 7: Conclusion & Future Work           2-3 页
References                                    3-4 页
Appendix                                      3-5 页
─────────────────────────────────────
Total                                         ~55 页
```

---

### Chapter 1: Introduction（5-6 页）

**1.1 Motivation（1.5 页）**
- Audio-driven talking head generation 的应用场景
- 现有系统的英语偏见问题
- 非英语用户的需求增长
- 举例：wav2vec2-base 在中文音频上的失败表现

**1.2 Problem Statement（1 页）**
- 正式定义研究问题
- 输入/输出形式化
- 评估目标（lip sync quality across languages）

**1.3 Research Gap（1 页）**
- Video DiT 架构上无人做多语言
- 空白矩阵（旧架构×新架构 vs 单语言×多语言）
- 为什么这个空白存在（5 点原因）

**1.4 Contributions（1 页）**
- 4 条 novelty 的正式陈述

**1.5 Thesis Organization（0.5 页）**
- 各章节概述

---

### Chapter 2: Background & Related Work（10-12 页）

**2.1 Diffusion Models for Video Generation（2 页）**
- DDPM 基础
- Video DiT（CogVideoX）架构概述
- 从 UNet 到 DiT 的演进

**2.2 Audio-Driven Talking Head Generation（3 页）**
- 任务定义和主要流程
- Hallo 系列（Hallo → Hallo2 → Hallo3 → Hallo4 → Hallo-Live）
- 其他代表性方法：VASA-1, Loopy, FLOAT, OmniSync, READ, EchoMimicV3

**2.3 Audio Feature Representations for Talking Head（2 页）**
- wav2vec2 及其多层金字塔
- Whisper encoder（有监督 ASR）
- mel spectrogram（MuseTalk）
- 离散语音 token（VQTalker, From Tokens to Faces）
- 各表征类型在 talking head 中的应用对比

**2.4 Multilingual and Cross-Lingual Talking Head（3 页）**
- MultiTalk (Interspeech 2024)
- MuEx (arXiv 2025.10) — Phoneme-Guided MoE
- Polyglot (arXiv 2026.04) — Diffusion + 3DMM
- DisentTalk (ICME 2025) — 语义解耦 + CHDTF
- LongCat-Video-Avatar 1.5 (2026.05) — Whisper 替换 wav2vec2
- AudioFace (2026.05) — LLM 辅助
- 技术路线对比表

**2.5 Omnilingual Speech Representations（1 页）**
- Meta Omnilingual ASR (2025.11)
- MMS (2023)
- 自监督 vs 有监督语音表征的特性差异

**2.6 Summary and Positioning（0.5 页）**
- 总结空白，引出我们的方法

---

### Chapter 3: Method（10-12 页）

**3.1 Overview（1 页）**
- 系统架构图（完整 pipeline）
- 设计原则：最小改动、保留预训练权重、模块化

**3.2 Base Model: Hallo3（2 页）**
- CogVideoX-5B DiT 架构细节
- AudioProjModel 的完整数据流（含 tensor shape）
- wav2vec2 12 层特征 → flatten → proj1→proj2→proj3 → 32 context tokens → cross-attention

**3.3 Audio Encoder Replacement（2 页）**
- 为什么需要替换 wav2vec2-base
- 候选编码器对比（Omnilingual, MMS, Whisper, w2v-BERT 2.0）
- 选择 Omnilingual 的理由：架构兼容性、语言覆盖、参数量

**3.4 Adapter Design for Pretrained Weight Preservation（2 页）**
- 维度桥接：Linear(1024, 768)
- 放置位置：AudioProjModel 内部，flatten 之前
- 效果：proj1/proj2/proj3 shape 不变 → 全部保留预训练权重
- 参数量分析：adapter ~79 万 vs 全模型 ~50 亿 (0.016%)

**3.5 Linear Regression Initialization（2 页）**
- 动机：随机初始化 → 预训练权重收不到有意义输入
- 方法：对齐两个 wav2vec2 模型的特征空间
- 公式推导：OLS 最优解 W* = (X^T X)^{-1} X^T Y
- 为什么线性回归"恰好是最优的"：adapter 本身就是线性层
- 与 Procrustes Analysis / CCA 的关系

**3.6 Layer Selection Strategy（1 页）**
- Omnilingual 24 层 → 取最后 12 层（第 13-24）
- Pasad et al. (2021) 层级分析
- 24 层 vs 48 层（MMS）的差异

**3.7 Failed Approach: LTX-2 Audio VAE（1 页）**
- 实验过程
- 失败的三个根因
- 从失败中提炼的设计原则

---

### Chapter 4: Experimental Setup（5-6 页）

**4.1 Dataset（2 页）**
- TalkVid (CVPR 2026 Findings)：1244h, 15+ 语言, 7729 speakers
- 训练集构建：8K quality 集 → 剔除 val+eval → 抽 2700 条 (seed=42)
- 评估集：val200（200 条英语）、eval_multilingual（200 条中/西/印）
- 数据预处理流程

**4.2 Evaluation Metrics（1 页）**
- SyncNet: Confidence, Min dist, AV offset
- Ground truth 上限（val200: 7.055; val5: 7.12）
- 分语言报告策略

**4.3 Experiment Design（2 页）**
- Baseline 组：B0 (GT), B1 (原版 Hallo3), B2 (噪声基线)
- Phase 1 消融：G1 (Omnilingual+adapter), G3 (wav2vec2 重训), G4 (LTX-2)
- Phase 2 消融：M1 (wav2vec2+多语言数据), M2 (Omnilingual+多语言数据)
- 变量控制表

**4.4 Implementation Details（1 页）**
- 训练：AdamW lr=1e-5, bf16, ZeRO-2, 7000 steps
- 硬件：AICR 集群，RTX Pro 6000 Blackwell
- fairseq2→HF 转换细节
- Audio embedding 预提取

---

### Chapter 5: Results & Analysis（8-10 页）

**5.1 LTX-2 VAE Encoder Experiment (G4)（2 页）**
- 定量结果表
- 根因分析（信息瓶颈、表征类型、权重丢失）
- Loss 曲线分析

**5.2 Omnilingual Encoder Experiment (G1)（3 页）**
- Random init 早期结果（500 步 conf=1.069）
- Regression init 结果（如有）
- 与 B1 对比
- Checkpoint 步数趋势（A3 消融）

**5.3 wav2vec2-base Retrain Control (G3)（1 页）**
- 结果及与 B1 的对比
- 数据量是否足够的判断

**5.4 Multilingual Ablation (Phase 2)（2 页）**
- 2×2 矩阵完整结果
- 分语言报告
- 编码器 vs 数据的贡献拆分

**5.5 Qualitative Results（1-2 页）**
- 生成视频截图对比
- 典型成功/失败案例分析

---

### Chapter 6: Discussion（4-5 页）

**6.1 Self-Supervised vs Supervised Audio Encoders（1.5 页）**
- 与 LongCat 1.5 (Whisper) 的路线对比
- 各自优劣分析

**6.2 Adapter Initialization as a General Methodology（1 页）**
- 线性回归初始化的通用性
- 适用条件：两个编码器特征空间线性相关

**6.3 Lessons from the Failed LTX-2 Approach（1 页）**
- 编码器替换的三个必要条件
- 预判编码器替换可行性的框架

**6.4 Limitations（1 页）**
- 数据规模、评估指标、语言覆盖偏斜、缺少人工评估

---

### Chapter 7: Conclusion & Future Work（2-3 页）

**7.1 Summary of Contributions**
- 4 条 novelty 重申

**7.2 Future Directions**
- 扩大训练规模
- 补充评估（FVD, 人工评估, PVSync）
- adapter 结构变体
- 与 DPO (Hallo4) 结合
- 层选取消融

---

### References（3-4 页）
- 预计 40-50 篇参考文献

### Appendix（3-5 页）
- A: AudioProjModel 完整 tensor shape 追踪
- B: fairseq2→HF 转换 key mapping 表
- C: 训练 loss 曲线
- D: SyncNet 逐条评估结果
- E: 工程贡献清单（decord fix, scratch prevention 等）

---
---

# Part III: Thesis Proposal 框架（8-10 页）

## 结构总览

```
1. Title & Abstract                           0.5 页
2. Introduction & Motivation                  1.5 页
3. Related Work                               2 页
4. Proposed Method                            2 页
5. Preliminary Results                        1 页
6. Proposed Experiments & Timeline            1.5 页
7. Expected Contributions                     0.5 页
References                                    1 页
─────────────────────────────────────
Total                                         ~10 页
```

---

### 1. Title & Abstract（0.5 页）

**建议标题**：
*Multilingual Audio-Driven Talking Head Generation via Omnilingual Speech Encoder on Video Diffusion Transformer*

或更简洁版本：
*Cross-Lingual Talking Head Generation with Self-Supervised Multilingual Audio Encoding on Video DiT*

**Abstract**（150-200 words）：
- 问题：现有 Video DiT talking head 模型依赖英语 wav2vec2-base，非英语口型严重退化
- 方案：替换为 Omnilingual wav2vec2 (1600+ 语言) + Linear adapter + 线性回归初始化
- 初步结果：LTX-2 VAE 替换失败（根因分析），Omnilingual + adapter 方案实现中
- 实验设计：2×2 消融矩阵（编码器 × 数据），英语+多语言双评估集
- 意义：填补 Video DiT + 多语言 talking head 的研究空白

---

### 2. Introduction & Motivation（1.5 页）

**2.1 Background**
- Audio-driven talking head generation 的定义和应用
- Video DiT (CogVideoX) 成为 2025-2026 主流架构
- 关键组件：音频编码器提取语音特征 → cross-attention 驱动口型

**2.2 Problem**
- Hallo3 使用 wav2vec2-base-960h（仅英语 960 小时预训练）
- 非英语音频输入时 lip sync 质量骤降
- 实证：SyncNet Confidence 从 6.33（英语）降至接近随机（非英语）

**2.3 Research Gap**
- 空白矩阵图
- 现有多语言方案全部基于旧架构（3DMM/NeRF/UNet）
- 没有人在 Video DiT 上研究跨语言泛化

**2.4 Research Questions**
1. 在 Video DiT 架构上，替换音频编码器为多语言编码器能否恢复英语口型同步并支持非英语？
2. 音频编码器类型和训练数据语言分布各自对跨语言口型同步的贡献有多大？
3. 如何在不丢失预训练权重的前提下接入新编码器？

---

### 3. Related Work（2 页）

**3.1 Audio-Driven Talking Head with Diffusion Models**
- Hallo 系列（Hallo → Hallo3 → Hallo4）
- 其他 DiT 方案：OmniSync, READ, PC-Talk
- 全部只做英语

**3.2 Multilingual Talking Head**
- MultiTalk, MuEx, Polyglot, DisentTalk — 全部旧架构
- LongCat 1.5 — 换了 Whisper 但不做多语言

**3.3 Audio Representations for Face Animation**
- wav2vec2 层级结构
- Whisper, PASE, Wav2Sem, mel spectrogram
- Omnilingual wav2vec2 (Meta 2025.11)

**3.4 Gap Summary**
- 三行总结空白 + 我们的定位

---

### 4. Proposed Method（2 页）

**4.1 System Design**
- 架构图
- Omnilingual wav2vec2 替换 wav2vec2-base
- Linear(1024→768) adapter 保留预训练权重

**4.2 Linear Regression Adapter Initialization**
- 动机 + 公式 + 为什么线性就够了

**4.3 2×2 Ablation Matrix**
- G1/G3/M1/M2 实验设计
- 变量控制表

---

### 5. Preliminary Results（1 页）

**5.1 Baseline Established**
- B0 (GT): val200 conf=7.055
- B1 (原版 Hallo3): val5 conf=6.33, val200 部分完成 conf≈6.0

**5.2 Failed Approach: LTX-2 VAE (G4)**
- conf=1.04, 三个根因已分析
- 关键教训：编码器预训练目标决定适配性

**5.3 G1 Early Result**
- Random init 500 步 conf=1.069 → 引出回归初始化的必要性
- 回归初始化正在实施

**5.4 Engineering Contributions**
- Omnilingual 模型转换（fairseq2→HF）
- Pipeline 搭建与调试历程

---

### 6. Proposed Experiments & Timeline（1.5 页）

**6.1 Remaining Experiments**

| 实验 | 状态 | 预计完成 |
|------|------|---------|
| G1 回归初始化 + 7000 步 | 进行中 | 11 月中旬 |
| G3 wav2vec2-base 重训 | 未开始 | 11 月下旬 |
| eval_multilingual 构建 | 未开始 | 11 月下旬 |
| M1 wav2vec2 + 多语言数据 | 未开始 | 12 月初 |
| M2 Omnilingual + 多语言数据 | 未开始 | 12 月初 |
| 结果汇总 + 论文撰写 | — | 12 月中旬 |

**6.2 Timeline**

```
11月第1-2周：G1 回归初始化训练 + SyncNet 评估
11月第3周：G3 对照实验 + 多语言评估集构建
11月第4周：M1/M2 多语言消融训练
12月第1周：全部结果汇总 + 分析
12月第2周：论文撰写 + PPT 制作
12月第3周（12/20）：Oral Defense
```

**6.3 Contingency Plan（如果 G1 失败）**
- 如果 G1 回归初始化 conf 仍 < 3：尝试 adapter 更高学习率 / 两阶段训练 / 非线性 adapter
- 如果时间不够完成全部 2×2 矩阵：至少完成 G1 + G3（证明编码器替换有效），M1/M2 留作 future work
- 论文可以以"方法论 + 失败分析 + 部分验证"为主，消融矩阵的完整结果非必须

---

### 7. Expected Contributions（0.5 页）

1. 首个在 Video DiT 上实现多语言 talking head 的方案
2. Omnilingual 自监督编码器 + adapter 线性回归初始化方法论
3. 编码器 × 数据 2×2 系统消融
4. 多语言评估基准

---

### References（1 页）
- 预计 20-25 篇核心引用

---
---

# Part IV: 你做过的所有工作汇总

## 按类别整理

### A. 架构设计与实现

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| Hallo3 pipeline 搭建（Explorer 集群） | 7 月 | 100-iter Stage 1 验证通过 |
| LTX-2 VAE 编码器替换 | 9 月 | 移植 11 个文件，修改 AudioProjModel |
| Omnilingual wav2vec2 模型转换 | 10 月底 | fairseq2→HF，422/430 keys |
| AudioProjModel adapter 设计 | 10 月中 | Linear(1024→768)，保留预训练权重 |
| Linear regression adapter 初始化 | 10 月底 | fit_adapter_init.py |
| 取层策略设计 | 10 月底 | 24 层取最后 12 层 |

### B. 数据工程

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| TalkVid 数据处理 pipeline | 7-9 月 | talkvid_workflow 文档 |
| 4K 数据切割与预处理 | 9 月 | 2719 clips，完整 images/face_emb/face_mask/audio_emb |
| 英/非英数据分割 | 10 月初 | 148K 英语 + 26K 非英语 |
| Val/Eval 评估集构建 | 10 月初 | val=291, eval=350, 零泄漏 |
| val200 正式评估集 | 10 月底 | 200 条英语，seed=0 |
| 8K quality 训练集重建 | 10 月底 | 2700 条，seed=42 |
| 静音音频清理 | 10 月初 | 451 条 < -60dB 移除 |
| Audio embedding 重新提取 | 10 月底 | 2700 条 Omnilingual 特征 |

### C. 训练与实验

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| LTX-2 VAE 训练 (G4) | 9-10 月 | 7000/9800 步，conf=1.04/0.749 |
| SyncNet 评估搭建 | 10 月初 | 完整 pipeline，GT/B1/G4 打分 |
| B0 Ground Truth 打分 | 10 月底 | val5=7.12, val200=7.055 |
| B1 原版 Hallo3 推理 | 10-11 月 | val5=6.33, val200 进行中 |
| G1 Omnilingual 训练 | 10 月底 | 500 步 conf=1.069（random init） |

### D. Debug 与工程

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| NCCL timeout 根因排查 | 9 月底 | Debug print GIL + eval 不均衡 |
| Decord hang 根因排查 | 10 月初 | py-spy → subprocess isolation |
| 线程泄漏确认与修复 | 10 月初 | os.fork() 隔离方案 |
| Scratch 清理防护 | 10 月底 | touch_scratch.sh |
| 集群迁移（Explorer→AICR） | 9 月 | 环境搭建、兼容性调试 |
| InsightFace buffalo_l 修复 | 10 月 | name="" → name="buffalo_l" |
| DeepSpeed contiguous_gradients fix | 10 月底 | train_video.py 修复 |

### E. 根因分析与研究洞察

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| LTX-2 VAE 失败三根因分析 | 10 月中 | 信息瓶颈、表征类型、权重丢失 |
| 编码器候选对比分析 | 10 月中 | 4 个候选排序 |
| AudioProjModel 深度技术文档 | 10 月中 | pipeline walkthrough + 直觉解释 |
| Adapter 初始化问题分析 | 10 月底 | random init 毒化预训练权重 |
| Related work 完整调研 | 10-11 月 | 30+ 论文，竞争态势，4 条 novelty |

### F. 文档与调研

| 工作 | 时间 | 关键产出 |
|------|------|---------|
| 完整技术文档体系 | 7-11 月 | 30+ 文档，从 pipeline 到 debug 到 research plan |
| 2 次 related work 调研 | 10-11 月 | 覆盖 2024-2026 全部相关工作 |
| Research plan 3 次迭代 | 7-10 月 | 从初始计划到正式实验设计 |
| 2×2 消融矩阵设计 | 10 月底 | 完整变量控制 + 预期结果分析 |
