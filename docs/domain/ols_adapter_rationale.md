# 为什么用 OLS 线性回归初始化 Adapter

> 记录 adapter 初始化方案的完整推理链：问题 → 根因 → 为什么选 OLS → 线性假设的依据 → 实测验证。

---

## 1. 问题背景

将音频编码器从 **wav2vec2-base-960h (英文, 768维, 12层)** 替换为 **Omnilingual/MMS wav2vec2 (多语言, 1024维, 24层)** 后，维度不匹配，需要在 `AudioProjModel` 中插入一个 `adapter: Linear(1024 → 768)` 层。

随机初始化 adapter 后，G1 训练 500 步推理结果：

| 条件 | SyncNet Confidence | Min dist | AV offset |
|------|-------------------|----------|-----------|
| 真值 | 7.478 | 7.077 | −1 |
| 原版 Hallo3（预训练） | 7.278 | 8.286 | −2 |
| **G1 Omnilingual 500 步（随机 adapter）** | **1.069** | **13.593** | **5** |

conf = 1.069，和噪声基线一样——口型完全没被音频驱动。

---

## 2. 根因：随机初始化 = 给预训练权重喂垃圾

原版数据流（端到端配合好的）：

```
wav2vec2-base (768维)
  → proj1 (预训练，学会了"从 768 维特征中提取口型信号")
  → proj2 → proj3 → cross-attention → 驱动口型
  ✅ conf = 7.278
```

插入随机 adapter 后：

```
Omnilingual (1024维)
  → adapter (随机初始化 → 输出无意义的 768 维向量)
  → proj1 (预训练权重，但收到的是垃圾输入 → 输出也是垃圾)
  → proj2 → proj3 → cross-attention → 口型不动
  ❌ conf = 1.069
```

**核心矛盾**：proj1/proj2/proj3 的预训练权重期望收到 wav2vec2-base 分布的 768 维特征。随机 adapter 的输出与这个分布完全不匹配，预训练优势被彻底浪费。

---

## 3. 解决方案：OLS 线性回归初始化

### 3.1 核心思路

用训练数据中的音频，同时提取两个模型的特征，拟合一个最小二乘线性映射：

```
用 50 条音频 → 同时提取两组特征
  wav2vec2-base:  (T, 12, 768)   — proj1 期望的输入（Y）
  Omnilingual:    (T, 12, 1024)  — adapter 的输入  （X）

OLS: W, b = argmin || X @ W.T + b - Y ||²

用 W, b 初始化 adapter
→ adapter 从训练第 0 步就输出 ≈ wav2vec2-base 特征
```

### 3.2 为什么 OLS 就够了

关键洞察：**adapter 本身就是 `y = xW^T + b`，和线性回归的数学形式完全一致**。

OLS 求解的不是对真实映射的"近似"——而是在 adapter 这个 `Linear(1024, 768)` 能表达的函数空间里的**精确最优解**。不存在更好的线性初始化。

---

## 4. 线性假设的依据

"两个模型的特征空间存在线性相关性"这个假设有三个层面的支撑：

### 4.1 先验：同架构 + 同目标 → 表征对齐

wav2vec2-base 和 Omnilingual 共享：
- **同一架构**：CNN feature extractor + Transformer encoder
- **同一自监督目标**：对比学习（从 masked 语音中预测量化特征）
- 仅训练数据不同（英文 960h vs 多语言 300M 小时）

在表征学习领域，**相同架构 + 相同训练目标**的模型，即使训练数据不同，学出的内部表征通常是线性等价的。这已被大量研究验证：

- **CKA (Centered Kernel Alignment)**：Kornblith et al., 2019 — 同类模型不同训练 run 的表征高度对齐
- **Cross-lingual word embedding alignment**：Mikolov et al., 2013 — 不同语言的 word embedding 可以用线性变换对齐（这正是多语言 NLP 的基础）
- **Model stitching**：Lenc & Vedaldi, 2015 — 同架构不同初始化的 CNN，中间层可以用线性层"缝合"

wav2vec2-base → Omnilingual 的关系（同架构、同目标、不同数据规模）正是线性对齐效果最好的情况。

### 4.2 维度关系支持

1024 → 768 是高维到低维的投影。Omnilingual 在更大数据上训练，特征空间更丰富（包含更多语言的信息）。线性投影丢掉冗余维度、保留与 wav2vec2-base 共性的部分，是数学上合理的操作。

### 4.3 实测验证：R² ≈ 0.70

在 50 条音频上拟合后，OLS 回归的评估指标：

```
R² ≈ 0.70
```

**解读**：
- **70% 的方差可以被线性变换解释** — 线性相关性很强
- **不是 1.0** — 还有 ~30% 的非线性差异，需要后续训练来补偿
- **远高于随机基线** — 如果两个特征空间无关，R² ≈ 0

| R² 范围 | 含义 | adapter 策略 |
|---------|------|-------------|
| < 0.3 | 线性关系弱 | 需要非线性 adapter（如 2 层 MLP） |
| 0.3 - 0.6 | 中等线性关系 | 线性 adapter 可用但需要更多训练步数 |
| **0.6 - 0.8** | **强线性关系** | **线性 adapter + OLS 初始化，微调即可** |
| > 0.9 | 几乎线性等价 | adapter 几乎不需要训练 |

R² = 0.70 落在"强线性关系"区间，说明：
1. `Linear(1024, 768)` 作为 adapter 结构是合适的，不需要更复杂的非线性层
2. OLS 初始化后 proj1 能收到"大致对"的输入，不再是垃圾
3. 剩余 30% 的差异通过端到端训练来补偿

---

## 5. 效果对比

| | 随机初始化 | OLS 初始化 |
|---|---|---|
| adapter 初始输出 | 无意义的 768 维向量 | ≈ wav2vec2-base 的 768 维特征 |
| proj1 收到的输入 | 与预训练分布不匹配 → 失效 | 与预训练分布接近 → 正常工作 |
| 训练起点 | 从零学习特征空间对齐 | 已有 70% 对齐，微调即可 |
| 500 步 SyncNet conf | ~1（已验证） | 应接近原版水平（~6-7） |

---

## 6. 实现

拟合脚本：`scripts/fit_adapter_init.py`

```bash
PYTHONPATH=. python ../scripts/fit_adapter_init.py \
    --base-model <wav2vec2-base-960h 路径> \
    --omni-model <omnilingual-w2v2-300m 路径> \
    --json ../data/talkvid_train_2700.json \
    --n 50 --seed 0 \
    --output ../configs/adapter_init.pt
```

训练时加载：
```python
init = torch.load("configs/adapter_init.pt")
model.audio_proj.adapter.weight.data = init["weight"]  # (768, 1024)
model.audio_proj.adapter.bias.data = init["bias"]       # (768,)
```

---

## 7. 参考文献

- Kornblith, S., et al. "Similarity of Neural Network Representations Revisited." ICML 2019. — CKA 度量，证明同类模型表征线性对齐
- Mikolov, T., et al. "Exploiting Similarities among Languages for Machine Translation." 2013. — 跨语言 word embedding 线性对齐的开创性工作
- Lenc, K. & Vedaldi, A. "Understanding Image Representations by Measuring Their Equivariance and Equivalence." CVPR 2015. — 同架构不同初始化模型的线性缝合
- Bansal, Y., et al. "Revisiting Model Stitching to Compare Neural Representations." NeurIPS 2021. — 更系统的 model stitching 研究
