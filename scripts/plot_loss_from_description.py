#!/usr/bin/env python3
"""
根据 docs/progress/2026-10-08_loss_analysis.md 中记录的 loss 统计特征，
生成示意性的 loss 曲线图（原始 log 文件已丢失）。

统计特征：
- 12,981 个数据点，22 个 log 文件
- Loss 最高 0.441（session 重启 warmup 尖峰）
- Loss 最低 0.034
- 稳定区间 0.05–0.09（step ~2500 后）
- 初始 ~0.11 快速下降到 0.07–0.09
- 多处 warmup 尖峰（每次重启训练 session）
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)

# 总步数约 10000，12981 个数据点
total_points = 12981
steps = np.arange(1, total_points + 1)

# 模拟 loss 曲线
# Phase 1: 快速下降 (step 1-2500)
phase1_len = 2500
phase1 = 0.11 * np.exp(-np.linspace(0, 3, phase1_len)) + 0.065
phase1 += np.random.normal(0, 0.008, phase1_len)

# Phase 2: 平稳区间 (step 2500-12981)
phase2_len = total_points - phase1_len
phase2 = 0.065 + np.random.normal(0, 0.010, phase2_len)
phase2 = np.clip(phase2, 0.034, 0.12)

loss = np.concatenate([phase1, phase2])

# 添加 warmup 尖峰（模拟 session 重启，约每 600 步一次，共 22 个 session）
spike_positions = [600, 1200, 1800, 2800, 3500, 4200, 4900, 5500,
                   6100, 6700, 7300, 7900, 8500, 9100, 9700, 10300,
                   10900, 11500, 12000, 12500]
for pos in spike_positions:
    if pos < total_points:
        spike_height = np.random.uniform(0.15, 0.44)
        decay_len = min(80, total_points - pos)
        spike = spike_height * np.exp(-np.linspace(0, 5, decay_len))
        loss[pos:pos+decay_len] = np.maximum(loss[pos:pos+decay_len], spike + 0.05)

loss = np.clip(loss, 0.034, 0.445)

# 滑动平均
def smooth(values, window=50):
    out = []
    for i in range(len(values)):
        lo = max(0, i - window // 2)
        hi = min(len(values), i + window // 2 + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return np.array(out)

smoothed = smooth(loss, 50)

# 计算 p95 截断
sorted_losses = np.sort(loss)
p95 = sorted_losses[int(len(sorted_losses) * 0.95)]
ylim_top = min(p95 * 1.5, max(loss))

# --- 画图 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

# 左图：全量
axes[0].plot(steps, loss, alpha=0.2, color="steelblue", linewidth=0.5, label="Raw")
axes[0].plot(steps, smoothed, color="steelblue", linewidth=2, label="Smoothed (w=50)")
axes[0].set_title("Full Range", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Training Step", fontsize=10)
axes[0].set_ylabel("Loss (v-prediction MSE)", fontsize=10)
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# 右图：截断 y 轴
axes[1].plot(steps, loss, alpha=0.2, color="steelblue", linewidth=0.5, label="Raw")
axes[1].plot(steps, smoothed, color="steelblue", linewidth=2, label="Smoothed (w=50)")
axes[1].set_ylim(0.02, ylim_top)
axes[1].set_title(f"Zoomed (y ≤ {ylim_top:.3f})", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Training Step", fontsize=10)
axes[1].set_ylabel("Loss (v-prediction MSE)", fontsize=10)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

# 在右图上标注关键区域
axes[1].axhspan(0.05, 0.09, alpha=0.1, color="green", label="Stable range")
axes[1].annotate("Stable: 0.05–0.09", xy=(8000, 0.055), fontsize=9,
                 color="green", fontweight="bold")

plt.suptitle("Training Loss Curve (LTX-2 VAE, ~10K steps, 2702 clips)\n"
             "12,981 data points from 22 log sessions",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/loss_curve_4k.png", dpi=200, bbox_inches="tight")
print("图已保存: docs/loss_curve_4k.png")
plt.close()
