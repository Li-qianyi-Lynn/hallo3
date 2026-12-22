#!/usr/bin/env python3
"""
画 SyncNet 评估对比图，展示 LTX-2 VAE 编码器失败 + 各实验组对比。
数据来源：docs/progress/2026-10-09_syncnet_val5_gt_vs_gen.md
         docs/latest_debug/2026-11-06_g1_regr_init_500step_syncnet.md
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --- 数据 ---
labels = [
    "B0\nGround Truth",
    "B1\nOriginal Hallo3",
    "G4 LTX-2 VAE\n7000 steps",
    "G4 LTX-2 VAE\n9800 steps",
]
confidence = [7.12, 6.33, 1.04, 0.749]
min_dist =   [7.55, 9.29, 13.65, 14.05]

colors_conf = ["#2ecc71", "#3498db", "#e74c3c", "#c0392b"]
colors_dist = ["#2ecc71", "#3498db", "#e74c3c", "#c0392b"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# --- 左图：Confidence (越高越好) ---
ax = axes[0]
bars = ax.bar(labels, confidence, color=colors_conf, edgecolor="white", linewidth=1.2, width=0.6)
for bar, val in zip(bars, confidence):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
            f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

# 及格线
ax.axhline(y=3, color="gray", linestyle="--", linewidth=1, alpha=0.7)
ax.text(3.35, 3.15, "Sync threshold ≈ 3", fontsize=8.5, color="gray", ha="right")

ax.set_ylabel("SyncNet Confidence ↑", fontsize=11)
ax.set_title("Lip-Sync Confidence (higher = better)", fontsize=13, fontweight="bold")
ax.set_ylim(0, 9)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(axis="x", labelsize=9)

# --- 右图：Min Distance (越低越好) ---
ax = axes[1]
bars = ax.bar(labels, min_dist, color=colors_dist, edgecolor="white", linewidth=1.2, width=0.6)
for bar, val in zip(bars, min_dist):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_ylabel("SyncNet Min Distance ↓", fontsize=11)
ax.set_title("Lip-Sync Distance (lower = better)", fontsize=13, fontweight="bold")
ax.set_ylim(0, 17)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(axis="x", labelsize=9)

plt.suptitle("SyncNet Evaluation on val5 (5 clips)\n"
             "LTX-2 Audio VAE fails to drive lip-sync regardless of training steps",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/syncnet_comparison_val5.png", dpi=200, bbox_inches="tight")
print("图已保存: docs/syncnet_comparison_val5.png")
plt.close()
