# 训练后必做 Checklist

> 每次训练跑完（或中断）后，按此列表逐项检查。

---

## 1. 备份训练日志

scratch 会被定期清理，日志丢了就再也画不出 loss 曲线。

```bash
# 在集群上，训练结束后立即执行
mkdir -p ~/hallo3/logs

# 4K 训练日志
cp /scratch/li_qiany_neu/train_output_4k/<run_name>/*.log ~/hallo3/logs/

# G1 训练日志
cp /scratch/li_qiany_neu/train_output_g1/<run_name>/*.log ~/hallo3/logs/

# 如果日志在 slurm output 里
cp /scratch/li_qiany_neu/hallo3_logs/*.log ~/hallo3/logs/
```

## 2. 立即画 loss 曲线并保存图片

```bash
cd ~/hallo3
python scripts/plot_loss.py --log_dir ~/hallo3/logs --log_prefix train_4k --out logs/loss_curve_4k.png
python scripts/plot_loss.py --log_dir ~/hallo3/logs --log_prefix train_g1 --out logs/loss_curve_g1.png
```

## 3. 记录 checkpoint 信息

在训练日志或进度文档里记下：

- [ ] 最终步数
- [ ] checkpoint 保存路径
- [ ] 训练用的 config yaml 路径
- [ ] 训练数据 JSON 路径
- [ ] 有无异常中断 / skip

## 4. 确认 wandb 同步

```bash
ls /scratch/li_qiany_neu/hallo3_logs/wandb/
# 确认最新 run 目录存在且有数据
```

## 5. 推理 + SyncNet 快速验证

训练完后尽快跑 val5 验证，不要等：

```bash
# 推理 val5
# SyncNet 打分
# 记录 conf / min_dist / offset 到进度文档
```

---

## 教训

2026-12：`/scratch/li_qiany_neu/hallo3_logs/` 下 22 个 log 文件（12,981 个 loss 数据点）被 scratch 清理，loss 曲线无法重新生成。
