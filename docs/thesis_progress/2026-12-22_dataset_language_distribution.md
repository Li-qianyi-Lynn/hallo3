# 2026-12-22：数据集语言分布

## 总览

| 数据集 | 条数 | 语言 |
|--------|------|------|
| Training | 2700 | 全英语 |
| Val | 291 | 全英语 |
| Eval | 350 | 全英语 |
| Multilingual Eval | 195 | 多语种 |

## Training（2700 条）

- 来源：`splits/talkvid_en_8k_quality.json`（8166 条）中排除 val+eval 后，从 T7 实际存在的 4255 条中随机抽取
- 语言：**全英语**
- JSON：`data/talkvid_train_2700.json`

## Val（291 条）

- 来源：`splits/talkvid_val.json`
- 语言：**全英语**

## Eval（350 条）

- 来源：`splits/talkvid_eval.json`
- 语言：**全英语**

## Multilingual Eval（195 条）

- 来源：`splits/talkvid_multilingual_eval.json`，从 `splits/talkvid_non_english.json`（26,097 条）按语言配额、dover_scores 排序抽取
- JSON：`splits/talkvid_multilingual_eval.json`
- 数据目录：`/scratch/li_qiany_neu/multilingual_eval/`

| 语言 | 条数 | 占比 |
|------|------|------|
| Chinese | 80 | 41% |
| Spanish | 40 | 21% |
| Hindi | 30 | 15% |
| French | 15 | 8% |
| Portuguese | 15 | 8% |
| Arabic | 10 | 5% |
| Other | 5 | 3% |

## 说明

- 训练数据全英语，多语种泛化能力通过 Omnilingual wav2vec2 encoder 实现（G1 实验方案）
- 多语种评估的 SyncNet baseline 上限约 conf=5.2（低于英语 conf=7.0），因为 SyncNet 本身在英语数据上训练，对非英语口型存在 bias
