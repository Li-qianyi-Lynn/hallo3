#!/bin/bash
# 从 T7 硬盘只拷贝训练集 2700 条的 videos + audios 到临时目录，再 rsync 到集群
#
# 用法:
#   bash scripts/copy_train_2700.sh
#   # 拷贝完后 rsync 到集群:
#   rsync -avP /Volumes/T7/train_2700_subset/ li_qiany_neu@aicr:/scratch/li_qiany_neu/talkvid_8k/

set -e

SRC="/Volumes/T7/TalkVid_8k_clips"
DST="/Volumes/T7/train_2700_subset"
JSON="data/talkvid_train_2700.json"

mkdir -p "$DST/videos" "$DST/audios"

# 从 JSON 提取 stem 列表
STEMS=$(python3 -c "
import json
d = json.load(open('$JSON'))
for e in d:
    print(e['video_path'].rsplit('/',1)[-1].replace('.mp4',''))
")

TOTAL=0
FOUND=0
MISSING=0

while IFS= read -r stem; do
    TOTAL=$((TOTAL + 1))

    # video
    if [ -f "$SRC/videos/${stem}.mp4" ]; then
        cp "$SRC/videos/${stem}.mp4" "$DST/videos/"
    else
        echo "MISSING video: ${stem}.mp4"
        MISSING=$((MISSING + 1))
        continue
    fi

    # audio
    if [ -f "$SRC/audios/${stem}.m4a" ]; then
        cp "$SRC/audios/${stem}.m4a" "$DST/audios/"
    elif [ -f "$SRC/audios/${stem}.wav" ]; then
        cp "$SRC/audios/${stem}.wav" "$DST/audios/"
    else
        echo "MISSING audio: ${stem}"
    fi

    FOUND=$((FOUND + 1))
done <<< "$STEMS"

echo ""
echo "=== Done ==="
echo "Total: $TOTAL, Copied: $FOUND, Missing video: $MISSING"
echo "Output: $DST"
echo ""
echo "Next step - rsync to cluster:"
echo "  rsync -avP $DST/ li_qiany_neu@aicr:/scratch/li_qiany_neu/talkvid_8k/"
