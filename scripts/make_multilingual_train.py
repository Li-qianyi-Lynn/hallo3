"""
从 talkvid_non_english.json 中按语言配额抽取 2700 条训练数据，
用 ffmpeg 从 TalkVid 原始 scene 视频中切出 clip 和音频。

语言配额:
  Chinese: 840, Spanish: 700, Hindi: 925,
  Portuguese: 155, French: 57, Arabic: 23
  总计: 2700

用法:
  python scripts/make_multilingual_train.py
"""
import json
import os
import re
import random
import subprocess

random.seed(42)

TALKVID_ROOT = "/Volumes/T7/TalkVid"
OUTPUT_DIR = "/Volumes/T7/multilingual_train_2700"
NON_EN_JSON = "splits/talkvid_non_english.json"
EVAL_JSON = "splits/talkvid_multilingual_eval.json"

LANG_QUOTA = {
    "Chinese": 853,
    "Spanish": 700,
    "Hindi": 925,
    "Portuguese": 155,
    "French": 57,
    "Arabic": 23,
}


def build_yt_index(talkvid_root):
    """Build YouTube ID -> range directory index."""
    yt_to_range = {}
    for rdir in os.listdir(talkvid_root):
        full = os.path.join(talkvid_root, rdir)
        if not os.path.isdir(full) or rdir.endswith("_av1"):
            continue
        for yt_id in os.listdir(full):
            if os.path.isdir(os.path.join(full, yt_id)):
                yt_to_range[yt_id] = rdir
    return yt_to_range


def resolve_yt_id(raw_yt_id, yt_to_range):
    """Resolve raw yt_id (from clip ID) to the directory name in TalkVid.

    Handles person ID prefix (e.g. '4033_g4vueWZBpIk') and
    leading underscore IDs (e.g. '_mHBHpVue6w0').
    """
    if raw_yt_id in yt_to_range:
        return raw_yt_id
    m = re.match(r"^\d+_(.+)$", raw_yt_id)
    if m and m.group(1) in yt_to_range:
        return m.group(1)
    if "_" + raw_yt_id in yt_to_range:
        return "_" + raw_yt_id
    return None


def parse_clip_id(clip_id):
    """Parse clip ID to raw YouTube ID and scene number."""
    rest = clip_id.replace("videovideo", "", 1)
    parts = rest.split("-scene")
    raw_yt_id = parts[0]
    scene_num = parts[1] if len(parts) > 1 else None
    return raw_yt_id, scene_num


def parse_scene_start_times(txt_path):
    """Parse scene info txt file to get scene start times (in seconds)."""
    scene_starts = {}
    if not os.path.exists(txt_path):
        return scene_starts
    with open(txt_path) as f:
        for line in f:
            m = re.match(r"scene (\d+) infos: start_time (\d+):(\d+)", line)
            if m:
                scene_num = m.group(1)
                minutes = int(m.group(2))
                seconds = int(m.group(3))
                scene_starts[scene_num] = minutes * 60 + seconds
    return scene_starts


def find_scene_files(yt_dir_name, scene_num, yt_to_range):
    """Find the scene video, audio, and txt files on T7."""
    rdir = yt_to_range.get(yt_dir_name)
    if not rdir:
        return None, None, None
    yt_dir = os.path.join(TALKVID_ROOT, rdir, yt_dir_name)
    # TalkVid 文件名中 yt_id 不带前导下划线
    file_yt_id = yt_dir_name.lstrip("_")
    video = os.path.join(yt_dir, f"video{file_yt_id}_scene{scene_num}.mp4")
    audio = os.path.join(yt_dir, f"video{file_yt_id}_scene{scene_num}.m4a")
    txt = os.path.join(yt_dir, f"0000_video{file_yt_id}.txt")
    # 有些文件名带下划线前缀
    if not os.path.exists(video):
        video = os.path.join(yt_dir, f"video_{file_yt_id}_scene{scene_num}.mp4")
    if not os.path.exists(audio):
        audio = os.path.join(yt_dir, f"video_{file_yt_id}_scene{scene_num}.m4a")
    if not os.path.exists(txt):
        txt = os.path.join(yt_dir, f"0000_video_{file_yt_id}.txt")
    if os.path.exists(video) and os.path.exists(audio):
        return video, audio, txt
    return None, None, None


def cut_clip(scene_video, scene_audio, local_start, duration, out_video, out_audio):
    """Use ffmpeg to cut video clip and audio clip."""
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(local_start), "-t", str(duration),
        "-i", scene_video,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-an", out_video,
    ], check=True)

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(local_start), "-t", str(duration),
        "-i", scene_audio,
        "-c:a", "aac", "-b:a", "128k",
        out_audio,
    ], check=True)


def main():
    with open(NON_EN_JSON) as f:
        data = json.load(f)

    # Exclude multilingual eval set
    with open(EVAL_JSON) as f:
        eval_data = json.load(f)
    eval_ids = {item["id"] for item in eval_data}
    data = [d for d in data if d["id"] not in eval_ids]
    print(f"Total non-English (excluding eval): {len(data)}")

    print("Building YouTube ID index...")
    yt_to_range = build_yt_index(TALKVID_ROOT)
    print(f"  Indexed {len(yt_to_range)} YouTube IDs")

    # Group by language
    by_lang = {}
    for d in data:
        lang = d["info"].get("Language", "Other")
        by_lang.setdefault(lang, []).append(d)

    # Select clips: sort by dover_scores, skip if files missing
    selected = []
    for lang, quota in LANG_QUOTA.items():
        pool = by_lang.get(lang, [])
        pool.sort(key=lambda x: x.get("dover_scores", 0), reverse=True)
        count = 0
        for d in pool:
            if count >= quota:
                break
            raw_yt_id, scene_num = parse_clip_id(d["id"])
            yt_dir_name = resolve_yt_id(raw_yt_id, yt_to_range)
            if not yt_dir_name:
                continue
            video, audio, txt = find_scene_files(yt_dir_name, scene_num, yt_to_range)
            if video and audio:
                selected.append(d)
                count += 1
        print(f"  {lang}: {count} / {quota}")

    random.shuffle(selected)
    print(f"Total selected: {len(selected)}")

    # Create output dirs
    vid_dir = os.path.join(OUTPUT_DIR, "videos")
    aud_dir = os.path.join(OUTPUT_DIR, "audios")
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(aud_dir, exist_ok=True)

    # Cache for scene start times per YouTube ID
    scene_start_cache = {}

    # Cut clips
    success, failed = 0, 0
    kept = []
    for i, d in enumerate(selected):
        clip_id = d["id"]
        raw_yt_id, scene_num = parse_clip_id(clip_id)
        yt_dir_name = resolve_yt_id(raw_yt_id, yt_to_range)
        scene_video, scene_audio, txt_path = find_scene_files(yt_dir_name, scene_num, yt_to_range)

        out_video = os.path.join(vid_dir, f"{clip_id}.mp4")
        out_audio = os.path.join(aud_dir, f"{clip_id}.m4a")

        # Skip if already done
        if os.path.exists(out_video) and os.path.exists(out_audio):
            if os.path.getsize(out_video) > 1000:
                if (i + 1) % 500 == 0:
                    print(f"  [{i+1}/{len(selected)}] EXISTS {clip_id}")
                success += 1
                kept.append(d)
                continue

        # Get scene start time from txt
        cache_key = yt_dir_name
        if cache_key not in scene_start_cache:
            scene_start_cache[cache_key] = parse_scene_start_times(txt_path) if txt_path else {}
        scene_starts = scene_start_cache[cache_key]

        scene_start_abs = scene_starts.get(scene_num)
        if scene_start_abs is None:
            if (i + 1) % 500 == 0 or failed < 10:
                print(f"  [{i+1}/{len(selected)}] SKIP {clip_id}: scene {scene_num} not in txt")
            failed += 1
            continue

        # Calculate local offset within the scene file
        clip_start_abs = d["start-time"]
        clip_end_abs = d["end-time"]
        local_start = clip_start_abs - scene_start_abs
        duration = clip_end_abs - clip_start_abs

        if local_start < 0:
            failed += 1
            continue

        try:
            cut_clip(scene_video, scene_audio, local_start, duration, out_video, out_audio)
            lang = d["info"].get("Language", "?")
            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(selected)}] OK {clip_id} ({lang})")
            success += 1
            kept.append(d)
        except subprocess.CalledProcessError as e:
            if failed < 10:
                print(f"  [{i+1}/{len(selected)}] FAIL {clip_id}: {e}")
            for f in [out_video, out_audio]:
                if os.path.exists(f):
                    os.remove(f)
            failed += 1

    print(f"\nDone: {success} OK, {failed} failed")

    # Save metadata
    os.makedirs("splits", exist_ok=True)
    with open("splits/talkvid_multilingual_train_2700.json", "w") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)
    print(f"Saved splits/talkvid_multilingual_train_2700.json ({len(kept)} clips)")

    # Print language distribution
    lang_count = {}
    for d in kept:
        lang = d["info"].get("Language", "Other")
        lang_count[lang] = lang_count.get(lang, 0) + 1
    print("\n最终语言分布:")
    for lang, count in sorted(lang_count.items(), key=lambda x: -x[1]):
        print(f"  {lang}: {count}")


if __name__ == "__main__":
    main()
