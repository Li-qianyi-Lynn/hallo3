"""
从 talkvid_non_english.json 中按语言比例抽取 200 条，
用 ffmpeg 从 TalkVid 原始 scene 视频中切出 clip 和音频。

关键：clip 的 start-time/end-time 是相对原始 YouTube 视频的绝对时间，
      scene 文件是已切好的片段。需要从 txt 文件读取 scene 起始时间，
      计算场景内偏移再切。

用法:
  python scripts/make_multilingual_eval.py
"""
import json
import os
import re
import random
import subprocess

random.seed(42)

TALKVID_ROOT = "/Volumes/T7/TalkVid"
OUTPUT_DIR = "data/multilingual_eval"
NON_EN_JSON = "splits/talkvid_non_english.json"

LANG_QUOTA = {
    "Chinese": 80,
    "Spanish": 40,
    "Hindi": 30,
    "French": 15,
    "Portuguese": 15,
    "Arabic": 10,
    "Other": 10,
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


def parse_clip_id(clip_id):
    """Parse clip ID to YouTube ID and scene number."""
    rest = clip_id.replace("videovideo", "", 1)
    parts = rest.split("-scene")
    yt_id = parts[0]
    scene_num = parts[1] if len(parts) > 1 else None
    return yt_id, scene_num


def parse_scene_start_times(txt_path):
    """Parse the scene info txt file to get scene start times (in seconds).

    Format: 'scene 33 infos: start_time 3:0, end_time 3:10'
    Returns dict: {scene_num_str: start_time_seconds}
    """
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


def find_scene_files(yt_id, scene_num, yt_to_range):
    """Find the scene video, audio, and txt files on T7."""
    rdir = yt_to_range.get(yt_id)
    if not rdir:
        return None, None, None
    yt_dir = os.path.join(TALKVID_ROOT, rdir, yt_id)
    video = os.path.join(yt_dir, f"video{yt_id}_scene{scene_num}.mp4")
    audio = os.path.join(yt_dir, f"video{yt_id}_scene{scene_num}.m4a")
    txt = os.path.join(yt_dir, f"0000_video{yt_id}.txt")
    if os.path.exists(video) and os.path.exists(audio):
        return video, audio, txt
    return None, None, None


def cut_clip(scene_video, scene_audio, local_start, duration, out_video, out_audio):
    """Use ffmpeg to cut video clip and audio clip using scene-local times."""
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


def extract_first_frame(video_file, out_image):
    """Extract the first frame from a video."""
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_file,
        "-vframes", "1", "-q:v", "2",
        out_image,
    ], check=True)


def main():
    with open(NON_EN_JSON) as f:
        data = json.load(f)

    print("Building YouTube ID index...")
    yt_to_range = build_yt_index(TALKVID_ROOT)
    print(f"  Indexed {len(yt_to_range)} YouTube IDs")

    # Group by language
    by_lang = {}
    for d in data:
        lang = d["info"].get("Language", "Unknown")
        by_lang.setdefault(lang, []).append(d)

    # Select clips: iterate by quality, skip if files missing
    selected = []
    for lang, quota in LANG_QUOTA.items():
        pool = by_lang.get(lang, [])
        pool.sort(key=lambda x: x.get("dover_scores", 0), reverse=True)
        count = 0
        for d in pool:
            if count >= quota:
                break
            yt_id, scene_num = parse_clip_id(d["id"])
            video, audio, txt = find_scene_files(yt_id, scene_num, yt_to_range)
            if video and audio:
                selected.append(d)
                count += 1
        print(f"  {lang}: {count} / {quota}")

    random.shuffle(selected)
    print(f"Total selected: {len(selected)}")

    # Create output dirs
    vid_dir = os.path.join(OUTPUT_DIR, "videos")
    aud_dir = os.path.join(OUTPUT_DIR, "audios")
    img_dir = os.path.join(OUTPUT_DIR, "first_frames")
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(aud_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    # Cache for scene start times per YouTube ID
    scene_start_cache = {}

    # Cut clips
    success, failed = 0, 0
    kept = []
    for i, d in enumerate(selected):
        clip_id = d["id"]
        yt_id, scene_num = parse_clip_id(clip_id)
        scene_video, scene_audio, txt_path = find_scene_files(yt_id, scene_num, yt_to_range)

        out_video = os.path.join(vid_dir, f"{clip_id}.mp4")
        out_audio = os.path.join(aud_dir, f"{clip_id}.m4a")
        out_image = os.path.join(img_dir, f"{clip_id}.jpg")

        # Skip if already done
        if os.path.exists(out_video) and os.path.exists(out_audio) and os.path.exists(out_image):
            # Verify video is not empty
            if os.path.getsize(out_video) > 1000:
                print(f"  [{i+1}/{len(selected)}] EXISTS {clip_id}")
                success += 1
                kept.append(d)
                continue
            else:
                # Remove bad files and redo
                for f in [out_video, out_audio, out_image]:
                    if os.path.exists(f):
                        os.remove(f)

        # Get scene start time from txt
        if yt_id not in scene_start_cache:
            scene_start_cache[yt_id] = parse_scene_start_times(txt_path) if txt_path else {}
        scene_starts = scene_start_cache[yt_id]

        scene_start_abs = scene_starts.get(scene_num)
        if scene_start_abs is None:
            print(f"  [{i+1}/{len(selected)}] SKIP {clip_id}: scene {scene_num} not in txt")
            failed += 1
            continue

        # Calculate local offset within the scene file
        clip_start_abs = d["start-time"]
        clip_end_abs = d["end-time"]
        local_start = clip_start_abs - scene_start_abs
        duration = clip_end_abs - clip_start_abs

        if local_start < 0:
            print(f"  [{i+1}/{len(selected)}] SKIP {clip_id}: negative offset {local_start:.2f}")
            failed += 1
            continue

        try:
            cut_clip(scene_video, scene_audio, local_start, duration, out_video, out_audio)
            extract_first_frame(out_video, out_image)
            lang = d["info"].get("Language", "?")
            print(f"  [{i+1}/{len(selected)}] OK {clip_id} ({lang})")
            success += 1
            kept.append(d)
        except subprocess.CalledProcessError as e:
            print(f"  [{i+1}/{len(selected)}] FAIL {clip_id}: {e}")
            for f in [out_video, out_audio, out_image]:
                if os.path.exists(f):
                    os.remove(f)
            failed += 1

    print(f"\nDone: {success} OK, {failed} failed")

    # Save metadata
    with open("splits/talkvid_multilingual_eval.json", "w") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)
    print(f"Saved splits/talkvid_multilingual_eval.json ({len(kept)} clips)")

    # Generate inference input file
    os.makedirs("my_inference", exist_ok=True)
    lines = []
    for d in kept:
        clip_id = d["id"]
        caption = d.get("description", "A person talking.")
        caption = caption.split(".")[0].replace("\n", " ").replace("@@", " ")
        image = os.path.join(img_dir, f"{clip_id}.jpg")
        audio = os.path.join(aud_dir, f"{clip_id}.m4a")
        lines.append(f"{caption}@@{image}@@{audio}")

    with open("my_inference/input_multilingual_200.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved my_inference/input_multilingual_200.txt ({len(lines)} lines)")


if __name__ == "__main__":
    main()
