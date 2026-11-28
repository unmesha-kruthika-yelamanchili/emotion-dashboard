"""Run the AUDIO emotion model on the soundtrack of every video in data/raw_video and write the
same CSVs the dashboard's Audio tab reads (data/predictions.csv + data/chunk_predictions.csv).

This replaces the earlier results made from the separate audio clips. Because the audio now comes
from the same files as the video predictions, the "Audio + Video" tab can match every clip.

Folder layout decides the topic and language tags (same as the video script):
    data/raw_video/education/hindi/clip1.mp4   -> topic = "education", language = "hindi"

Usage (from the project root; needs ffmpeg installed):
    python -m scripts.batch_infer_audio_from_video
    python -m scripts.batch_infer_audio_from_video --resume    # only if a previous run of THIS script stopped midway

If data/predictions.csv already exists (the old 100-clip results), it is first copied to
data/predictions_old_audio_clips.csv (and the chunk file likewise) so nothing is lost.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (CHUNKS_CSV, LABELS, PREDICTIONS_CSV, RAW_VIDEO_DIR, VIDEO_EXTENSIONS,
                        WEIGHTS_PATH)
from src.model import EmotionPredictor


def find_clips(video_dir: Path):
    for p in sorted(video_dir.rglob("*")):
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            parts = p.relative_to(video_dir).parts
            topic = parts[0] if len(parts) > 1 else "unlabelled"
            language = parts[1].lower() if len(parts) > 2 else "unknown"
            yield p, topic, language


def extract_wav(ffmpeg: str, video: Path, wav: Path) -> bool:
    """Write the video's audio track as 16 kHz mono wav. False if it has no usable audio."""
    r = subprocess.run([ffmpeg, "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
                       capture_output=True)
    return r.returncode == 0 and wav.exists() and wav.stat().st_size > 1000


def backup(path: Path):
    if path.exists():
        dest = path.with_name(path.stem + "_old_audio_clips.csv")
        if not dest.exists():                       # never overwrite the first backup
            shutil.copy2(path, dest)
            print(f"Backed up {path.name} -> {dest.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, default=RAW_VIDEO_DIR)
    ap.add_argument("--weights", type=Path, default=WEIGHTS_PATH)
    ap.add_argument("--out", type=Path, default=PREDICTIONS_CSV)
    ap.add_argument("--chunks-out", type=Path, default=CHUNKS_CSV)
    ap.add_argument("--resume", action="store_true", help="skip videos already in the output CSV")
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg not found. Install it and open a new terminal (see: ffmpeg -version).")
    clips = list(find_clips(args.video_dir))
    if not clips:
        sys.exit(f"No video found under {args.video_dir}. Put clips in data/raw_video/<topic>/<language>/")
    if not args.weights.exists():
        sys.exit(f"Weights not found: {args.weights}")

    clip_rows, chunk_rows, done = [], [], set()
    if args.resume and args.out.exists():
        old, old_chunks = pd.read_csv(args.out), pd.read_csv(args.chunks_out)
        clip_rows, chunk_rows = old.to_dict("records"), old_chunks.to_dict("records")
        done = set(old["path"])
    else:
        backup(args.out)
        backup(args.chunks_out)

    print(f"Loading audio model... ({len(clips)} videos found)")
    predictor = EmotionPredictor(args.weights)
    print(f"Device: {predictor.device}")

    failed, t0 = [], time.time()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        for n, (path, topic, language) in enumerate(clips, 1):
            rel = path.relative_to(args.video_dir).as_posix()
            if rel in done:
                continue
            try:
                if not extract_wav(ffmpeg, path, wav):
                    raise ValueError("no audio track")
                res = predictor.predict_file(wav)
            except Exception as e:
                failed.append((rel, str(e)[:120]))
                print(f"[{n}/{len(clips)}] FAILED {rel}: {e}")
                continue
            finally:
                if wav.exists():
                    wav.unlink()

            label, conf = res.top(core_only=False)
            row = {
                "path": rel, "filename": path.name, "topic": topic, "language": language,
                "duration_sec": round(res.duration, 2), "n_chunks": len(res.starts),
                "predicted_emotion": label, "confidence": round(conf, 4),
            }
            row.update({f"p_{l}": round(float(p), 5) for l, p in zip(LABELS, res.probs)})
            clip_rows.append(row)

            for k, (s, e) in enumerate(zip(res.starts, res.ends)):
                crow = {"path": rel, "chunk": k, "start_sec": round(s, 2), "end_sec": round(e, 2),
                        "silent": bool(res.silent[k])}
                crow.update({f"p_{l}": round(float(p), 5) for l, p in zip(LABELS, res.chunk_probs[k])})
                chunk_rows.append(crow)

            print(f"[{n}/{len(clips)}] {rel:50s} {label:10s} {conf:.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clip_rows).to_csv(args.out, index=False)
    pd.DataFrame(chunk_rows).to_csv(args.chunks_out, index=False)
    print(f"\nDone in {time.time() - t0:.0f}s -> {args.out}  ({len(clip_rows)} videos, {len(failed)} failed)")
    for rel, err in failed:
        print("  failed:", rel, "-", err)


if __name__ == "__main__":
    main()