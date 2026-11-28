"""Run the MiRA video model over every video in data/raw_video and write the CSVs
that the dashboard reads. Mirrors scripts/batch_infer.py (audio).

Folder layout decides the topic and language tags:
    data/raw_video/education/hindi/clip1.mp4   -> topic = "education", language = "hindi"
    data/raw_video/election/clip2.mp4          -> topic = "election",  language = "unknown"

Usage (from the project root, on a GPU machine such as Colab):
    python -m scripts.batch_infer_video
    python -m scripts.batch_infer_video --resume
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (CORE_LABELS, RAW_VIDEO_DIR, VIDEO_CHUNKS_CSV, VIDEO_EXTENSIONS,
                        VIDEO_PREDICTIONS_CSV, VIDEO_WEIGHTS_PATH)
from src.video_model import VideoEmotionPredictor


def find_clips(video_dir: Path):
    for p in sorted(video_dir.rglob("*")):
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            parts = p.relative_to(video_dir).parts
            topic = parts[0] if len(parts) > 1 else "unlabelled"
            language = parts[1].lower() if len(parts) > 2 else "unknown"
            yield p, topic, language


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, default=RAW_VIDEO_DIR)
    ap.add_argument("--weights", type=Path, default=VIDEO_WEIGHTS_PATH)
    ap.add_argument("--out", type=Path, default=VIDEO_PREDICTIONS_CSV)
    ap.add_argument("--chunks-out", type=Path, default=VIDEO_CHUNKS_CSV)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="windows per forward pass (MiRA uses batch statistics: keep this fixed)")
    ap.add_argument("--no-flashlite", action="store_true", help="use exact-mode MiRA instead of FlashLite")
    ap.add_argument("--stats-mode", default="batch_ema", choices=["batch_ema", "batch", "instance"])
    ap.add_argument("--resume", action="store_true", help="skip clips already in the output CSV")
    args = ap.parse_args()

    clips = list(find_clips(args.video_dir))
    if not clips:
        sys.exit(f"No video found under {args.video_dir}. Put clips in data/raw_video/<topic>/")
    if not args.weights.exists():
        sys.exit(f"Weights not found: {args.weights}")

    clip_rows, chunk_rows, done = [], [], set()
    if args.resume and args.out.exists():
        old, old_chunks = pd.read_csv(args.out), pd.read_csv(args.chunks_out)
        clip_rows, chunk_rows = old.to_dict("records"), old_chunks.to_dict("records")
        done = set(old["path"])

    print(f"Loading model... ({len(clips)} videos found)")
    predictor = VideoEmotionPredictor(args.weights, batch_size=args.batch_size,
                                      use_flashlite=not args.no_flashlite, stats_mode=args.stats_mode)
    print(f"Device: {predictor.device}")

    failed, t0 = [], time.time()
    for n, (path, topic, language) in enumerate(clips, 1):
        rel = path.relative_to(args.video_dir).as_posix()
        if rel in done:
            continue
        try:
            print(f"[{n}/{len(clips)}] {rel}")
            res = predictor.predict_file(path, verbose=True)
        except Exception as e:                       # unreadable / corrupt file
            failed.append((rel, str(e)[:120]))
            print(f"[{n}/{len(clips)}] FAILED {rel}: {e}")
            continue

        label, conf = res.top()
        row = {
            "path": rel, "filename": path.name, "topic": topic, "language": language,
            "duration_sec": round(res.duration, 2), "n_chunks": len(res.starts),
            "face_share": round(float((~res.no_face).mean()), 3),
            "predicted_emotion": label, "confidence": round(conf, 4),
        }
        row.update({f"p_{l}": round(float(p), 5) for l, p in zip(CORE_LABELS, res.probs)})
        clip_rows.append(row)

        for k, (s, e) in enumerate(zip(res.starts, res.ends)):
            crow = {"path": rel, "chunk": k, "start_sec": round(s, 2), "end_sec": round(e, 2),
                    "no_face": bool(res.no_face[k])}
            crow.update({f"p_{l}": round(float(p), 5) for l, p in zip(CORE_LABELS, res.chunk_probs[k])})
            chunk_rows.append(crow)

        print(f"[{n}/{len(clips)}] {rel:50s} {label:10s} {conf:.2f}  faces {row['face_share']:.0%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clip_rows).to_csv(args.out, index=False)
    pd.DataFrame(chunk_rows).to_csv(args.chunks_out, index=False)
    print(f"\nDone in {time.time() - t0:.0f}s -> {args.out}  ({len(clip_rows)} clips, {len(failed)} failed)")
    for rel, err in failed:
        print("  failed:", rel, "-", err)


if __name__ == "__main__":
    main()