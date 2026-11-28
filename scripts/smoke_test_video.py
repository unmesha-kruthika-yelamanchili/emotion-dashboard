"""Run this FIRST on the GPU machine. It checks three things:
  1. the checkpoint loads into the MiRA model with strict=True (all 174 tensors match)
  2. the output has 7 probabilities that sum to 1
  3. how much one window's prediction changes with the other windows in its batch
     (MiRA uses batch statistics) - tells you whether batch_size matters for your data.

    python -m scripts.smoke_test_video
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CORE_LABELS, VIDEO_WEIGHTS_PATH
from src.video_model import VideoEmotionPredictor

pred = VideoEmotionPredictor(VIDEO_WEIGHTS_PATH, batch_size=8)
print("device:", pred.device, "| loaded OK (strict=True)")

rng = np.random.default_rng(0)
mk = lambda: rng.integers(0, 255, (16, 224, 224, 3), dtype=np.uint8)
a, others = mk(), [mk() for _ in range(7)]

p_alone = pred.score_windows([a])[0]
p_batch = pred.score_windows([a] + others)[0]
print("sum of probs:", float(p_alone.sum()), "| n classes:", len(p_alone), "(expect 7)")
print("window alone  :", dict(zip(CORE_LABELS, np.round(p_alone, 3))))
print("window in batch:", dict(zip(CORE_LABELS, np.round(p_batch, 3))))
print("max abs difference:", float(np.abs(p_alone - p_batch).max()))
print("-> if this difference is small (<0.05) batch_size does not matter much; "
      "if it is large, keep batch_size fixed or use --stats-mode instance and compare.")
