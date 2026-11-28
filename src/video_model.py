"""MiRA (VideoMAE ViT-B + frame-marginal attention) emotion predictor for video.

Architecture settings below were read from the checkpoint itself:
  * 12 blocks, dim 768, 12 heads, 7 classes, 16 frames, tubelet 2, 224 px
  * every one of the 12 blocks has a MiRA attention (c_buf present)  -> fmp_num_last_layers=12
  * c_buf values are not uniform -> the EMA was updated in training    -> stats_mode="batch_ema"
Not stored in the checkpoint (taken from the folder name "BASEflash"): FlashLite mode.
Confirm against scripts/finetune/FERV39k/BASE in the MiRA repo.

IMPORTANT: with stats_mode "batch_ema", MiRA computes its frame statistics from the
BATCH MEAN at inference too, so a window's output depends slightly on which other
windows share its batch. Keep batch_size fixed for reproducible results, and run
scripts/smoke_test_video.py to measure how big the effect is.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch

# harmless notices: MiRA re-registers timm model names; sdp_kernel() is deprecated in new PyTorch
warnings.filterwarnings("ignore", message="Overwriting .* in registry")
warnings.filterwarnings("ignore", message=".*sdp_kernel.*")

from .config import (IMAGENET_MEAN, IMAGENET_STD, CORE_LABELS, INPUT_SIZE, N_FRAMES,
                     TUBELET_SIZE, VIDEO_TO_CORE, VIDEO_WEIGHTS_PATH)
from .video_utils import iter_windows

NUM_CLASSES = len(CORE_LABELS)  # 7


def build_model(use_flashlite: bool = True, stats_mode: str = "batch_ema"):
    from .mira import modeling_finetune as mf          # vendored copy of MiRA's modeling_finetune.py
    return mf.vit_base_patch16_224(
        num_classes=NUM_CLASSES, img_size=INPUT_SIZE, all_frames=N_FRAMES, tubelet_size=TUBELET_SIZE,
        fc_drop_rate=0.0, drop_rate=0.0, drop_path_rate=0.0, attn_drop_rate=0.0,
        use_checkpoint=False, use_mean_pooling=True, init_scale=0.001,
        use_st_block=False, add_intra_attention=False,
        add_fmp_attention=True, fmp_num_last_layers=12,
        fmp_no_use_ema=False, fmp_use_residual=False,
        use_fmp_flashlite=use_flashlite, flash_tau=0.17, stats_mode=stats_mode,
    )


@dataclass
class VideoClipResult:
    duration: float
    starts: list
    ends: list
    chunk_probs: np.ndarray    # (n_windows, 7) in CORE_LABELS order
    no_face: np.ndarray        # (n_windows,) bool
    probs: np.ndarray          # (7,) average over windows that had a face

    def top(self):
        i = int(self.probs.argmax())
        return CORE_LABELS[i], float(self.probs[i])


class VideoEmotionPredictor:
    def __init__(self, weights_path=VIDEO_WEIGHTS_PATH, device: str | None = None,
                 batch_size: int = 8, use_flashlite: bool = True, stats_mode: str = "batch_ema"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model = build_model(use_flashlite, stats_mode)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)      # fp16 file -> fp32 model; fail loudly on mismatch
        self.model.float().to(self.device).eval()
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)

    def _to_tensor(self, batch_frames):
        arr = np.stack(batch_frames)                                    # (B, T, H, W, 3) uint8
        x = torch.from_numpy(arr).permute(0, 4, 1, 2, 3).float().div_(255.0)   # (B, 3, T, H, W)
        return ((x - self._mean) / self._std).to(self.device)

    @torch.inference_mode()
    def score_windows(self, batch_frames) -> np.ndarray:
        """Probabilities (B, 7) in CORE_LABELS order for a list of (T,H,W,3) uint8 windows."""
        x = self._to_tensor(batch_frames)
        if self.device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                logits = self.model(x)
        else:
            logits = self.model(x)
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return p[:, VIDEO_TO_CORE]

    def predict_file(self, path, verbose: bool = False) -> VideoClipResult:
        """Score a whole video. With verbose=True, prints a live progress line
        (windows scored + seconds elapsed), useful on a slow CPU."""
        starts, ends, rows, no_face = [], [], [], []
        pending: list[tuple[int, np.ndarray]] = []
        uniform = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES, dtype=np.float32)
        scored, t0 = 0, time.time()

        def flush():
            nonlocal scored
            if not pending:
                return
            p = self.score_windows([f for _, f in pending])
            for (i, _), row in zip(pending, p):
                rows[i] = row
            scored += len(pending)
            pending.clear()
            if verbose:
                print(f"\r  windows scored: {scored}  |  elapsed: {time.time() - t0:.0f}s", end="", flush=True)

        for w in iter_windows(path):                    # streaming: frames are dropped after scoring
            i = len(starts)
            starts.append(w.start)
            ends.append(w.end)
            no_face.append(not w.face_ok)
            rows.append(uniform)                        # placeholder; flagged by no_face
            if w.face_ok:
                pending.append((i, w.frames))
                if len(pending) >= self.batch_size:
                    flush()
        flush()
        if verbose:
            print()                                     # end the progress line

        chunk_probs = np.stack(rows).astype(np.float32)
        nf = np.array(no_face)
        use = ~nf if (~nf).any() else np.ones_like(nf)
        wts = (np.array(ends) - np.array(starts)) * use
        probs = (chunk_probs * wts[:, None]).sum(0) / wts.sum()
        return VideoClipResult(duration=float(ends[-1]), starts=starts, ends=ends,
                               chunk_probs=chunk_probs, no_face=nf, probs=probs)