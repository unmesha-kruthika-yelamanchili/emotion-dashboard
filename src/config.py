"""Central settings. Everything here must match the Colab fine-tuning notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- paths -----------------------------------------------------------------
WEIGHTS_PATH = ROOT / "weights" / "indicw2v_emotion_v3_last.pt"
RAW_AUDIO_DIR = ROOT / "data" / "raw_audio"                # data/raw_audio/<topic>/<clip>.wav
PREDICTIONS_CSV = ROOT / "data" / "predictions.csv"        # one row per clip
CHUNKS_CSV = ROOT / "data" / "chunk_predictions.csv"       # one row per 4 s window

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}

# ---- audio (same as training) ---------------------------------------------
SAMPLE_RATE = 16_000
CHUNK_SEC = 4.0           # training used 4 s crops, so long clips are scored in 4 s windows
MIN_CHUNK_SEC = 1.0       # a leftover tail shorter than this is dropped
MAX_CHUNKS_PER_CLIP = 30  # safety cap (= 2 minutes per clip)
SILENCE_RMS = 0.003       # windows quieter than this are ignored when averaging

# ---- labels ----------------------------------------------------------------
# EXACT order of `label2id` printed in the notebook (it came from value_counts()).
# If this order is wrong, every prediction is silently mislabelled.
LABELS = [
    "anger", "sadness", "surprise", "fear", "happiness", "disgust", "neutral",  # ids 0-6: core
    "calm", "serious", "excited", "formal",                                      # ids 7-10: rare
]
NUM_LABELS = len(LABELS)
CORE_LABELS = LABELS[:7]  # the 4 rare classes had only 18-35 training clips each

# Languages that were in the fine-tuning data (from DATASET_LANG in the notebook).
# Results for any other language are zero-shot transfer and should be read with care.
TRAINED_LANGUAGES = {"bengali", "malayalam", "marathi", "kannada", "telugu"}

# ---- dashboard colours -----------------------------------------------------
EMOTION_COLORS = {
    "anger": "#D1495B", "sadness": "#3E6FB0", "surprise": "#EDAE49",
    "fear": "#7B5EA7", "happiness": "#4CAF7A", "disgust": "#8A9A5B",
    "neutral": "#9AA5B1", "calm": "#6CC4C4", "serious": "#5B6770",
    "excited": "#F28C38", "formal": "#B0B7C3",
}

# =============================================================================
# VIDEO  (MiRA = VideoMAE ViT-B/16 + frame-marginal attention, fine-tuned on FERV39k)
# =============================================================================
RAW_VIDEO_DIR = ROOT / "data" / "raw_video"                    # raw_video/<topic>/<language>/clip.mp4
VIDEO_PREDICTIONS_CSV = ROOT / "data" / "video_predictions.csv"
VIDEO_CHUNKS_CSV = ROOT / "data" / "video_chunk_predictions.csv"
VIDEO_WEIGHTS_PATH = ROOT / "weights" / "mira_ferv39k_vitb_slim.pt"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

# Model input (read from the checkpoint: patch_embed 3x2x16x16, c_buf of length 8)
INPUT_SIZE = 224
N_FRAMES = 16             # frames per window fed to the model
TUBELET_SIZE = 2

# Windowing: 16 frames sampled at 8 fps = 2 s windows, a new window every 0.5 s.
# ASSUMPTION: the authors' FERV39k loader (my_datasets.py) was not checked; if their
# clips were sampled at a different rate, change SAMPLE_FPS and compare results.
SAMPLE_FPS = 8.0
VIDEO_HOP_SEC = 1.0       # 0.5 = finer change timing but 2x slower; use 1.0 on CPU

FACE_MODEL_PATH = ROOT / "weights" / "face_detection_yunet_2023mar.onnx"   # optional, better than Haar
FACE_MARGIN = 1.5         # crop box = face size x this (keeps the whole head)
MIN_FACE_FRAC = 0.5       # a window needs a face in >= this share of its frames

IMAGENET_MEAN = (0.485, 0.456, 0.406)   # run_class_finetuning.py default (imagenet_default_mean_and_std=True)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Class order of the FERV39k / DFEW checkpoints, from the MiRA repo's emotion_labels.py:
#   0 Disgust, 1 Sad, 2 Neutral, 3 Surprise, 4 Angry, 5 Happy, 6 Fear
VIDEO_LABELS_CKPT = ["disgust", "sadness", "neutral", "surprise", "anger", "happiness", "fear"]
# index list that reorders checkpoint outputs into CORE_LABELS order (= [4, 1, 3, 6, 5, 0, 2])
VIDEO_TO_CORE = [VIDEO_LABELS_CKPT.index(l) for l in CORE_LABELS]