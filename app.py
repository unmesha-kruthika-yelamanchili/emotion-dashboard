"""Speech + video emotion dashboard (Streamlit). UI only - all model logic lives in src/.

Tabs
  1. Audio dashboard - the ~100 audio clips in data/raw_audio/general/<language>/, scored once with the
                       fine-tuned IndicWav2Vec weights (python -m scripts.batch_infer). The dashboard only
                       READS data/predictions.csv + data/chunk_predictions.csv, so the results are never
                       changed by anything done in the app.
  2. Try it          - upload a VIDEO (its audio is extracted with ffmpeg; audio + video are analysed
                       together, side by side) or an AUDIO file (audio analysis only)

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (AUDIO_EXTENSIONS, CHUNKS_CSV, EMOTION_COLORS, LABELS, PREDICTIONS_CSV,
                        RAW_AUDIO_DIR, TRAINED_LANGUAGES, WEIGHTS_PATH)

# --- optional pieces: the app still runs if the video code / newer config are not in the repo ---
try:
    from src.config import CORE_LABELS
except ImportError:
    CORE_LABELS = [l for l in LABELS if l not in ("calm", "serious", "excited", "formal")]
try:
    from src.config import VIDEO_EXTENSIONS, VIDEO_WEIGHTS_PATH
except ImportError:
    VIDEO_EXTENSIONS, VIDEO_WEIGHTS_PATH = set(), Path("weights/_video_not_available_.pt")
try:
    from src.change_detection import detect_changes
except ImportError:
    detect_changes = None

st.set_page_config(page_title="Emotion Dashboard", page_icon="🎙️", layout="wide")

LOW_CONF = 0.5


# ----------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------
@st.cache_data
def load_csv(path: str, mtime: float) -> pd.DataFrame:      # mtime busts the cache when the file changes
    return pd.read_csv(path)


def read_if_exists(path):
    return load_csv(str(path), path.stat().st_mtime) if path.exists() else None


def add_language_fields(df, star_untrained: bool = True):
    """Older CSVs have no language column. For audio, mark languages absent from fine-tuning with a *."""
    if df is None:
        return None
    df = df.copy()
    if "language" not in df:
        df["language"] = "unknown"
    df["language"] = df["language"].fillna("unknown").astype(str).str.lower()
    if star_untrained:
        df["language_label"] = [l.title() if l in TRAINED_LANGUAGES or l == "unknown" else l.title() + " *"
                                for l in df["language"]]
    else:
        df["language_label"] = df["language"].str.title()
    return df


def rescore(df: pd.DataFrame, labels: list):
    """Recompute the winning emotion from the stored probabilities, restricted to `labels`
    and renormalised (so dropping the 4 rare audio classes keeps confidences comparable)."""
    P = df[[f"p_{l}" for l in labels]].to_numpy(dtype=float)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-9, None)
    out = df.copy()
    out["emotion"] = np.array(labels)[P.argmax(1)]
    out["conf"] = P.max(1)
    return out, pd.DataFrame(P, columns=labels, index=df.index)


def color_map():
    return EMOTION_COLORS


def tidy(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend_title_text="", font=dict(size=13))
    return fig


def timeline_fig(starts, ends, probs: pd.DataFrame, flagged, flag_word="silent", unit="window"):
    """Heatmap: emotion (rows) x time window (columns). `flagged` marks unusable windows."""
    labels_x = [f"{s:.0f}-{e:.0f}s" + (f" ({flag_word})" if q else "")
                for s, e, q in zip(starts, ends, flagged)]
    fig = px.imshow(probs.T.to_numpy(), x=labels_x, y=list(probs.columns), aspect="auto",
                    color_continuous_scale="Blues", zmin=0, zmax=1,
                    labels=dict(x=f"time {unit}", y="", color="prob"))
    return tidy(fig, 300)


def show_changes(starts, P: pd.DataFrame, valid):
    """List the emotion change points found in a clip (uses src/change_detection.py)."""
    if detect_changes is None:
        return
    changes = detect_changes(np.asarray(starts, float), P.to_numpy(), list(P.columns),
                             valid=np.asarray(valid, bool))
    if not changes:
        st.caption("No sustained emotion change detected in this clip.")
        return
    st.markdown("**Emotion changes**")
    for t, a, b in changes:
        st.markdown(f"- at **{t:.0f}s**: {a} → **{b}**")


# ----------------------------------------------------------------------------
# live prediction (models are only imported/loaded when their tab is used)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the fine-tuned audio model...")
def get_predictor():
    from src.model import EmotionPredictor
    return EmotionPredictor(WEIGHTS_PATH)


@st.cache_data(show_spinner="Analysing audio...")
def analyse_upload(file_bytes: bytes):
    return get_predictor().predict_file(io.BytesIO(file_bytes))


@st.cache_resource(show_spinner="Loading the video model (MiRA)...")
def get_video_predictor():
    from src.video_model import VideoEmotionPredictor
    return VideoEmotionPredictor(VIDEO_WEIGHTS_PATH)


# ----------------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------------
audio_raw = add_language_fields(read_if_exists(PREDICTIONS_CSV), star_untrained=False)
audio_chunks = read_if_exists(CHUNKS_CSV)

# The dashboard shows only the saved analysis of the AUDIO clips (python -m scripts.batch_infer).
# Rows made from video soundtracks (.mp4 etc.) are never shown, and nothing in the app writes these files.
_csv_rows = 0 if audio_raw is None else len(audio_raw)
if audio_raw is not None:
    audio_raw = audio_raw[audio_raw["path"].str.lower().str.endswith(tuple(AUDIO_EXTENSIONS))].reset_index(drop=True)
    if audio_chunks is not None:
        audio_chunks = audio_chunks[audio_chunks["path"].isin(audio_raw["path"])]


def sidebar_filters(df, key: str, title: str, star_help: bool = False):
    """Language / confidence filters for one modality. Returns None if there is no data."""
    st.subheader(title)
    if df is None or df.empty:
        st.caption("No predictions yet.")
        return None
    langs = sorted(df["language_label"].unique())
    return dict(
        langs=st.multiselect("Language", langs, default=langs, key=f"{key}_langs"),
        min_conf=st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05, key=f"{key}_conf"),
    )


with st.sidebar:
    st.header("Filters")
    core_only = st.toggle("Core 7 emotions only (audio)", value=True,
                          help="Hides calm / serious / excited / formal, which the audio model saw very few "
                               "examples of in training and predicts unreliably. The video model only has "
                               "the 7 core emotions.")
    audio_filt = sidebar_filters(audio_raw, "audio", "Audio", star_help=True)

    with st.expander("About these predictions"):
        st.markdown(
            "**Audio** - IndicWav2Vec fine-tuned for emotion classification. Trained on **acted, "
            "studio-recorded** emotional speech, mostly Bengali and Malayalam. Long clips are scored in "
            "4-second windows and averaged; silent windows are ignored.\n\n"
            "**Video** - MiRA (VideoMAE ViT-B) fine-tuned on FERV39k. It reads the **face**: the largest "
            "face is cropped, and 2-second windows of 16 frames are scored every second. Windows without "
            "a clear face are ignored."
        )


# ----------------------------------------------------------------------------
# shared dashboard renderer (used by both the audio and the video tab)
# ----------------------------------------------------------------------------
def render_dashboard(kind, preds_raw, chunks_raw, filt, labels, empty_msg, media_dir, media_kind,
                     flag_col, flag_word):
    if preds_raw is None or preds_raw.empty:
        st.info(empty_msg)
        return

    scored, P = rescore(preds_raw, labels)
    keep = (scored["language_label"].isin(filt["langs"]) & (scored["conf"] >= filt["min_conf"]))
    view, P = scored[keep], P[keep]

    if view.empty:
        st.warning("No clips match the current filters.")
        return

    # ---- KPIs
    top_emotion = view["emotion"].value_counts().idxmax()
    cols = st.columns(5 if kind == "video" else 4)
    cols[0].metric("Clips analysed", f"{len(view):,}")
    cols[1].metric(f"{media_kind.title()} analysed", f"{view['duration_sec'].sum() / 60:.1f} min")
    cols[2].metric("Most common emotion", top_emotion.title())
    cols[3].metric("Low-confidence clips", f"{(view['conf'] < LOW_CONF).mean():.0%}",
                   help=f"Share of clips with confidence below {LOW_CONF:.0%}.")
    if kind == "video":
        cols[4].metric("Avg face coverage", f"{view['face_share'].mean():.0%}",
                       help="Share of time windows in which a face was found.")

    group, gname = "language_label", "language"

    # ---- row 1: distribution + by group
    left, right = st.columns(2)
    with left:
        counts = view["emotion"].value_counts().rename_axis("emotion").reset_index(name="clips")
        fig = px.bar(counts, x="clips", y="emotion", color="emotion", orientation="h",
                     color_discrete_map=color_map(), title="Emotion distribution")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
        st.plotly_chart(tidy(fig), width="stretch", key=f"{kind}_dist")
    with right:
        share = view.groupby([group, "emotion"]).size().rename("n").reset_index()
        share["share"] = share["n"] / share.groupby(group)["n"].transform("sum")
        fig = px.bar(share, x=group, y="share", color="emotion", color_discrete_map=color_map(),
                     title=f"Emotion mix by {gname}", category_orders={"emotion": labels})
        fig.update_xaxes(title="")
        fig.update_yaxes(tickformat=".0%", title="")
        st.plotly_chart(tidy(fig), width="stretch", key=f"{kind}_mix")

    # ---- row 2: soft profile + confidence
    left, right = st.columns(2)
    with left:
        prof = P.groupby(view[group]).mean()
        fig = px.imshow(prof, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                        title=f"Average emotion probability by {gname}",
                        labels=dict(x="", y="", color="avg prob"))
        st.plotly_chart(tidy(fig), width="stretch", key=f"{kind}_prof")
    with right:
        fig = px.histogram(view, x="conf", color="emotion", nbins=20, color_discrete_map=color_map(),
                           title="How confident is the model?", category_orders={"emotion": labels})
        fig.update_xaxes(title="confidence", range=[0, 1])
        fig.update_yaxes(title="clips")
        st.plotly_chart(tidy(fig), width="stretch", key=f"{kind}_conf_hist")

    # ---- clip explorer
    st.subheader("Clip explorer")
    cols_show = ["language_label", "filename", "emotion", "conf", "duration_sec"]
    if kind == "video":
        cols_show.append("face_share")
    table = view[cols_show].sort_values("conf", ascending=False)
    cfg = {
        "language_label": st.column_config.TextColumn("language"),
        "conf": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        "duration_sec": st.column_config.NumberColumn("seconds", format="%.1f"),
    }
    if kind == "video":
        cfg["face_share"] = st.column_config.ProgressColumn("face coverage", min_value=0.0, max_value=1.0,
                                                            format="%.2f")
    st.dataframe(table, hide_index=True, width="stretch", height=260, column_config=cfg)
    st.download_button("Download filtered results (CSV)", view.to_csv(index=False).encode(),
                       file_name=f"{kind}_emotion_predictions_filtered.csv", mime="text/csv",
                       key=f"{kind}_download",
                       help="Same data can be loaded into Power BI / Tableau / Excel.")

    pick = st.selectbox("Inspect a clip", view["path"].tolist(), key=f"{kind}_pick",
                        format_func=lambda p: f"{view.loc[view['path'] == p, 'language_label'].iat[0]} / {p.split('/')[-1]}")
    row = view[view["path"] == pick].iloc[0]
    a, b = st.columns([1, 2])
    with a:
        st.metric("Predicted emotion", row["emotion"].title(), f"{row['conf']:.0%} confidence", delta_color="off")
        media_file = media_dir / pick
        if media_file.exists():
            (st.audio if media_kind == "audio" else st.video)(str(media_file))
        else:
            st.caption(f"{media_kind.title()} file not found locally - only the predictions are available.")
    with b:
        if chunks_raw is not None:
            ch = chunks_raw[chunks_raw["path"] == pick]
            if not ch.empty:
                _, ch_P = rescore(ch, labels)
                flagged = ch[flag_col].to_numpy(bool)
                st.plotly_chart(timeline_fig(ch["start_sec"], ch["end_sec"], ch_P, flagged, flag_word),
                                width="stretch", key=f"{kind}_timeline")
                if kind == "audio":
                    st.caption("Each column is one 4-second window; darker = higher probability. "
                               "The clip-level result averages the non-silent windows.")
                else:
                    st.caption("Each column is one 2-second window (a new one every second); darker = higher "
                               "probability. Windows marked 'no face' are ignored in the clip-level result.")
                show_changes(ch["start_sec"], ch_P, ~flagged)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
st.title("🎙️🎥 Emotion Dashboard")
st.caption("Emotion predictions from speech (fine-tuned IndicWav2Vec) and facial video (MiRA) "
           "on open-source education and election content.")

tab_audio, tab_try = st.tabs(["Audio dashboard", "Try it: video or audio"])

# ============================ AUDIO DASHBOARD ================================
with tab_audio:
    if _csv_rows and (audio_raw is None or audio_raw.empty):
        _msg = (f"`predictions.csv` has {_csv_rows} rows, but none of them are audio clips (they look like "
                "video files). Re-create the 100-clip results with `python -m scripts.batch_infer` and "
                "upload the new `data/predictions.csv` and `data/chunk_predictions.csv`.")
    else:
        _msg = ("No audio predictions found. Run `python -m scripts.batch_infer` once (it scores "
                "`data/raw_audio/general/<language>/`) and make sure `data/predictions.csv` and "
                "`data/chunk_predictions.csv` are present, then refresh this page.")
    render_dashboard(
        "audio", audio_raw, audio_chunks, audio_filt, CORE_LABELS if core_only else LABELS,
        _msg,
        RAW_AUDIO_DIR, "audio", "silent", "silent")

# ============================ TRY IT (video or audio) =========================
def extract_audio(video_path: str):
    """Pull the audio track out of a video as 16 kHz mono wav. Returns a path, or None if there is no audio.
    Without ffmpeg installed, falls back to letting librosa read the video file directly."""
    import subprocess
    ff = shutil.which("ffmpeg")
    if ff is None:
        return video_path
    out = video_path + ".wav"
    r = subprocess.run([ff, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", out],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1000:
        return None
    return out


@st.cache_data(show_spinner="Analysing the audio and the video in parallel (video can take a while on CPU)...")
def analyse_both(file_bytes: bytes, suffix: str):
    """Run the audio model on the video's soundtrack and the video model on its frames at the same time."""
    from concurrent.futures import ThreadPoolExecutor
    out = {"audio": None, "video": None, "audio_err": None, "video_err": None}

    # load the models here (main thread) so the worker threads only run inference
    a_pred = v_pred = None
    if WEIGHTS_PATH.exists():
        try:
            a_pred = get_predictor()
        except Exception as e:
            out["audio_err"] = str(e)
    else:
        out["audio_err"] = f"audio model weights not found at {WEIGHTS_PATH}"
    if VIDEO_WEIGHTS_PATH.exists():
        try:
            v_pred = get_video_predictor()
        except Exception as e:
            out["video_err"] = str(e)
    else:
        out["video_err"] = f"video model weights not found at {VIDEO_WEIGHTS_PATH}"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(file_bytes)
        tmp = f.name
    wav_holder = []

    def run_audio():
        wav = extract_audio(tmp)
        if wav is None:
            raise ValueError("this video has no audio track")
        wav_holder.append(wav)
        return a_pred.predict_file(wav)

    def run_video():
        return v_pred.predict_file(tmp)

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {}
            if a_pred is not None:
                futs["audio"] = ex.submit(run_audio)
            if v_pred is not None:
                futs["video"] = ex.submit(run_video)
            for key, fut in futs.items():
                try:
                    out[key] = fut.result()
                except Exception as e:
                    out[f"{key}_err"] = str(e)
    finally:
        for p in [tmp] + [w for w in wav_holder if w != tmp]:
            try:
                os.unlink(p)
            except OSError:
                pass
    return out


def show_audio_result(res, key):
    """Metrics, probability chart, timeline and change points for one audio ClipResult."""
    labs = CORE_LABELS if core_only else LABELS
    ap = res.probs[: len(labs)]
    ap = ap / ap.sum()
    best = int(ap.argmax())
    speech = float((~np.asarray(res.silent, bool)).mean())
    m1, m2, m3 = st.columns(3)
    m1.metric("Emotion", labs[best].title())
    m2.metric("Confidence", f"{ap[best]:.0%}")
    m3.metric("Speech share", f"{speech:.0%}", help="Share of 4-second windows that were not silent.")
    if ap[best] < LOW_CONF:
        st.warning("Low audio confidence - this clip may be quite different from the training data.")
    fig = px.bar(pd.DataFrame({"emotion": labs, "probability": ap}), x="probability", y="emotion",
                 color="emotion", orientation="h", color_discrete_map=color_map(),
                 title="Audio: probability per emotion")
    fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
    fig.update_xaxes(range=[0, 1])
    st.plotly_chart(tidy(fig), width="stretch", key=f"{key}_bar")
    if len(res.starts) > 1:
        cp = pd.DataFrame(res.chunk_probs[:, : len(labs)], columns=labs)
        cp = cp / cp.sum(1).to_numpy()[:, None]
        st.plotly_chart(timeline_fig(res.starts, res.ends, cp, res.silent), width="stretch",
                        key=f"{key}_timeline")
        show_changes(res.starts, cp, ~np.asarray(res.silent, bool))


def show_video_result(res, key):
    """Metrics, probability chart, timeline and change points for one VideoClipResult."""
    vp = np.asarray(res.probs, dtype=float)
    vp = vp / vp.sum()
    best = int(vp.argmax())
    face_share = float((~np.asarray(res.no_face, bool)).mean())
    m1, m2, m3 = st.columns(3)
    m1.metric("Emotion", CORE_LABELS[best].title())
    m2.metric("Confidence", f"{vp[best]:.0%}")
    m3.metric("Face coverage", f"{face_share:.0%}", help="Share of windows in which a face was found.")
    if face_share < 0.5:
        st.warning("A face was found in less than half of the windows - the video result may be unreliable.")
    elif vp[best] < LOW_CONF:
        st.warning("Low video confidence - this clip may be quite different from the training data.")
    fig = px.bar(pd.DataFrame({"emotion": CORE_LABELS, "probability": vp}), x="probability", y="emotion",
                 color="emotion", orientation="h", color_discrete_map=color_map(),
                 title="Video: probability per emotion")
    fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
    fig.update_xaxes(range=[0, 1])
    st.plotly_chart(tidy(fig), width="stretch", key=f"{key}_bar")
    if len(res.starts) > 1:
        cp = pd.DataFrame(res.chunk_probs, columns=CORE_LABELS)
        cp = cp / cp.sum(1).to_numpy()[:, None]
        st.plotly_chart(timeline_fig(res.starts, res.ends, cp, res.no_face, "no face"), width="stretch",
                        key=f"{key}_timeline")
        show_changes(res.starts, cp, ~np.asarray(res.no_face, bool))


def show_fusion(a, v):
    st.markdown("#### Combined view")
    aP = a.probs[: len(CORE_LABELS)]
    aP = aP / aP.sum()                                   # audio restricted to the 7 emotions both models share
    vP = np.asarray(v.probs, dtype=float)
    vP = vP / vP.sum()
    w = st.slider("Weight on audio when fusing", 0.0, 1.0, 0.5, 0.05, key="try_fusion_w",
                  help="0 = video only, 1 = audio only.")
    fused = w * aP + (1 - w) * vP
    ia, iv, ifu = int(aP.argmax()), int(vP.argmax()), int(fused.argmax())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Audio says", CORE_LABELS[ia].title(), f"{aP[ia]:.0%}", delta_color="off")
    c2.metric("Video says", CORE_LABELS[iv].title(), f"{vP[iv]:.0%}", delta_color="off")
    c3.metric("Fused", CORE_LABELS[ifu].title(), f"{fused[ifu]:.0%}", delta_color="off")
    c4.metric("Agreement", "Agree" if ia == iv else "Disagree")
    cmp = pd.DataFrame({
        "emotion": CORE_LABELS * 3,
        "probability": list(aP) + list(vP) + list(fused),
        "source": ["Audio"] * 7 + ["Video"] * 7 + ["Fused"] * 7,
    })
    fig = px.bar(cmp, x="emotion", y="probability", color="source", barmode="group",
                 title="Audio vs video vs fused probability")
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(tidy(fig), width="stretch", key="try_compare")
    st.caption("Fusion is a simple weighted average of the two models' probabilities over the 7 shared "
               "emotions. When audio and video disagree, that is often real: tone of voice and facial "
               "expression do not always match.")


def render_try_it():
    st.write("Upload a **video** and its soundtrack and its faces are analysed together, or upload an "
             "**audio file** to analyse the speech alone.")
    exts = sorted(e.lstrip(".") for e in (AUDIO_EXTENSIONS | VIDEO_EXTENSIONS))
    up = st.file_uploader("Video or audio file", type=exts, key="try_up")
    if up is None:
        return
    data = up.getvalue()
    suffix = Path(up.name).suffix.lower()

    # ------------------------------------------------ video: audio + video together
    if suffix in VIDEO_EXTENSIONS:
        st.video(data)
        res = analyse_both(data, suffix or ".mp4")
        a, v = res["audio"], res["video"]
        col_a, col_v = st.columns(2)
        with col_a:
            st.markdown("#### 🎙️ Audio (from the soundtrack)")
            if a is None:
                st.info(f"No audio analysis for this video: {res['audio_err']}")
            else:
                show_audio_result(a, "try_a")
        with col_v:
            st.markdown("#### 🎥 Video (from the face)")
            if v is None:
                st.info(f"No video analysis for this video: {res['video_err']}")
            else:
                show_video_result(v, "try_v")
        if a is not None and v is not None:
            show_fusion(a, v)
        return

    # ------------------------------------------------ audio file: audio only
    st.audio(data)
    if not WEIGHTS_PATH.exists():
        st.error(f"Model weights not found at `{WEIGHTS_PATH}`.")
        return
    try:
        res = analyse_upload(data)
    except Exception as e:
        st.error(f"Could not read that file: {e}")
        return
    st.markdown("#### 🎙️ Audio analysis")
    show_audio_result(res, "try_audio_only")
    st.caption(f"Length: {res.duration:.1f} s. Upload a video instead to also analyse the speaker's face.")


with tab_try:
    render_try_it()
