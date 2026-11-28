"""Speech + video emotion dashboard (Streamlit). UI only - all model logic lives in src/.

Tabs
  1. Audio dashboard   - reads data/predictions.csv + data/chunk_predictions.csv
  2. Video dashboard   - reads data/video_predictions.csv + data/video_chunk_predictions.csv
  3. Audio + Video     - clips that exist in both, with an optional weighted fusion
  4. Try an audio clip - live prediction (IndicWav2Vec)
  5. Try a video clip  - live prediction (MiRA; slow on CPU, use a GPU machine if you can)

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.change_detection import detect_changes
from src.config import (AUDIO_EXTENSIONS, CHUNKS_CSV, CORE_LABELS, EMOTION_COLORS, LABELS,
                        PREDICTIONS_CSV, RAW_AUDIO_DIR, RAW_VIDEO_DIR, TRAINED_LANGUAGES,
                        VIDEO_CHUNKS_CSV, VIDEO_EXTENSIONS, VIDEO_PREDICTIONS_CSV,
                        VIDEO_WEIGHTS_PATH, WEIGHTS_PATH)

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
    changes = detect_changes(np.asarray(starts, float), P.to_numpy(), list(P.columns),
                             valid=np.asarray(valid, bool))
    if not changes:
        st.caption("No sustained emotion change detected in this clip.")
        return
    st.markdown("**Emotion changes**")
    for t, a, b in changes:
        st.markdown(f"- at **{t:.0f}s**: {a} → **{b}**")


def stem(p: str) -> str:
    """Path without extension, so data/raw_audio/x/clip.wav matches data/raw_video/x/clip.mp4."""
    return str(Path(p).with_suffix("")).replace("\\", "/").lower()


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


@st.cache_data(show_spinner="Analysing video (this can take a while on CPU)...")
def analyse_video_upload(file_bytes: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(file_bytes)
        tmp = f.name
    try:
        return get_video_predictor().predict_file(tmp)
    finally:
        os.unlink(tmp)


# ----------------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------------
audio_raw = add_language_fields(read_if_exists(PREDICTIONS_CSV))
audio_chunks = read_if_exists(CHUNKS_CSV)
video_raw = add_language_fields(read_if_exists(VIDEO_PREDICTIONS_CSV), star_untrained=False)
video_chunks = read_if_exists(VIDEO_CHUNKS_CSV)


def sidebar_filters(df, key: str, title: str, star_help: bool = False):
    """Topic / language / confidence filters for one modality. Returns None if there is no data."""
    st.subheader(title)
    if df is None or df.empty:
        st.caption("No predictions yet.")
        return None
    topics = sorted(df["topic"].unique())
    langs = sorted(df["language_label"].unique())
    return dict(
        topics=st.multiselect("Topic", topics, default=topics, key=f"{key}_topics"),
        langs=st.multiselect("Language", langs, default=langs, key=f"{key}_langs",
                             help="* = language that was NOT in the fine-tuning data (zero-shot)."
                             if star_help else None),
        min_conf=st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05, key=f"{key}_conf"),
    )


with st.sidebar:
    st.header("Filters")
    core_only = st.toggle("Core 7 emotions only (audio)", value=True,
                          help="Hides calm / serious / excited / formal, which the audio model saw very few "
                               "examples of in training and predicts unreliably. The video model only has "
                               "the 7 core emotions.")
    audio_filt = sidebar_filters(audio_raw, "audio", "Audio", star_help=True)
    video_filt = sidebar_filters(video_raw, "video", "Video")

    with st.expander("About these predictions"):
        st.markdown(
            "**Audio** - IndicWav2Vec fine-tuned for emotion classification. Trained on **acted, "
            "studio-recorded** emotional speech, mostly Bengali and Malayalam. Long clips are scored in "
            "4-second windows and averaged; silent windows are ignored.\n\n"
            "**Video** - MiRA (VideoMAE ViT-B) fine-tuned on FERV39k. It reads the **face**: the largest "
            "face is cropped, and 2-second windows of 16 frames are scored every second. Windows without "
            "a clear face are ignored.\n\n"
            "Real-world clips (debates, interviews, call-ins) differ from training data, so treat results "
            "as **indicative, not ground truth**. Low confidence usually means the clip is unlike the "
            "training data."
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
    keep = (scored["topic"].isin(filt["topics"]) & scored["language_label"].isin(filt["langs"])
            & (scored["conf"] >= filt["min_conf"]))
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

    group = st.radio("Compare by", ["topic", "language_label"], horizontal=True, key=f"{kind}_group",
                     format_func=lambda g: "Topic" if g == "topic" else "Language")
    gname = "topic" if group == "topic" else "language"
    if kind == "audio" and group != "topic" and view["language_label"].str.endswith("*").any():
        st.caption("* language not in the fine-tuning data - treat these results as lower reliability.")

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
    cols_show = ["topic", "language_label", "filename", "emotion", "conf", "duration_sec"]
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
                        format_func=lambda p: f"{view.loc[view['path'] == p, 'topic'].iat[0]} / {p.split('/')[-1]}")
    row = view[view["path"] == pick].iloc[0]
    a, b = st.columns([1, 2])
    with a:
        st.metric("Predicted emotion", row["emotion"].title(), f"{row['conf']:.0%} confidence", delta_color="off")
        media_file = media_dir / pick
        video_source = RAW_VIDEO_DIR / pick          # audio predictions made from a video's soundtrack
        if media_file.exists():
            (st.audio if media_kind == "audio" else st.video)(str(media_file))
        elif media_kind == "audio" and video_source.exists():
            st.video(str(video_source))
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

tab_audio, tab_video, tab_both, tab_live_a, tab_live_v = st.tabs(
    ["Audio dashboard", "Video dashboard", "Audio + Video", "Try an audio clip", "Try a video clip"])

# ============================ AUDIO DASHBOARD ================================
with tab_audio:
    render_dashboard(
        "audio", audio_raw, audio_chunks, audio_filt, CORE_LABELS if core_only else LABELS,
        "No audio predictions yet. To analyse the soundtrack of your videos, put them in "
        "`data/raw_video/<topic>/<language>/` and run:\n\n"
        "```\npython -m scripts.batch_infer_audio_from_video\n```\nand refresh this page. "
        "(For separate audio files use `python -m scripts.batch_infer` instead.)",
        RAW_AUDIO_DIR, "audio", "silent", "silent")

# ============================ VIDEO DASHBOARD ================================
with tab_video:
    render_dashboard(
        "video", video_raw, video_chunks, video_filt, CORE_LABELS,
        "No video predictions yet. Put clips in `data/raw_video/<topic>/<language>/`, then run (ideally on a "
        "GPU machine such as Colab):\n\n```\npython -m scripts.batch_infer_video\n```\n"
        "Copy `data/video_predictions.csv` and `data/video_chunk_predictions.csv` next to this app and "
        "refresh the page.",
        RAW_VIDEO_DIR, "video", "no_face", "no face")

# ============================ AUDIO + VIDEO ==================================
def extract_audio(video_path: str):
    """Pull the audio track out of a video as 16 kHz mono wav. Returns a path, or None if there is no audio.
    Without ffmpeg installed, falls back to letting librosa read the video file directly."""
    import shutil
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


def render_live_both():
    st.subheader("Analyse a video together with its audio")
    st.write("Upload one video. Its soundtrack goes to the audio model and its frames go to the video model, "
             "at the same time, and both sets of results are shown here.")
    up = st.file_uploader("Video file (with sound)", type=sorted(e.lstrip(".") for e in VIDEO_EXTENSIONS),
                          key="both_up")
    if up is None:
        return
    vbytes = up.getvalue()
    st.video(vbytes)
    res = analyse_both(vbytes, Path(up.name).suffix or ".mp4")
    a, v = res["audio"], res["video"]

    col_a, col_v = st.columns(2)

    # ---- audio side
    with col_a:
        st.markdown("#### 🎙️ Audio (from the soundtrack)")
        if a is None:
            st.error(f"Audio analysis not available: {res['audio_err']}")
        else:
            labs = CORE_LABELS if core_only else LABELS
            ap = a.probs[: len(labs)]
            ap = ap / ap.sum()
            best = int(ap.argmax())
            speech = float((~np.asarray(a.silent, bool)).mean())
            m1, m2, m3 = st.columns(3)
            m1.metric("Emotion", labs[best].title())
            m2.metric("Confidence", f"{ap[best]:.0%}")
            m3.metric("Speech share", f"{speech:.0%}", help="Share of 4-second windows that were not silent.")
            if ap[best] < LOW_CONF:
                st.warning("Low audio confidence.")
            fig = px.bar(pd.DataFrame({"emotion": labs, "probability": ap}), x="probability", y="emotion",
                         color="emotion", orientation="h", color_discrete_map=color_map(),
                         title="Audio: probability per emotion")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
            fig.update_xaxes(range=[0, 1])
            st.plotly_chart(tidy(fig), width="stretch", key="both_audio_bar")
            if len(a.starts) > 1:
                cp = pd.DataFrame(a.chunk_probs[:, : len(labs)], columns=labs)
                cp = cp / cp.sum(1).to_numpy()[:, None]
                st.plotly_chart(timeline_fig(a.starts, a.ends, cp, a.silent), width="stretch",
                                key="both_audio_timeline")
                show_changes(a.starts, cp, ~np.asarray(a.silent, bool))

    # ---- video side
    with col_v:
        st.markdown("#### 🎥 Video (from the face)")
        if v is None:
            st.error(f"Video analysis not available: {res['video_err']}")
        else:
            vp = np.asarray(v.probs, dtype=float)
            vp = vp / vp.sum()
            best = int(vp.argmax())
            face_share = float((~np.asarray(v.no_face, bool)).mean())
            m1, m2, m3 = st.columns(3)
            m1.metric("Emotion", CORE_LABELS[best].title())
            m2.metric("Confidence", f"{vp[best]:.0%}")
            m3.metric("Face coverage", f"{face_share:.0%}", help="Share of windows in which a face was found.")
            if face_share < 0.5:
                st.warning("A face was found in less than half of the windows - the video result may be unreliable.")
            elif vp[best] < LOW_CONF:
                st.warning("Low video confidence.")
            fig = px.bar(pd.DataFrame({"emotion": CORE_LABELS, "probability": vp}), x="probability", y="emotion",
                         color="emotion", orientation="h", color_discrete_map=color_map(),
                         title="Video: probability per emotion")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
            fig.update_xaxes(range=[0, 1])
            st.plotly_chart(tidy(fig), width="stretch", key="both_video_bar")
            if len(v.starts) > 1:
                cp = pd.DataFrame(v.chunk_probs, columns=CORE_LABELS)
                cp = cp / cp.sum(1).to_numpy()[:, None]
                st.plotly_chart(timeline_fig(v.starts, v.ends, cp, v.no_face, "no face"), width="stretch",
                                key="both_video_timeline")
                show_changes(v.starts, cp, ~np.asarray(v.no_face, bool))

    # ---- combined
    if a is not None and v is not None:
        st.markdown("#### Combined view")
        aP = a.probs[: len(CORE_LABELS)]
        aP = aP / aP.sum()                                  # audio restricted to the 7 emotions both models share
        vP = np.asarray(v.probs, dtype=float)
        vP = vP / vP.sum()
        w = st.slider("Weight on audio when fusing", 0.0, 1.0, 0.5, 0.05, key="live_fusion_w",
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
        st.plotly_chart(tidy(fig), width="stretch", key="both_compare")
        st.caption("Fusion is a simple weighted average of the two models' probabilities over the 7 shared "
                   "emotions. When audio and video disagree, that is often real: tone of voice and facial "
                   "expression do not always match.")


with tab_both:
    render_live_both()
    st.divider()
    st.subheader("Batch results: audio vs video")
    if audio_raw is None or video_raw is None or audio_raw.empty or video_raw.empty:
        st.caption("This section fills in once both `data/predictions.csv` and `data/video_predictions.csv` exist. "
                   "Clips are matched by their path without the file extension, e.g. "
                   "`education/hindi/clip1.wav` and `education/hindi/clip1.mp4`.")
    else:
        a_s, a_P = rescore(audio_raw, CORE_LABELS)          # fusion works on the 7 shared emotions
        v_s, v_P = rescore(video_raw, CORE_LABELS)
        a_s["key"], v_s["key"] = a_s["path"].map(stem), v_s["path"].map(stem)
        keys = sorted(set(a_s["key"]) & set(v_s["key"]))

        if not keys:
            st.warning("No clip appears in both the audio and the video results. Use the same "
                       "`topic/language/filename` (any extension) in `raw_audio` and `raw_video`.")
        else:
            w_audio = st.slider("Weight on audio when fusing", 0.0, 1.0, 0.5, 0.05, key="fusion_w",
                                help="0 = video only, 1 = audio only. Fused probability = w × audio + (1 − w) × video.")
            a_idx = a_s.reset_index(drop=True).set_index("key")
            a_idx = a_idx[~a_idx.index.duplicated()]
            aP = a_P.reset_index(drop=True).set_axis(a_s["key"].to_numpy()).loc[keys]
            vP = v_P.reset_index(drop=True).set_axis(v_s["key"].to_numpy()).loc[keys]
            aP, vP = aP[~aP.index.duplicated()], vP[~vP.index.duplicated()]
            fused = w_audio * aP + (1 - w_audio) * vP

            comp = pd.DataFrame({
                "clip": aP.index,
                "topic": a_idx.loc[aP.index, "topic"].to_numpy(),
                "audio": aP.idxmax(1).to_numpy(),
                "audio_conf": aP.max(1).to_numpy(),
                "video": vP.idxmax(1).to_numpy(),
                "video_conf": vP.max(1).to_numpy(),
                "fused": fused.idxmax(1).to_numpy(),
                "fused_conf": fused.max(1).to_numpy(),
            })
            comp["agree"] = comp["audio"] == comp["video"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Clips with both", f"{len(comp):,}")
            m2.metric("Audio and video agree", f"{comp['agree'].mean():.0%}")
            m3.metric("Most common fused emotion", comp["fused"].value_counts().idxmax().title())

            left, right = st.columns(2)
            with left:
                conf = pd.crosstab(comp["audio"], comp["video"]).reindex(
                    index=CORE_LABELS, columns=CORE_LABELS, fill_value=0)
                fig = px.imshow(conf, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                                title="Audio prediction (rows) vs video prediction (columns)",
                                labels=dict(x="video says", y="audio says", color="clips"))
                st.plotly_chart(tidy(fig, 380), width="stretch", key="both_confusion")
            with right:
                counts = comp["fused"].value_counts().rename_axis("emotion").reset_index(name="clips")
                fig = px.bar(counts, x="clips", y="emotion", color="emotion", orientation="h",
                             color_discrete_map=color_map(), title="Fused emotion distribution")
                fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
                st.plotly_chart(tidy(fig, 380), width="stretch", key="both_fused")

            st.dataframe(
                comp.sort_values("fused_conf", ascending=False), hide_index=True, width="stretch", height=300,
                column_config={
                    "audio_conf": st.column_config.ProgressColumn("audio conf", min_value=0.0, max_value=1.0, format="%.2f"),
                    "video_conf": st.column_config.ProgressColumn("video conf", min_value=0.0, max_value=1.0, format="%.2f"),
                    "fused_conf": st.column_config.ProgressColumn("fused conf", min_value=0.0, max_value=1.0, format="%.2f"),
                })
            st.download_button("Download audio + video comparison (CSV)", comp.to_csv(index=False).encode(),
                               file_name="audio_video_fusion.csv", mime="text/csv", key="both_download")
            st.caption("Disagreement is informative: speech tone and facial expression often differ, "
                       "especially in formal settings such as debates and interviews.")

# ============================ LIVE AUDIO TAB =================================
with tab_live_a:
    st.write("Upload a short clip to classify it with the fine-tuned audio model.")
    if not WEIGHTS_PATH.exists():
        st.error(f"Model weights not found at `{WEIGHTS_PATH}`. Place the `.pt` file there to enable live prediction.")
    else:
        up = st.file_uploader("Audio file", type=sorted(e.lstrip(".") for e in AUDIO_EXTENSIONS), key="live_audio_up")
        if up is not None:
            data = up.getvalue()
            st.audio(data)
            try:
                res = analyse_upload(data)
            except Exception as e:
                st.error(f"Could not read that file: {e}")
            else:
                labs = CORE_LABELS if core_only else LABELS
                p = res.probs[: len(labs)]
                p = p / p.sum()
                best = int(p.argmax())
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted emotion", labs[best].title())
                m2.metric("Confidence", f"{p[best]:.0%}")
                m3.metric("Length", f"{res.duration:.1f} s")
                if p[best] < LOW_CONF:
                    st.warning("Low confidence - this clip may be quite different from the training data.")

                dist = pd.DataFrame({"emotion": labs, "probability": p})
                fig = px.bar(dist, x="probability", y="emotion", color="emotion", orientation="h",
                             color_discrete_map=color_map(), title="Probability per emotion")
                fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
                fig.update_xaxes(range=[0, 1])
                st.plotly_chart(tidy(fig), width="stretch", key="live_audio_bar")

                if len(res.starts) > 1:
                    cp = res.chunk_probs[:, : len(labs)]
                    cp = pd.DataFrame(cp / cp.sum(1, keepdims=True), columns=labs)
                    st.plotly_chart(timeline_fig(res.starts, res.ends, cp, res.silent), width="stretch",
                                    key="live_audio_timeline")
                    show_changes(res.starts, cp, ~np.asarray(res.silent, bool))

# ============================ LIVE VIDEO TAB =================================
with tab_live_v:
    st.write("Upload a short video with a visible face to classify facial emotion with the MiRA model.")
    if not VIDEO_WEIGHTS_PATH.exists():
        st.error(f"Video model weights not found at `{VIDEO_WEIGHTS_PATH}`. Place the `.pt` file there to "
                 "enable live video prediction, or use the Video dashboard with precomputed CSVs.")
    else:
        st.caption("Tip: video scoring is slow on CPU. Keep clips short (under ~30 s), or run "
                   "`scripts.batch_infer_video` on a GPU and view the results in the Video dashboard.")
        upv = st.file_uploader("Video file", type=sorted(e.lstrip(".") for e in VIDEO_EXTENSIONS), key="live_video_up")
        if upv is not None:
            vbytes = upv.getvalue()
            st.video(vbytes)
            try:
                vres = analyse_video_upload(vbytes, Path(upv.name).suffix or ".mp4")
            except Exception as e:
                st.error(f"Could not analyse that video: {e}")
            else:
                vp = np.asarray(vres.probs, dtype=float)
                vp = vp / vp.sum()
                best = int(vp.argmax())
                face_share = float((~vres.no_face).mean())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Predicted emotion", CORE_LABELS[best].title())
                m2.metric("Confidence", f"{vp[best]:.0%}")
                m3.metric("Length", f"{vres.duration:.1f} s")
                m4.metric("Face coverage", f"{face_share:.0%}")
                if face_share < 0.5:
                    st.warning("A face was found in less than half of the windows - the result may be unreliable.")
                elif vp[best] < LOW_CONF:
                    st.warning("Low confidence - this clip may be quite different from the training data.")

                dist = pd.DataFrame({"emotion": CORE_LABELS, "probability": vp})
                fig = px.bar(dist, x="probability", y="emotion", color="emotion", orientation="h",
                             color_discrete_map=color_map(), title="Probability per emotion")
                fig.update_layout(yaxis=dict(categoryorder="total ascending"), showlegend=False)
                fig.update_xaxes(range=[0, 1])
                st.plotly_chart(tidy(fig), width="stretch", key="live_video_bar")

                if len(vres.starts) > 1:
                    cp = pd.DataFrame(vres.chunk_probs, columns=CORE_LABELS)
                    cp = cp / cp.sum(1).to_numpy()[:, None]
                    st.plotly_chart(timeline_fig(vres.starts, vres.ends, cp, vres.no_face, "no face"),
                                    width="stretch", key="live_video_timeline")
                    show_changes(vres.starts, cp, ~np.asarray(vres.no_face, bool))