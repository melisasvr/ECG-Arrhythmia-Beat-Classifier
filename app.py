"""Step 7: Streamlit demo. Run with:  streamlit run app.py"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as cfg
import classifier  # noqa: F401  (lets joblib unpickle BeatClassifier)
from data import (available_records, detect_rpeaks, preprocess, read_annotations, read_record,
                  refine_peaks, resample_to, to_aami)
from features import extract_features

st.set_page_config(page_title="ECG Beat Classifier", page_icon="🫀", layout="wide")

DISCLAIMER = ("**Research prototype. Not a medical device.** It must not be used for diagnosis, "
              "monitoring or any clinical decision. Predictions come from a classical ML model "
              "trained on one public dataset and can be wrong.")


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
def list_models() -> dict[str, Path]:
    return {p.stem: p for p in sorted(cfg.ARTIFACTS_DIR.glob("*.joblib"))}


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_mitdb(name: str):
    x, fs, lead = read_record(name)
    try:
        samples, symbols = read_annotations(name)
    except Exception:
        samples, symbols = np.array([], dtype=int), np.array([], dtype=str)
    return x, fs, lead, samples, symbols


def parse_upload(files, csv_fs: int):
    """Return (signal, fs, lead, ann_samples, ann_symbols, label) from uploaded files."""
    by_ext = {Path(f.name).suffix.lower(): f for f in files}
    empty = (np.array([], dtype=int), np.array([], dtype=str))

    if ".csv" in by_ext or ".txt" in by_ext:
        f = by_ext.get(".csv") or by_ext[".txt"]
        raw = pd.read_csv(f, header=None, sep=None, engine="python")
        raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
        if raw.empty:
            raise ValueError("No numeric data found in the file.")
        return raw.iloc[:, -1].to_numpy(dtype=float), csv_fs, "uploaded", *empty, f.name

    if ".hea" in by_ext and ".dat" in by_ext:
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                (Path(tmp) / Path(f.name).name).write_bytes(f.getvalue())
            stem = Path(by_ext[".hea"].name).stem
            x, fs, lead = read_record(stem, Path(tmp))
            try:
                samples, symbols = read_annotations(stem, Path(tmp))
            except Exception:
                samples, symbols = empty
        return x, fs, lead, samples, symbols, stem

    raise ValueError("Upload a WFDB pair (.hea + .dat, optional .atr) or a single .csv/.txt file.")


# --------------------------------------------------------------------------
# Analysis (cached: filtering, peak detection, features and prediction are the slow parts)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Filtering, detecting beats and classifying...")
def analyze(signal: np.ndarray, fs: int, model_path: str, use_annotations: bool,
            ann_samples: np.ndarray, ann_symbols: np.ndarray) -> dict:
    xf = preprocess(signal, fs)
    if use_annotations and len(ann_samples):
        raw_peaks = ann_samples
    else:
        raw_peaks = detect_rpeaks(xf, fs)
    peaks = refine_peaks(xf, raw_peaks, fs)
    peaks, first = np.unique(peaks, return_index=True)
    truth_all = to_aami(ann_symbols)[first] if (use_annotations and len(ann_samples)) else None

    feats = extract_features(xf, peaks, fs)
    model = load_model(model_path)
    missing = [c for c in model.feature_names_ if c not in feats.columns]
    if missing:
        raise ValueError(f"Model expects features that were not computed: {missing[:5]}")

    proba = model.predict_proba(feats[model.feature_names_])
    classes = np.asarray(model.classes_)
    pred = classes[proba.argmax(axis=1)]
    idx = feats.index.to_numpy()
    pred_full = np.full(len(peaks), "", dtype=object)
    pred_full[idx] = pred

    return {
        "xf": xf, "fs": fs, "peaks": peaks, "idx": idx, "samples": feats["sample"].to_numpy(),
        "pred": pred, "conf": proba.max(axis=1), "proba": proba, "classes": classes,
        "pred_full": pred_full,
        "truth": truth_all[idx] if truth_all is not None else None,
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def ecg_figure(res: dict, start_s: float, dur_s: float) -> go.Figure:
    fs, xf = res["fs"], res["xf"]
    lo = int(start_s * fs)
    hi = min(int((start_s + dur_s) * fs), len(xf))
    t = np.arange(lo, hi) / fs

    fig = go.Figure(go.Scatter(x=t, y=xf[lo:hi], mode="lines", name="ECG (filtered)",
                               line=dict(width=1, color="#4c78a8"), hoverinfo="skip"))
    in_win = (res["samples"] >= lo) & (res["samples"] < hi)
    for c in res["classes"]:
        m = in_win & (res["pred"] == c)
        if not m.any():
            continue
        s = res["samples"][m]
        texts = []
        for k, conf in enumerate(res["conf"][m]):
            txt = f"{c}  confidence {conf:.2f}"
            if res["truth"] is not None:
                txt += f"  (annotated: {res['truth'][m][k]})"
            texts.append(txt)
        fig.add_trace(go.Scatter(
            x=s / fs, y=xf[s], mode="markers", name=f"{c}: {cfg.CLASS_NAMES[c]}",
            marker=dict(size=11, color=cfg.CLASS_COLORS[c], line=dict(width=1, color="white")),
            hovertext=texts, hoverinfo="text"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Time (s)", yaxis_title="Filtered amplitude",
                      legend=dict(orientation="h", y=1.12), hovermode="closest")
    return fig


def rr_figure(res: dict) -> tuple[go.Figure, np.ndarray]:
    fs, peaks = res["fs"], res["peaks"]
    rr_ms = np.diff(peaks) / fs * 1000.0
    t = peaks[1:] / fs
    cls = res["pred_full"][1:]
    colors = [cfg.CLASS_COLORS.get(c, "#bbbbbb") for c in cls]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=rr_ms, mode="lines", line=dict(width=1, color="#999999"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=t, y=rr_ms, mode="markers", showlegend=False,
        marker=dict(size=6, color=colors),
        hovertext=[f"{c or '-'}  RR {v:.0f} ms" for c, v in zip(cls, rr_ms)], hoverinfo="text"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10),
                      xaxis_title="Time (s)", yaxis_title="RR interval (ms)")
    return fig, rr_ms


def confusion_heatmap(m: dict) -> go.Figure:
    cm = np.array(m["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = m["labels"]
    fig = go.Figure(go.Heatmap(
        z=norm, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues",
        text=cm.astype(int), texttemplate="%{text}", showscale=False,
        hovertemplate="true %{y} -> predicted %{x}<br>row share %{z:.2%}<extra></extra>"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Predicted", yaxis_title="True (annotation)",
                      yaxis=dict(autorange="reversed"))
    return fig


# --------------------------------------------------------------------------
# Page: ECG analysis
# --------------------------------------------------------------------------
def page_analysis() -> None:
    models = list_models()
    if not models:
        st.error("No trained model found in artifacts/. Run `python train.py` first.")
        return

    st.sidebar.header("Input")
    default_model = "best_model" if "best_model" in models else next(iter(models))
    names = list(models)
    model_name = st.sidebar.selectbox("Model", names, index=names.index(default_model))

    source = st.sidebar.radio("ECG source", ["MIT-BIH record (dropdown)", "Upload file(s)"])
    ann_samples = np.array([], dtype=int)
    ann_symbols = np.array([], dtype=str)
    record_tag = ""

    if source.startswith("MIT-BIH"):
        recs = available_records()
        if not recs:
            st.error("No records in data/mitdb. Run `python download_data.py` first.")
            return

        def tag(r: str) -> str:
            if r in cfg.DS1:
                return f"{r}  (DS1, used for training)"
            if r in cfg.DS2:
                return f"{r}  (DS2, unseen test patient)"
            return f"{r}  (excluded: paced)"

        default = recs.index("100") if "100" in recs else 0
        rec = st.sidebar.selectbox("Record", recs, index=default, format_func=tag)
        signal, fs, lead, ann_samples, ann_symbols = load_mitdb(rec)
        label = f"Record {rec}"
        record_tag = "train" if rec in cfg.DS1 else "test" if rec in cfg.DS2 else "paced"
    else:
        files = st.sidebar.file_uploader(
            "WFDB .hea + .dat (+ optional .atr), or one .csv/.txt column of samples",
            type=["hea", "dat", "atr", "csv", "txt"], accept_multiple_files=True)
        csv_fs = st.sidebar.number_input("Sampling rate for CSV/TXT (Hz)", 50, 2000, 360)
        if not files:
            st.info("Upload a file in the sidebar, or switch to a MIT-BIH record.")
            return
        try:
            signal, fs, lead, ann_samples, ann_symbols, label = parse_upload(files, int(csv_fs))
        except Exception as exc:
            st.error(f"Could not read the upload: {exc}")
            return

    if fs != cfg.FS:
        st.sidebar.caption(f"Resampled from {fs} Hz to {cfg.FS} Hz to match the model.")
        signal = resample_to(signal, fs, cfg.FS)
        fs = cfg.FS
        ann_samples = np.array([], dtype=int)
        ann_symbols = np.array([], dtype=str)

    has_ann = len(ann_samples) > 0
    peak_mode = st.sidebar.radio(
        "R-peak source",
        ["Detect with neurokit2"] + (["Use database annotations"] if has_ann else []))
    use_ann = peak_mode.startswith("Use")

    try:
        res = analyze(signal, int(fs), str(models[model_name]), use_ann, ann_samples, ann_symbols)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        return

    total_s = len(res["xf"]) / fs
    st.subheader(f"{label}  |  lead {lead}  |  {total_s / 60:.1f} min  |  {len(res['peaks'])} beats")
    if record_tag == "train":
        st.caption("This record belongs to DS1, which the model was trained on, so results here are "
                   "optimistic. Pick a DS2 record for an honest look.")
    elif record_tag == "paced":
        st.caption("Paced record: it was excluded from training and evaluation.")

    counts = pd.Series(res["pred"]).value_counts()
    cols = st.columns(len(cfg.CLASSES))
    for col, c in zip(cols, cfg.CLASSES):
        n = int(counts.get(c, 0))
        col.metric(f"{c}: {cfg.CLASS_NAMES[c]}", f"{n}", f"{100 * n / max(len(res['pred']), 1):.1f}%",
                   delta_color="off")

    tab_ecg, tab_rr, tab_table = st.tabs(["ECG", "RR intervals and heart rate", "Beat table"])

    with tab_ecg:
        dur = st.select_slider("Window length (s)", options=[5, 10, 20, 30, 60], value=10)
        dur = min(dur, int(total_s))
        max_start = max(int(total_s - dur), 0)
        start = st.slider("Start (s)", 0, max_start, 0, step=max(1, dur // 2)) if max_start > 0 else 0
        st.plotly_chart(ecg_figure(res, start, dur))
        st.caption("Markers sit on the detected R-peaks, coloured by the predicted class. "
                   "Hover for confidence. Beats too close to the edge of the recording are not classified.")

    with tab_rr:
        fig, rr_ms = rr_figure(res)
        hr = 60000.0 / rr_ms
        d = np.diff(rr_ms)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mean HR (bpm)", f"{60000.0 / rr_ms.mean():.0f}")
        c2.metric("Min / max HR", f"{hr.min():.0f} / {hr.max():.0f}")
        c3.metric("SDNN (ms)", f"{rr_ms.std():.0f}")
        c4.metric("RMSSD (ms)", f"{np.sqrt(np.mean(d ** 2)):.0f}" if len(d) else "n/a")
        c5.metric("pNN50 (%)", f"{100 * np.mean(np.abs(d) > 50):.1f}" if len(d) else "n/a")
        st.plotly_chart(fig)
        st.caption("Computed over all detected beats, ectopic ones included, so the variability numbers "
                   "are inflated compared with proper normal-to-normal HRV. Dot colour = class of the beat "
                   "that ends the interval.")

    with tab_table:
        table = pd.DataFrame({
            "time_s": np.round(res["samples"] / fs, 3),
            "sample": res["samples"],
            "predicted": res["pred"],
            "confidence": np.round(res["conf"], 3),
        })
        for k, c in enumerate(res["classes"]):
            table[f"p_{c}"] = np.round(res["proba"][:, k], 3)
        if res["truth"] is not None:
            table.insert(3, "annotated", res["truth"])

        f1, f2 = st.columns([2, 1])
        keep = f1.multiselect("Show predicted classes", list(res["classes"]), default=list(res["classes"]))
        low_only = f2.checkbox("Only confidence < 0.6", value=False)
        view = table[table["predicted"].isin(keep)]
        if low_only:
            view = view[view["confidence"] < 0.6]
        st.dataframe(view, hide_index=True,
                     column_config={"confidence": st.column_config.ProgressColumn(
                         "confidence", min_value=0.0, max_value=1.0, format="%.2f")})
        st.download_button("Download table as CSV", table.to_csv(index=False), "beat_predictions.csv", "text/csv")

        if res["truth"] is not None:
            with st.expander("Predictions vs database annotations"):
                st.dataframe(pd.crosstab(pd.Series(res["truth"], name="annotated"),
                                         pd.Series(res["pred"], name="predicted")))


# --------------------------------------------------------------------------
# Page: model performance
# --------------------------------------------------------------------------
def page_metrics() -> None:
    mpath = cfg.ARTIFACTS_DIR / "metrics.json"
    if not mpath.exists():
        st.error("No metrics found. Run `python train.py` and then `python evaluate.py`.")
        return
    metrics = json.loads(mpath.read_text())
    summary_path = cfg.ARTIFACTS_DIR / "training_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    st.subheader("Held-out results on DS2 (22 unseen patients)")
    rows = []
    for name, m in metrics.items():
        rows.append({
            "model": name + ("  (selected)" if name == summary.get("best_model") else ""),
            "macro-F1 N,S,V,F": round(m["macro_f1_core"], 3),
            "macro-F1 all": round(m["macro_f1_all"], 3),
            "S sensitivity": round(m["per_class"]["S"]["sensitivity"], 3),
            "S specificity": round(m["per_class"]["S"]["specificity"], 3),
            "V sensitivity": round(m["per_class"]["V"]["sensitivity"], 3),
            "V specificity": round(m["per_class"]["V"]["specificity"], 3),
            "accuracy (misleading)": round(m["accuracy"], 3),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("The selected model was chosen with patient-grouped cross-validation on DS1 only, "
               "never by looking at DS2. Accuracy is shown only to make the point that it hides "
               "the rare classes.")

    name = st.selectbox("Inspect model", list(metrics))
    m = metrics[name]
    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix** (colour = share of each true class, text = counts)")
        st.plotly_chart(confusion_heatmap(m))
    with right:
        st.markdown("**Per-class metrics**")
        pc = pd.DataFrame(m["per_class"]).T
        pc.insert(0, "class", pc.index)
        st.dataframe(pc[["class", "precision", "recall", "f1", "specificity", "support"]].round(3),
                     hide_index=True)
        st.caption("Q has only a handful of beats, so treat its numbers as noise. "
                   "S and F are the hard classes: expect clearly lower scores than N and V.")

    st.markdown("**Feature importance**")
    fi_path = cfg.ARTIFACTS_DIR / f"feature_importance_{name}.csv"
    shap_files = sorted(cfg.ARTIFACTS_DIR.glob("shap_importance_*.csv"))
    options = ["Model importance"] + (["SHAP (mean |value|)"] if shap_files else [])
    kind = st.radio("Type", options, horizontal=True)
    path = fi_path if kind == "Model importance" else shap_files[0]
    if path.exists():
        fi = pd.read_csv(path)
        top = fi.head(20).iloc[::-1]
        fig = go.Figure(go.Bar(x=top.iloc[:, 1], y=top["feature"], orientation="h", marker_color="#4c78a8"))
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10), xaxis_title=fi.columns[1])
        st.plotly_chart(fig)
        st.caption("Logistic regression uses mean |coefficient|, trees use impurity/gain importance. "
                   "RR-interval and QRS-width features usually rank near the top.")
    else:
        st.info("Run `python evaluate.py` to generate feature importance.")


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
st.title("🫀 ECG Beat Classifier")
st.warning(DISCLAIMER, icon="⚠️")
st.sidebar.warning("Research prototype, not a medical device.", icon="⚠️")
page = st.sidebar.radio("Page", ["ECG analysis", "Model performance"])
if page == "ECG analysis":
    page_analysis()
else:
    page_metrics()
