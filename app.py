"""
TB chest X-ray classifier (Streamlit): Predict | Data EDA & Image Analysis | Model Results
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve, average_precision_score,
                             confusion_matrix, brier_score_loss)
from sklearn.calibration import calibration_curve

ART = Path("artifacts")
PLOTS = ART / "plots"
MODEL_PATH = ART / "tb_resnet34_dense.keras"
CONFIG_PATH = ART / "run_config.json"
CLASSES = ["Normal", "Tuberculosis"]


# ================================================================= shared helpers
def _mtime(p):
    return p.stat().st_mtime if p.exists() else None


@st.cache_data(show_spinner=False)
def _read_csv(path, mtime, **kw):                       # mtime in the key -> cache refreshes when the file changes
    return pd.read_csv(path, **kw)


def load_csv(name, **kw):
    p = ART / name
    return _read_csv(str(p), _mtime(p), **kw) if p.exists() else None


def load_config():
    try:
        return json.load(open(CONFIG_PATH))
    except Exception:
        return {}


def missing(name):
    st.info(f"`{name}` not found in `{ART}/`. Run the training notebook first.")


def show_plot(name, caption=None):
    p = PLOTS / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        missing(f"plots/{name}")


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def need(df, cols, name):
    """True if df has all columns; otherwise show what is missing instead of crashing."""
    miss = [c for c in cols if c not in df.columns]
    if miss:
        st.warning(f"`{name}` is missing the columns {miss}. Columns found: {list(df.columns)}")
    return not miss


def pick(row, *names, default=np.nan):
    """First available value among alternative column names (files from older notebook versions)."""
    for n in names:
        if n in row.index and pd.notna(row[n]):
            return row[n]
    return default


def fmt(v, spec=".3f"):
    return f"{v:{spec}}" if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) else "n/a"


PRED_ALIASES = {"prob": "prob_tb", "probability": "prob_tb", "p_tb": "prob_tb", "y_true": "label", "y": "label"}


# ================================================================= tab 1: predict
def to_gray(im):
    """Single-channel 8-bit image, same as in training."""
    if im.dtype != np.uint8:
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if im.ndim == 3:
        im = im[..., 0] if im.shape[2] == 2 else cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    return im


def decode_upload(file_bytes):
    im = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    return None if im is None else to_gray(im)


def preprocess(gray, img_size):
    small = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return small.astype("float32")[None, ..., None]              # (1, H, W, 1), values 0-255 as in training


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from tensorflow import keras                                 # imported here so the analysis tabs work without TensorFlow
    return keras.models.load_model(str(MODEL_PATH), compile=False)


def predict_tab():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: `{MODEL_PATH}`")
        return
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Could not load the model: {e}")
        return
    img_size = int(model.input_shape[1])
    thr = float(load_config().get("threshold", 0.5))

    file = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if file is None:
        st.info("Upload a chest X-ray (PNG / JPG) to get a prediction.")
        return
    gray = decode_upload(file.getvalue())
    if gray is None:
        st.error("Could not read this file as an image.")
        return

    p_tb = float(model(preprocess(gray, img_size), training=False).numpy()[0, 0])
    is_tb = p_tb >= thr
    label = "Tuberculosis" if is_tb else "Normal"
    confidence = p_tb if is_tb else 1.0 - p_tb

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Input image")
        st.image(gray, caption=f"Grayscale ({gray.shape[1]}x{gray.shape[0]})", clamp=True, use_container_width=True)
    with col2:
        st.subheader("Prediction")
        if is_tb:
            st.error(f"### Predicted class: {label}")
        else:
            st.success(f"### Predicted class: {label}")
        st.metric("Confidence", f"{confidence:.1%}")
        st.progress(float(confidence))
        st.caption(f"P(Tuberculosis) = {p_tb:.3f} | decision threshold = {thr:.3f}")


# ================================================================= tab 2: data EDA and image analysis
QLABELS = {"mean": "Mean brightness", "std": "Contrast (std of pixels)", "dyn_range": "Dynamic range (p99 - p1)",
           "log_sharpness": "Sharpness (log variance of Laplacian)", "entropy": "Entropy",
           "pct_black": "% near-black pixels", "pct_white": "% near-white pixels"}


def eda_tab():
    st.header("Dataset EDA")
    summary = load_csv("eda_class_summary.csv", index_col=0)
    if summary is None:
        missing("eda_class_summary.csv")
    elif need(summary, ["images"], "eda_class_summary.csv") and set(CLASSES) <= set(summary.index):
        n_norm, n_tb = int(summary.loc["Normal", "images"]), int(summary.loc["Tuberculosis", "images"])
        c = st.columns(4)
        c[0].metric("Images in metadata", f"{n_norm + n_tb:,}")
        c[1].metric("Normal", f"{n_norm:,}")
        c[2].metric("Tuberculosis", f"{n_tb:,}")
        c[3].metric("Imbalance (Normal : TB)", f"{n_norm / n_tb:.1f} : 1")
        st.bar_chart(summary["images"])

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Train / validation / test split")
        split = load_csv("split_summary.csv", index_col=0)
        if split is None:
            missing("split_summary.csv")
        else:
            st.dataframe(split, use_container_width=True)
            rows = [s for s in ["train", "val", "test"] if s in split.index]
            st.bar_chart(split.loc[rows, [c for c in CLASSES if c in split.columns]])
    with right:
        st.subheader("Data cleaning")
        dups = load_csv("removed_duplicates.csv")
        st.metric("Duplicate / label-conflict images removed", 0 if dups is None else len(dups))
        if dups is not None and len(dups):
            st.dataframe(dups, use_container_width=True, height=220)
        else:
            st.caption("No exact duplicates were found." if dups is not None else "removed_duplicates.csv not found.")

    st.divider()
    st.header("Image analysis")
    qs = load_csv("quality_stats.csv")
    if qs is None:
        missing("quality_stats.csv")
    elif need(qs, ["class_name", "channels", "height", "width"], "quality_stats.csv"):
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("Image properties")
            props = qs.groupby(["channels", "height", "width"]).size().reset_index(name="images")
            st.dataframe(props, hide_index=True, use_container_width=True)
            st.caption("channels = 1 means the file was already grayscale.")
        with b:
            st.subheader("Quality flags by class")
            flags = load_csv("quality_flag_counts.csv", index_col=0)
            if flags is None:
                missing("quality_flag_counts.csv")
            else:
                st.dataframe(flags, use_container_width=True)

        st.subheader("Quality metrics: Normal vs Tuberculosis")
        tests = load_csv("quality_by_class_tests.csv")
        if tests is not None and need(tests, ["p_value"], "quality_by_class_tests.csv"):
            t = tests.copy()
            t["p_value"] = t["p_value"].map(lambda v: f"{v:.2e}")
            st.dataframe(t.round(3), hide_index=True, use_container_width=True)
            st.caption("auc = how well this single metric separates the classes (0.5 = no separation). "
                       "Large values mean the classes differ in image quality, not only in anatomy.")

        qcols = [q for q in QLABELS if q in qs.columns]
        metric = st.selectbox("Explore a metric", qcols, format_func=lambda m: QLABELS[m])
        data = [qs.loc[qs["class_name"] == c, metric].dropna() for c in CLASSES]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        for v, c, col in zip(data, CLASSES, ["tab:blue", "tab:red"]):
            ax[0].hist(v, bins=40, alpha=0.5, density=True, label=c, color=col)
        ax[0].set_title(f"{QLABELS[metric]}: distribution"); ax[0].legend()
        ax[1].boxplot(data); ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(CLASSES); ax[1].set_title("Box plot")
        show_fig(fig)
        st.dataframe(qs.groupby("class_name")[metric].describe().round(2), use_container_width=True)

    st.divider()
    st.subheader("Saved figures from the analysis notebook")
    g1, g2, g3, g4 = st.tabs(["Samples", "Mean image & intensity", "Quality extremes", "Distributions"])
    with g1:
        show_plot("samples_normal.png", "Random Normal samples"); show_plot("samples_tuberculosis.png", "Random TB samples")
    with g2:
        show_plot("mean_images_and_intensity_histograms.png")
    with g3:
        for n, cap in [("extremes_darkest.png", "Darkest"), ("extremes_brightest.png", "Brightest"),
                       ("extremes_blurriest.png", "Blurriest"), ("extremes_low_contrast.png", "Lowest contrast")]:
            show_plot(n, cap)
    with g4:
        show_plot("quality_distributions_by_class.png"); show_plot("quality_boxplots_by_class.png")


# ================================================================= tab 3: model results
def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return dict(sensitivity=sens, specificity=spec, precision=prec, accuracy=(tp + tn) / len(y),
                f1=2 * prec * sens / max(prec + sens, 1e-9), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def plot_confusion(ax, m, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASSES); ax.set_yticks([0, 1]); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)


def results_tab():
    cfg = load_config()
    metrics, preds, log = load_csv("metrics.csv"), load_csv("predictions.csv"), load_csv("training_log.csv")
    if preds is not None:
        preds = preds.rename(columns={k: v for k, v in PRED_ALIASES.items() if k in preds.columns and v not in preds.columns})
    t_over, t_train, t_curves, t_err = st.tabs(["Overview", "Training", "Curves & threshold", "Error analysis"])

    # ---------------- overview
    with t_over:
        if metrics is None:
            missing("metrics.csv")
        else:
            m = metrics
            if "split" in m.columns:                                          # keep the test rows
                m = m[m["split"].astype(str).str.lower() == "test"]
            if "rule" in m.columns:                                           # prefer the validation-chosen threshold row
                yo = m[m["rule"].astype(str).str.lower().str.startswith("youden")]
                m = yo if len(yo) else m
            # if m.empty:
            #     st.warning(f"No test rows found in metrics.csv. Columns found: {list(metrics.columns)}")
            # else:
            #     row = m.iloc[0]
            #     thr_v = pick(row, "threshold", "thr")
            #     st.subheader("Test-set performance" + (f" (threshold {thr_v:.3f})" if pd.notna(thr_v) else ""))
            #     lo, hi = pick(row, "auc_ci_low"), pick(row, "auc_ci_high")
            #     auc_help = f"95% bootstrap CI: {lo:.3f} to {hi:.3f}" if pd.notna(lo) and pd.notna(hi) else None
            #     lo, hi = pick(row, "f1_ci_low"), pick(row, "f1_ci_high")
            #     f1_help = f"95% bootstrap CI: {lo:.3f} to {hi:.3f}" if pd.notna(lo) and pd.notna(hi) else None
            #     r1 = st.columns(4)
            #     r1[0].metric("ROC-AUC", fmt(pick(row, "auc", "roc_auc")), help=auc_help)
            #     r1[1].metric("PR-AUC", fmt(pick(row, "pr_auc", "ap", "average_precision")))
            #     r1[2].metric("Sensitivity (TB recall)", fmt(pick(row, "sensitivity", "recall")))
            #     r1[3].metric("Specificity", fmt(pick(row, "specificity")))
            #     r2 = st.columns(4)
            #     r2[0].metric("Precision", fmt(pick(row, "precision")))
            #     r2[1].metric("F1", fmt(pick(row, "f1")), help=f1_help)
            #     r2[2].metric("Balanced accuracy", fmt(pick(row, "balanced_acc", "bal_acc", "balanced_accuracy")))
            #     r2[3].metric("MCC", fmt(pick(row, "mcc")))
            st.subheader("All metric rows")
            st.dataframe(metrics.round(4), use_container_width=True)
        if cfg:
            st.subheader("Training configuration")
            c = st.columns(5)
            c[0].metric("Input size", f"{cfg.get('img_size', '?')} px")
            c[1].metric("Best epoch", f"{cfg.get('best_epoch', '?')} of {cfg.get('epochs_run', '?')}")
            c[2].metric("Learning rate", cfg.get("lr", "?"))
            c[3].metric("Dropout", cfg.get("dropout", "?"))
            c[4].metric("Augmentation", "on" if cfg.get("augment") else "off")
            sizes = cfg.get("train_val_test")
            if sizes:
                st.caption(f"Images: train {sizes[0]:,} | validation {sizes[1]:,} | test {sizes[2]:,}")
            with st.expander("Full run_config.json"):
                st.json(cfg)
        st.caption("Architecture: grayscale input -> ResNet34 (frozen, ImageNet) -> Dense(256) -> Dense(128) -> Dense(1, sigmoid).")

    # ---------------- training
    with t_train:
        if log is None:
            missing("training_log.csv")
        else:
            log = log.copy()
            if "epoch" in log:
                log["epoch"] = log["epoch"] + 1                                  # CSVLogger counts epochs from 0
            else:
                log.insert(0, "epoch", range(1, len(log) + 1))
            if "val_pr_auc" in log:
                best = int(log["val_pr_auc"].idxmax()) + 1
                st.caption(f"Best epoch by validation PR-AUC: {best} ({log['val_pr_auc'].max():.4f})")
            pairs = [("loss", "Loss"), ("auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall", "Recall"),
                     ("precision", "Precision"), ("acc", "Accuracy")]
            cols = st.columns(2)
            for i, (k, title) in enumerate(pairs):
                if k in log and f"val_{k}" in log:
                    with cols[i % 2]:
                        st.markdown(f"**{title}**")
                        st.line_chart(log.set_index("epoch")[[k, f"val_{k}"]].rename(columns={k: "train", f"val_{k}": "validation"}))
            with st.expander("Training log table"):
                st.dataframe(log, use_container_width=True)

    # ---------------- curves and threshold
    with t_curves:
        if preds is None:
            missing("predictions.csv")
        elif need(preds, ["split", "label", "prob_tb"], "predictions.csv"):
            c1, c2 = st.columns([1, 2])
            split = c1.radio("Split", ["test", "val"], horizontal=True)
            thr = c2.slider("Decision threshold on P(TB)", 0.0, 1.0, float(cfg.get("threshold", 0.5)), 0.01)
            d = preds[preds["split"] == split]
            y, p = d["label"].values, d["prob_tb"].values
            if len(np.unique(y)) < 2:
                st.warning("This split has only one class, so curves cannot be drawn.")
            else:
                m = metrics_at(y, p, thr)
                k = st.columns(5)
                k[0].metric("Sensitivity", f"{m['sensitivity']:.3f}"); k[1].metric("Specificity", f"{m['specificity']:.3f}")
                k[2].metric("Precision", f"{m['precision']:.3f}"); k[3].metric("F1", f"{m['f1']:.3f}")
                k[4].metric("Accuracy", f"{m['accuracy']:.3f}")

                fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
                fpr, tpr, _ = roc_curve(y, p)
                ax[0].plot(fpr, tpr, label=f"AUC {roc_auc_score(y, p):.3f}"); ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
                ax[0].scatter(1 - m["specificity"], m["sensitivity"], c="red", zorder=5, label="selected threshold")
                ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC"); ax[0].legend()
                pr, rc, _ = precision_recall_curve(y, p)
                ax[1].plot(rc, pr, label=f"AP {average_precision_score(y, p):.3f}"); ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8)
                ax[1].scatter(m["sensitivity"], m["precision"], c="red", zorder=5)
                ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall"); ax[1].legend()
                plot_confusion(ax[2], m, f"Confusion matrix ({split}, threshold {thr:.2f})")
                show_fig(fig)

                fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
                for lab, col, name in [(0, "tab:blue", "Normal"), (1, "tab:red", "Tuberculosis")]:
                    ax[0].hist(p[y == lab], bins=30, alpha=0.5, density=True, color=col, label=name)
                ax[0].axvline(thr, color="k", ls="--"); ax[0].set_xlabel("P(TB)"); ax[0].set_title("Predicted probability by true class"); ax[0].legend()
                try:
                    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
                    ax[1].plot(mp, fr, marker="o", label=f"Brier {brier_score_loss(y, p):.3f}"); ax[1].plot([0, 1], [0, 1], "k--")
                    ax[1].set_xlabel("Mean predicted probability"); ax[1].set_ylabel("Observed TB fraction"); ax[1].legend()
                except ValueError:
                    ax[1].text(0.5, 0.5, "not enough data", ha="center")
                ax[1].set_title("Calibration")
                grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
                sweep = pd.DataFrame([metrics_at(y, p, t) for t in grid], index=grid)
                for col in ["sensitivity", "specificity", "precision", "f1"]:
                    ax[2].plot(sweep.index, sweep[col], label=col)
                ax[2].axvline(thr, color="k", ls="--"); ax[2].set_xlabel("threshold"); ax[2].set_title("Threshold sweep"); ax[2].legend()
                show_fig(fig)

    # ---------------- errors
    with t_err:
        mis = load_csv("misclassified_test.csv")
        if mis is None:
            missing("misclassified_test.csv")
        elif need(mis, ["error_type"], "misclassified_test.csv"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Misclassified test images", len(mis))
            c2.metric("False negatives (TB missed)", int((mis["error_type"] == "false_negative").sum()))
            c3.metric("False positives (false alarms)", int((mis["error_type"] == "false_positive").sum()))
            st.dataframe(mis, use_container_width=True, height=260)

        qs = load_csv("quality_stats.csv")
        if (preds is not None and qs is not None and "any_flag" in qs and "FILE NAME" in qs
                and all(c in preds.columns for c in ["split", "file", "pred", "label"])):
            te = preds[preds["split"] == "test"].merge(qs[["FILE NAME", "any_flag"]], left_on="file", right_on="FILE NAME", how="left")
            te["error"] = (te["pred"] != te["label"]).astype(int)
            tbl = te.groupby("any_flag")["error"].agg(error_rate="mean", images="size").round(3)
            tbl.index = tbl.index.map({True: "flagged by quality checks", False: "not flagged"}.get)
            st.subheader("Error rate vs image quality flags (test)")
            st.dataframe(tbl, use_container_width=True)

        e1, e2, e3 = st.tabs(["False negatives", "False positives", "Grad-CAM examples"])
        with e1:
            show_plot("errors_false_negatives.png")
        with e2:
            show_plot("errors_false_positives.png")
        with e3:
            show_plot("gradcam_examples.png")


# ================================================================= main
def main():
    st.set_page_config(page_title="TB Chest X-ray Classifier", page_icon="🫁", layout="wide")
    st.title("🫁 TB Chest X-ray Classifier")
    st.caption("Research and educational use only. Not a medical device and not a substitute for clinical diagnosis.")
    tab_pred, tab_eda, tab_res = st.tabs(["🔍 Predict", "📊 Data EDA & Image Analysis", "📈 Model Results"])
    with tab_pred:
        predict_tab()
    with tab_eda:
        eda_tab()
    with tab_res:
        results_tab()


if __name__ == "__main__":
    main()