"""Streamlit research workbench. Training is intentionally kept in train.py."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from visionrobust.corruptions import LABELS, LEVELS, corrupt, image_rng
from visionrobust.gradcam import gradcam, overlay
from visionrobust.model import CLASSES, load_model, probabilities

ROOT = Path(__file__).resolve().parent
RUN = Path(os.environ.get("VISIONROBUST_RUN", ROOT / "runs" / "pilot"))
NAMES = {"baseline": "Baseline", "augmented": "Augmented"}
COLORS = {"Baseline": "#6f97ff", "Augmented": "#67e4b6"}
NAV = ("Overview", "Interactive Vision Lab", "Robustness Benchmark", "Explainability Lab",
       "Failure Analysis", "Research Report", "Reproducibility")

st.set_page_config(page_title="VisionRobust", page_icon="◈", layout="wide")
torch.set_num_threads(max(1, min(4, int(os.environ.get("VISIONROBUST_THREADS", "2")))))
cv2.setNumThreads(1)


@st.cache_data
def read_artifact(path, version):
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return pd.read_csv(path)


@st.cache_resource
def cached_model(path, version):
    return load_model(path)[0]


def artifact(name):
    path = RUN / name
    return read_artifact(str(path), path.stat().st_mtime_ns)


def model_pair(seed):
    result = {}
    for variant in NAMES:
        path = RUN / f"seed_{seed}" / f"{variant}.pt"
        result[variant] = cached_model(str(path), path.stat().st_mtime_ns)
    return result


def example_image(test_id, suffix=""):
    with Image.open(RUN / "examples" / f"{test_id}{suffix}.png") as image:
        return np.asarray(image.convert("RGB")).copy()


def show_image(image, caption=None):
    st.image(cv2.resize(image, (256, 256), interpolation=cv2.INTER_NEAREST),
             caption=caption, width="stretch")


def fmt_accuracy(value):
    return f"{value:.2%}"


def stats_header(summary):
    a, b = summary["aggregate"]
    comp = summary["comparison"]
    st.markdown("#### Paired benchmark")
    cols = st.columns(4)
    for col, row in zip(cols[:2], (a, b)):
        col.metric(f'{NAMES[row["variant"]]} clean accuracy', fmt_accuracy(row["clean_accuracy"]))
    cols[2].metric("Augmented corruption accuracy", fmt_accuracy(b["mean_corruption_accuracy"]),
                   f'{comp["mean_corruption_accuracy_delta_pp"]:+.2f} pp vs baseline')
    cols[3].metric("Test images per condition", f'{summary["test_samples"]:,}',
                   f'{summary["conditions"]} conditions', delta_color="off")


def overview(summary):
    st.markdown(
        "<section class='vr-hero'><p>CIFAR-10 RESEARCH WORKBENCH</p>"
        "<h1>What changes when<br>the image degrades?</h1>"
        "<div>Compare two ResNet-18 classifiers trained under a matched protocol. "
        "Inspect their predictions and the regions that contribute to them.</div></section>",
        unsafe_allow_html=True,
    )
    if summary:
        stats_header(summary)
    st.markdown("### Experimental design")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("**Train a matched pair**")
        st.write("Split the official training set into training and validation partitions. "
                 "Train one baseline and one model with additional targeted corruptions.")
    with cols[1]:
        st.markdown("**Evaluate shared views**")
        st.write("Apply seven image degradations at five severities to the same held-out "
                 "test images and measure how each model changes.")
    with cols[2]:
        st.markdown("**Inspect model behavior**")
        st.write("Compare clean and degraded predictions and use Grad-CAM to examine "
                 "spatial attribution for a specific predicted class.")


def get_images(summary):
    source, controls = st.columns([1, 1])
    with source:
        mode = st.radio("Image source", ("CIFAR-10 sample", "Upload image"), horizontal=True)
        samples = artifact("samples.json")
        if mode == "CIFAR-10 sample":
            sample = st.selectbox("Official test sample", samples,
                                  format_func=lambda row: f"{row['truth']} · #{row['test_id']}")
            idx = sample["test_id"]
            original = example_image(idx)
            st.caption(f"Ground truth · {sample['truth']}")
        else:
            uploaded = st.file_uploader("Choose a JPEG, PNG, or WebP", type=["jpg", "jpeg", "png", "webp"])
            if not uploaded:
                return None
            if uploaded.size > 10 * 1024**2:
                st.error("Choose an image smaller than 10 MB.")
                return None
            try:
                with Image.open(uploaded) as image:
                    if image.width * image.height > 20_000_000:
                        st.error("Choose an image smaller than 20 megapixels.")
                        return None
                    original = np.asarray(ImageOps.exif_transpose(image).convert("RGB").resize(
                        (32, 32), Image.Resampling.BILINEAR
                    )).copy()
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                st.error("This file could not be read as an image.")
                return None
            idx = 0
    with controls:
        kind = st.selectbox("Image condition", list(LABELS), index=1, format_func=LABELS.get)
        level = 0 if kind == "clean" else st.slider("Severity", 1, 5, 3)
        seed = st.selectbox("Training seed", summary["config"]["seeds"])
        corrupt_seed = st.number_input("Corruption seed", min_value=0, max_value=2**32 - 1,
                                       value=summary["config"]["corruption_seed"])
    changed = corrupt(original, kind, level, image_rng(int(corrupt_seed), idx))
    return original, changed, seed, kind, level


def prediction_line(probs):
    p = int(np.argmax(probs))
    return f"{CLASSES[p].title()} · {probs[p]:.1%}"


def vision_lab(summary, cam=False):
    st.header("Explainability Lab" if cam else "Interactive Vision Lab")
    st.caption("Both classifiers output exactly ten CIFAR-10 categories. Images from outside "
               "those categories still receive a label and confidence score.")
    images = get_images(summary)
    if images is None:
        return
    original, changed, seed, kind, level = images
    pair = model_pair(seed)
    st.divider()
    cols = st.columns(2)
    for col, image, title in zip(cols, (original, changed), ("Clean input", LABELS[kind])):
        with col:
            st.subheader(title)
            show_image(image, "32 × 32 model input")
    if cam:
        st.markdown("### Grad-CAM overlays")
        st.caption("Grad-CAM gives a qualitative view of spatial contributions to a model logit. "
                   "It cannot establish causal reasoning or prediction correctness. The final "
                   "feature maps are 4 × 4 and are enlarged for display.")
    for variant, model in pair.items():
        st.markdown(f"#### {NAMES[variant]}")
        cols = st.columns(2)
        if cam:
            for col, image in zip(cols, (original, changed)):
                map_, probs, _ = gradcam(model, image)
                with col:
                    st.metric("Predicted class", prediction_line(probs))
                    show_image(overlay(image, map_))
        else:
            for col, probs in zip(cols, probabilities(model, np.stack([original, changed]))):
                with col:
                    st.metric("Predicted class", prediction_line(probs))
                    order = np.argsort(probs)[-3:][::-1]
                    st.caption(" · ".join(f"{CLASSES[i]} {probs[i]:.0%}" for i in order))


def benchmark(summary):
    st.header("Robustness Benchmark")
    raw = artifact("metrics.csv")
    view = st.selectbox("Training run", ["Across seeds"] + summary["config"]["seeds"],
                        format_func=lambda x: x if isinstance(x, str) else f"Seed {x}")
    if view != "Across seeds":
        raw = raw[raw["seed"] == view]
    raw = raw.copy()
    raw["Model"] = raw["variant"].map(NAMES)
    st.subheader("Accuracy by severity")
    kind = st.selectbox("Corruption", ["All corruptions"] + list(LEVELS),
                        format_func=lambda x: LABELS.get(x, x))
    if kind == "All corruptions":
        chart = raw
    else:
        chart = raw[raw["corruption"].isin(["clean", kind])]
    avg = chart.groupby(["Model", "severity"], as_index=False)["accuracy"].mean()
    fig = px.line(avg, x="severity", y="accuracy", color="Model", markers=True,
                  color_discrete_map=COLORS, labels={"severity": "Severity", "accuracy": "Accuracy"})
    fig.update_layout(height=380, margin=dict(l=30, r=16, t=20, b=24))
    fig.update_xaxes(tickmode="array", tickvals=list(range(6)),
                     ticktext=["Clean", "1", "2", "3", "4", "5"])
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    st.caption(f'{summary["test_samples"]:,} official test samples per condition. Severity 0 is clean. '
               "The pooled curve weights each corruption equally at each severity.")

    metrics = raw.assign(Condition=raw["corruption"].map(LABELS))
    st.subheader("Condition metrics")
    st.dataframe(metrics[["seed", "Model", "Condition", "severity", "n", "accuracy",
                          "macro_precision", "macro_recall", "macro_f1", "mean_confidence",
                          "change_from_clean_pp", "relative_change_from_clean_pct"]],
                 hide_index=True, width="stretch")
    st.download_button("Download condition metrics CSV", (RUN / "metrics.csv").read_bytes(), "metrics.csv")
    st.download_button("Download paired changes CSV", (RUN / "paired_deltas.csv").read_bytes(),
                       "paired_deltas.csv")

    st.subheader("Per-class performance")
    controls = st.columns(3)
    seed = controls[0].selectbox("Seed", summary["config"]["seeds"], key="matrix_seed")
    variant = controls[1].selectbox("Model", list(NAMES), format_func=NAMES.get)
    condition = controls[2].selectbox("Condition and severity", [(k, 0 if k == "clean" else s)
        for k in LABELS for s in (range(1) if k == "clean" else range(1, 6))],
        format_func=lambda item: f"{LABELS[item[0]]} · {item[1]}")
    row = next(row for row in artifact("confusion_matrices.json") if
               (row["seed"], row["variant"], row["corruption"], row["severity"]) ==
               (seed, variant, *condition))
    matrix = go.Figure(go.Heatmap(z=row["matrix"], x=CLASSES, y=CLASSES,
                                 colorscale="Blues", texttemplate="%{z}"))
    matrix.update_layout(height=475, xaxis_title="Predicted", yaxis_title="True")
    matrix.update_yaxes(autorange="reversed")
    classes = artifact("per_class.csv")
    match = classes[(classes["seed"] == seed) & (classes["variant"] == variant) &
                    (classes["corruption"] == condition[0]) & (classes["severity"] == condition[1])]
    st.plotly_chart(matrix, width="stretch")
    st.dataframe(match[["class_name", "precision", "recall", "f1", "support"]], hide_index=True)
    st.subheader("CPU inference latency")
    st.dataframe(artifact("cpu_latency.csv"), hide_index=True, width="stretch")


def failure_analysis(summary):
    st.header("Failure Analysis")
    st.caption("Each example comes from a recorded prediction change on the official test set. "
               "Selected examples illustrate individual outcomes. Use the benchmark for frequency and accuracy.")
    records = artifact("failure_examples.json")
    if not records:
        st.info("No prediction changes were recorded in this evaluation.")
        return
    seed = st.selectbox("Seed", summary["config"]["seeds"])
    available = [row for row in records if row["seed"] == seed]
    if not available:
        st.info("No prediction changes were recorded for this seed.")
        return
    category = st.selectbox("Outcome", list(dict.fromkeys(row["category"] for row in available)),
                            format_func=str.capitalize)
    options = [row for row in available if row["category"] == category]
    row = st.selectbox("Case", options, format_func=lambda r:
                       f"{LABELS[r['corruption']]} · severity {r['severity']} · test #{r['test_id']}")
    st.markdown(f'**Ground truth · {row["truth"]}**')
    original, changed = st.columns(2)
    with original:
        st.subheader("Clean input")
        show_image(example_image(row["test_id"]))
    with changed:
        st.subheader("Corrupted input")
        show_image(example_image(row["test_id"], f"-{row['corruption']}-{row['severity']}"))
    st.table([{"Model": name, "Clean prediction": f"{row[v + '_clean']} "
              f"({row[v + '_clean_confidence']:.1%})", "Corrupted prediction":
              f"{row[v + '_corrupted']} ({row[v + '_corrupted_confidence']:.1%})"}
              for v, name in NAMES.items()])


def research_report(summary):
    st.header("Research Report")
    if summary:
        stats_header(summary)
        comparison = summary["comparison"]
        st.write(f'The augmented model changed mean corruption accuracy by '
                 f'**{comparison["mean_corruption_accuracy_delta_pp"]:+.2f} pp** and clean accuracy '
                 f'by **{comparison["clean_accuracy_delta_pp"]:+.2f} pp** relative to the baseline.')
        st.dataframe(pd.DataFrame(summary["runs"]), hide_index=True, width="stretch")
    for filename in ("experimental-report.md", "methodology.md"):
        path = ROOT / "docs" / filename
        if path.exists():
            with st.expander(filename.removesuffix(".md").replace("-", " ").title(),
                             expanded=filename == "experimental-report.md"):
                st.markdown(path.read_text())


def reproducibility(summary):
    st.header("Reproducibility")
    st.write("CIFAR-10 has 50,000 official training and 10,000 official test images. "
             "The paired experiment never uses the official test set to fit weights "
             "or select checkpoint epochs.")
    if summary:
        st.json(summary["config"], expanded=True)
        st.download_button("Download experiment manifest", (RUN / "summary.json").read_bytes(),
                           "summary.json")
    st.code("python train.py --config configs/full.json --out runs/full --device cuda --amp --workers 2\n"
            "python evaluate.py --config configs/full.json --run runs/full --device cuda\n"
            "VISIONROBUST_RUN=runs/full streamlit run app.py", language="bash")
    source = os.environ.get("VISIONROBUST_REPO_URL")
    if source:
        st.link_button("Source repository", source)
    notebook = ROOT / "VisionRobust_Colab.ipynb"
    if notebook.exists():
        st.download_button("Download Colab notebook", notebook.read_bytes(), notebook.name)
    st.link_button("Official CIFAR-10 dataset", "https://www.cs.toronto.edu/~kriz/cifar.html")


st.markdown("""
<style>
.vr-hero {padding:clamp(1.4rem,4vw,3.5rem); margin:0.6rem 0 1.25rem; border:1px solid #294657;
 border-radius:1.2rem; background:radial-gradient(ellipse at 85% 10%,#174a4e 0%,transparent 62%),#121f2b;}
.vr-hero p {font-size:.82rem; letter-spacing:.15em; color:#7ee4be; font-weight:700;}
.vr-hero h1 {font-size:clamp(2rem,5vw,4.2rem);line-height:1.04;padding:0.15rem 0 1rem;color:#f3f7fb;}
.vr-hero div {font-size:1.06rem; color:#b6c8d8; max-width:41rem}
[data-testid="stMetric"] {border:1px solid #293948;background:#141f2b;border-radius:.8rem;padding:.85rem;}
[data-testid="stHeader"] {background:#101822d9;}
</style>
""", unsafe_allow_html=True)
st.markdown("## ◈ VisionRobust")
manifest_file = RUN / "summary.json"
summary = artifact("summary.json") if manifest_file.exists() else None
if summary:
    stage = "Preliminary pilot" if summary["status"] == "preliminary" else "Completed protocol"
    runs = len(summary["config"]["seeds"])
    st.caption(f'{stage} · {runs} training seed{"s" if runs != 1 else ""} · '
               f'{summary["test_samples"]:,} test images per condition')
else:
    st.warning("No completed evaluation artifacts were found. Run training and evaluation, then set "
               "VISIONROBUST_RUN to the resulting folder to enable experiments and inference.")
page = st.radio("Section", NAV, horizontal=True, label_visibility="collapsed")
if page == "Overview":
    overview(summary)
elif page == "Research Report":
    research_report(summary)
elif page == "Reproducibility":
    reproducibility(summary)
elif summary:
    if page == "Interactive Vision Lab":
        vision_lab(summary)
    elif page == "Explainability Lab":
        vision_lab(summary, cam=True)
    elif page == "Robustness Benchmark":
        benchmark(summary)
    elif page == "Failure Analysis":
        failure_analysis(summary)
