"""Render the supplied run's measured results as Markdown and a Matplotlib figure."""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from visionrobust.corruptions import LABELS, LEVELS


def perc(value):
    return f"{value:.2%}"


def make_report(run, output):
    summary = json.loads((run / "summary.json").read_text())
    metrics = pd.read_csv(run / "metrics.csv")
    base, aug = summary["aggregate"]
    c = summary["comparison"]
    cfg = summary["config"]
    checkpoints = summary["checkpoints"]
    runs = summary["runs"]
    seed_text = ", ".join(str(seed) for seed in cfg["seeds"])
    status = "Preliminary CPU pilot" if summary["status"] == "preliminary" else "Full protocol"
    clean_delta = c["clean_accuracy_delta_pp"]
    corruption_delta = c["mean_corruption_accuracy_delta_pp"]
    lines = [
        "# VisionRobust experimental report", "", f"**Status** {status}.",
        "", "## Protocol", "",
        f"Each paired seed used {checkpoints[0]['train_samples']:,} training images, "
        f"{checkpoints[0]['validation_samples']:,} validation images, and "
        f"{summary['test_samples']:,} held-out test images per condition. Both variants "
        f"trained for {cfg['epochs']} epochs with width {cfg['width']}, batch size {cfg['batch_size']} "
        f"and initial SGD learning rate {cfg['learning_rate']}. Training seeds were {seed_text}. "
        "The corruption suite used seven families at five levels plus a clean reference.",
        "", "## Paired results", "",
        "| Model | Clean accuracy | Mean corruption accuracy |",
        "| --- | ---: | ---: |",
        f"| Baseline | {perc(base['clean_accuracy'])} | {perc(base['mean_corruption_accuracy'])} |",
        f"| Augmented | {perc(aug['clean_accuracy'])} | {perc(aug['mean_corruption_accuracy'])} |",
        f"| Augmented minus baseline | {clean_delta:+.2f} pp | {corruption_delta:+.2f} pp |",
        "",
        f"The relative changes were {c['clean_accuracy_relative_pct']:+.2f}% on clean images "
        f"and {c['mean_corruption_accuracy_relative_pct']:+.2f}% across the corrupted conditions.",
        "", "| Seed | Model | Clean accuracy | Mean corruption accuracy | Clean macro F1 | CPU median |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in runs:
        lines.append(f"| {row['seed']} | {row['variant'].title()} | {perc(row['clean_accuracy'])} | "
                     f"{perc(row['mean_corruption_accuracy'])} | {perc(row['clean_macro_f1'])} | "
                     f"{row['cpu_median_ms']:.3f} ms |")
    family = metrics[metrics.severity > 0].groupby(["corruption", "variant"]).accuracy.mean()
    lines.extend(["", "## Results by corruption", "",
                  "| Corruption | Baseline | Augmented | Difference |", "| --- | ---: | ---: | ---: |"])
    for kind in LEVELS:
        a, b = family[kind, "baseline"], family[kind, "augmented"]
        lines.append(f"| {LABELS[kind]} | {perc(a)} | {perc(b)} | {(b - a) * 100:+.2f} pp |")
    lines.extend(["", "The condition-level files include precision, recall, F1, confidence, "
                  "confusion matrices and relative and absolute changes. The latency file includes "
                  "hardware, two-thread batch-one forward timing and warmup details.",
                  f"See the [measured artifacts]({os.path.relpath(run / 'summary.json', output.parent)}) "
                  "for the checksums and run metadata.", "",
                  "## Interpretation and limitations", ""])
    if summary["status"] == "preliminary":
        lines.append("The pilot measures the combined effect of all seven targeted augmentations at "
                     "a short training budget. With two training seeds, it supports a descriptive "
                     "comparison. The held-out test subset is small, and performance on other "
                     "datasets or corruption families remains unmeasured. The experiment specified "
                     "no clean-accuracy non-inferiority margin. Confidence is uncalibrated and "
                     "Grad-CAM is qualitative.")
    else:
        lines.append("The experiment covers synthetic degradations and CIFAR-10 at a fixed budget. "
                     "Confidence is uncalibrated and Grad-CAM is qualitative.")
    lines += ["", "The next experiment should run the full protocol, add ablations of individual "
              "augmentation families and test corruptions outside the training suite. Increasing "
              "the number of training seeds would improve estimates of run-to-run variability.",
              "", "[Methodology](methodology.md) · [Model card](model-card.md)"]
    output.write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.6), sharex=True, sharey=True, layout="constrained")
    for kind, ax in zip(("all", *LEVELS), axes.flat):
        for variant, tone in (("baseline", "#325dbf"), ("augmented", "#13795b")):
            table = metrics[metrics.variant == variant]
            if kind != "all":
                table = table[table.corruption.isin(["clean", kind])]
            values = table.groupby("severity").accuracy.mean()
            ax.plot(values.index, 100 * values.values, color=tone, label=variant.title(), marker="o")
        ax.set_title(LABELS.get(kind, "All corruptions"), loc="left", fontsize=10)
        ax.set(ylim=(0, 100), xticks=range(6), xticklabels=["Clean", "1", "2", "3", "4", "5"])
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False, loc="upper right", fontsize=8)
    fig.suptitle(f"VisionRobust | {status} accuracy by severity", fontsize=15)
    fig.supxlabel("Corruption severity")
    fig.supylabel("Accuracy (%)")
    fig.savefig(output.with_name("robustness-curves.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/experimental-report.md"))
    args = parser.parse_args()
    make_report(args.run, args.output)
