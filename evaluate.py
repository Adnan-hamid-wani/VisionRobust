"""Evaluate paired model checkpoints against shared, seeded official test views."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from visionrobust.corruptions import CONDITIONS, corrupt, image_rng
from visionrobust.data import dataset, index_digest, stratified_subset
from visionrobust.model import CLASSES, load_model, preprocess, probabilities

VARIANTS = ("baseline", "augmented")


def save_csv(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)


def save_json(folder, name, data):
    (folder / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def describe_predictions(y, pred, confidence):
    labels = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0
    )
    stats = {
        "accuracy": float(np.mean(y == pred)), "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)), "macro_f1": float(np.mean(f1)),
        "mean_confidence": float(np.mean(confidence)), "n": len(y),
    }
    return stats, [
        dict(class_name=name, precision=float(precision[i]), recall=float(recall[i]),
             f1=float(f1[i]), support=int(support[i])) for i, name in enumerate(CLASSES)
    ], confusion_matrix(y, pred, labels=labels)


def exactly_paired(models, data, ids, labels, config, seed, device, batch_size):
    images = data.data[ids]
    metrics, per_class, matrices, failures = [], [], [], []
    clean = {}
    for kind, level in CONDITIONS:
        condition = images if kind == "clean" else np.stack([
            corrupt(img, kind, level, image_rng(config["corruption_seed"], int(idx)))
            for img, idx in zip(images, ids, strict=True)
        ])
        predictions = {}
        for variant, (model, _) in models.items():
            probs = np.concatenate([
                probabilities(model, condition[i:i + batch_size], device)
                for i in range(0, len(condition), batch_size)
            ])
            pred, confidence = probs.argmax(1), probs.max(1)
            predictions[variant] = (pred, confidence)
            key = dict(seed=seed, variant=variant, corruption=kind, severity=level)
            stats, classes, matrix = describe_predictions(labels, pred, confidence)
            if kind == "clean":
                clean[variant] = (pred, confidence, stats["accuracy"])
            clean_acc = clean[variant][2]
            delta = stats["accuracy"] - clean_acc
            metrics.append(key | stats | {"change_from_clean_pp": delta * 100,
                                           "relative_change_from_clean_pct":
                                               delta * 100 / clean_acc if clean_acc else None})
            per_class.extend([key | row for row in classes])
            matrices.append(key | {"matrix": matrix.tolist()})
        if kind == "clean":
            continue
        a_clean, a_clean_conf, _ = clean["baseline"]
        b_clean, b_clean_conf, _ = clean["augmented"]
        a, a_conf = predictions["baseline"]
        b, b_conf = predictions["augmented"]
        a_dropped = (a_clean == labels) & (a != labels)
        b_dropped = (b_clean == labels) & (b != labels)
        groups = {
            "augmentation helps": a_dropped & (b == labels),
            "augmentation hurts": b_dropped & (a == labels),
            "both degrade": a_dropped & b_dropped,
            "other prediction flip": ((a != a_clean) | (b != b_clean)),
        }
        used = set()
        for category, mask in groups.items():
            candidates = [i for i in np.flatnonzero(mask) if i not in used]
            if candidates:
                i = candidates[0]
                used.add(i)
                failures.append({
                    "seed": seed, "corruption": kind, "severity": level, "category": category,
                    "test_id": int(ids[i]), "truth": CLASSES[labels[i]],
                    "baseline_clean": CLASSES[a_clean[i]], "baseline_corrupted": CLASSES[a[i]],
                    "augmented_clean": CLASSES[b_clean[i]], "augmented_corrupted": CLASSES[b[i]],
                    "baseline_clean_confidence": float(a_clean_conf[i]),
                    "baseline_corrupted_confidence": float(a_conf[i]),
                    "augmented_clean_confidence": float(b_clean_conf[i]),
                    "augmented_corrupted_confidence": float(b_conf[i]),
                })
    return metrics, per_class, matrices, failures


@torch.inference_mode()
def cpu_latency(path, images, threads, repeats=100):
    model, _ = load_model(path)
    inputs = preprocess(images[:16])
    for i in range(20):
        model(inputs[i % len(inputs):i % len(inputs) + 1])
    times = []
    for i in range(repeats):
        x = inputs[i % len(inputs):i % len(inputs) + 1]
        start = perf_counter_ns()
        model(x)
        times.append((perf_counter_ns() - start) / 1_000_000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(np.mean(times)), "measurements": repeats, "warmup_calls": 20,
            "threads": threads, "batch_size": 1, "scope": "forward pass only",
            "platform": platform.platform(), "processor": processor_name()}


def processor_name():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def load_pair(run, seed, config, device):
    pair = {
        variant: load_model(run / f"seed_{seed}" / f"{variant}.pt", device)
        for variant in VARIANTS
    }
    a, b = [value[1] for value in pair.values()]
    for key in ("initial_sha256", "train_ids_sha256", "validation_ids_sha256",
                "train_samples", "validation_samples", "amp", "training_device"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched training pair for seed {seed}: {key}")
    protocol = {key: value for key, value in config.items() if key != "seeds"}
    for variant, (_, ckpt) in pair.items():
        trained = {key: value for key, value in ckpt["config"].items() if key != "seeds"}
        if ckpt["seed"] != seed or ckpt["variant"] != variant or trained != protocol:
            raise ValueError(f"Checkpoint metadata mismatch: {variant}, seed {seed}")
    return pair


def describe_runs(metrics, latency, config):
    result = []
    for seed in config["seeds"]:
        for variant in VARIANTS:
            rows = [r for r in metrics if r["seed"] == seed and r["variant"] == variant]
            clean = next(r for r in rows if r["corruption"] == "clean")
            mean = float(np.mean([r["accuracy"] for r in rows if r["corruption"] != "clean"]))
            delta = mean - clean["accuracy"]
            result.append({
                "seed": seed, "variant": variant, "clean_accuracy": clean["accuracy"],
                "mean_corruption_accuracy": mean, "corruption_change_pp": 100 * delta,
                "relative_corruption_change_pct": 100 * delta / clean["accuracy"]
                if clean["accuracy"] else None,
                "clean_macro_precision": clean["macro_precision"],
                "clean_macro_recall": clean["macro_recall"], "clean_macro_f1": clean["macro_f1"],
                "clean_mean_confidence": clean["mean_confidence"],
                "mean_corrupted_confidence": float(np.mean([r["mean_confidence"] for r in rows
                                                          if r["corruption"] != "clean"])),
                "cpu_median_ms": next(r["median_ms"] for r in latency
                                      if r["seed"] == seed and r["variant"] == variant),
            })
    aggregate = []
    for variant in VARIANTS:
        rows = [r for r in result if r["variant"] == variant]
        item = {"variant": variant, "runs": len(rows)}
        for key in ("clean_accuracy", "mean_corruption_accuracy"):
            values = [r[key] for r in rows]
            item[key] = float(np.mean(values))
            item[f"{key}_sample_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        aggregate.append(item)
    a, b = aggregate
    comparison = {}
    for key in ("clean_accuracy", "mean_corruption_accuracy"):
        delta = b[key] - a[key]
        comparison[f"{key}_delta_pp"] = round(100 * delta, 10)
        comparison[f"{key}_relative_pct"] = 100 * delta / a[key] if a[key] else None
    paired = []
    for seed in config["seeds"]:
        for kind, severity in CONDITIONS:
            a, b = [next(r["accuracy"] for r in metrics if r["seed"] == seed
                        and r["variant"] == v and r["corruption"] == kind and r["severity"] == severity)
                    for v in VARIANTS]
            paired.append(dict(seed=seed, corruption=kind, severity=severity,
                               accuracy_delta_pp=(b - a) * 100,
                               relative_accuracy_delta_pct=(b - a) * 100 / a if a else None))
    return result, aggregate, comparison, paired


def bundle_examples(run, data, ids, labels, failures, seed):
    root = run / "examples"
    root.mkdir(exist_ok=True)
    picked = [int(i) for label in range(len(CLASSES)) for i in ids[labels == label][:3]]
    for idx in sorted(set(picked) | {row["test_id"] for row in failures}):
        rgb = data.data[idx]
        cv2.imwrite(str(root / f"{idx}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    initial_samples = [{"test_id": idx, "truth": CLASSES[data.targets[idx]]} for idx in picked]
    save_json(run, "samples", initial_samples)
    for row in failures:
        idx, kind, level = row["test_id"], row["corruption"], row["severity"]
        target = root / f"{idx}-{kind}-{level}.png"
        if not target.exists():
            changed = corrupt(data.data[idx], kind, level, image_rng(seed, idx))
            cv2.imwrite(str(target), cv2.cvtColor(changed, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    config = json.loads(args.config.read_text())
    pairs = {seed: load_pair(args.run, seed, config, args.device) for seed in config["seeds"]}
    data = dataset(args.data, train=False)
    ids = stratified_subset(np.arange(len(data)), data.targets, config["test_limit"],
                            config["sample_seed"])
    labels = np.asarray(data.targets)[ids]
    metrics, classes, matrices, failures, latency, checkpoints = [], [], [], [], [], []
    for seed, pair in pairs.items():
        print(f"Evaluating seed {seed}: {len(ids)} test images × {len(CONDITIONS)} conditions", flush=True)
        m, c, x, f = exactly_paired(pair, data, ids, labels, config, seed, args.device, args.batch_size)
        metrics.extend(m)
        classes.extend(c)
        matrices.extend(x)
        failures.extend(f)
        for variant, (_, checkpoint) in pair.items():
            relative = f"seed_{seed}/{variant}.pt"
            path = args.run / relative
            latency.append({"seed": seed, "variant": variant} |
                           cpu_latency(path, data.data[ids[:16]], args.threads))
            checkpoints.append({k: v for k, v in checkpoint.items() if k not in ("state_dict", "history")}
                               | {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    summaries, aggregate, comparison, paired = describe_runs(metrics, latency, config)
    bundle_examples(args.run, data, ids, labels, failures, config["corruption_seed"])
    test_rows = [{"test_id": int(i), "truth": CLASSES[y]} for i, y in zip(ids, labels, strict=True)]
    for name, rows in (("metrics", metrics), ("per_class", classes), ("failure_examples", failures),
                       ("cpu_latency", latency), ("run_summary", summaries), ("paired_deltas", paired),
                       ("test_indices", test_rows)):
        save_csv(args.run, name, rows)
        save_json(args.run, name, rows)
    save_json(args.run, "confusion_matrices", matrices)
    counts = []
    for row in matrices:
        key = {k: v for k, v in row.items() if k != "matrix"}
        counts.extend(key | {"truth": CLASSES[i], "prediction": CLASSES[j], "count": count}
                      for i, values in enumerate(row["matrix"]) for j, count in enumerate(values))
    save_csv(args.run, "confusion_matrices", counts)
    manifest = {
        "schema": 1, "status": "preliminary" if config["stage"] == "pilot" else "completed",
        "config": config, "test_samples": len(ids), "test_ids_sha256": index_digest(ids),
        "conditions": len(CONDITIONS), "checkpoints": checkpoints, "runs": summaries,
        "aggregate": aggregate, "comparison": comparison, "classes": CLASSES,
        "evaluation_device": args.device, "opencv_version": cv2.__version__,
        "numpy_version": np.__version__, "torch_version": str(torch.__version__),
    }
    save_json(args.run, "summary", manifest)
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
