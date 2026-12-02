import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from evaluate import load_pair
from export_web import BrowserModel
from visionrobust.corruptions import CONDITIONS, corrupt, image_rng
from visionrobust.data import TrainingView, stratified_subset, training_indices
from visionrobust.gradcam import gradcam, overlay
from visionrobust.model import CifarResNet18, preprocess, probabilities

PILOT = Path(__file__).resolve().parents[1] / "runs" / "pilot"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((PILOT / "summary.json").read_text())


@pytest.fixture(scope="module")
def pair(manifest):
    return load_pair(PILOT, manifest["config"]["seeds"][0], manifest["config"], "cpu")


@pytest.mark.parametrize("kind,severity", CONDITIONS)
def test_corruptions_preserve_input_and_are_reproducible(kind, severity):
    source = image_rng(12).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    original = source.copy()
    first = corrupt(source, kind, severity, image_rng(7, 29))
    second = corrupt(source, kind, severity, image_rng(7, 29))
    assert first.shape == source.shape and first.dtype == np.uint8
    assert not np.shares_memory(first, source)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(source, original)


def test_invalid_corruption_inputs():
    source = np.zeros((32, 32, 3), dtype=np.uint8)
    for name, severity in (("noise", 0), ("blur", 6), ("unknown", 1), ("clean", 1)):
        with pytest.raises(ValueError):
            corrupt(source, name, severity)
    with pytest.raises(ValueError):
        corrupt(source[0], "clean", 0)


def test_train_validation_split_is_stratified_and_disjoint():
    labels = np.repeat(np.arange(10), 100)
    train, val = training_indices(labels, 100, 2026, 400)
    train2, val2 = training_indices(labels, 100, 2026, 400)
    assert len(train) == 400 and len(val) == 100
    assert not set(train) & set(val)
    assert np.bincount(labels[train]).tolist() == [40] * 10
    assert np.bincount(labels[val]).tolist() == [10] * 10
    np.testing.assert_array_equal(train, train2)
    np.testing.assert_array_equal(val, val2)
    test = stratified_subset(np.arange(1000), labels, 200, 139)
    assert np.bincount(labels[test]).tolist() == [20] * 10


def test_training_views_are_repeatable_across_worker_order():
    img = image_rng(9).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    view = TrainingView(img, [0, 1], np.arange(2), seed=42, probability=1, max_severity=3)
    view.epoch = 4
    first, label = view[0]
    view[1]
    second, _ = view[0]
    assert label == 0
    np.testing.assert_array_equal(first, second)
    view.epoch = 5
    assert not np.array_equal(first, view[0][0])


@pytest.mark.parametrize("width", [16, 64])
def test_resnet_cifar_shape(width):
    model = CifarResNet18(width).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert model.features(x).shape == (2, 8 * width, 4, 4)
        assert model(x).shape == (2, 10)


def test_checkpoint_provenance_and_measurements(manifest):
    for checkpoint in manifest["checkpoints"]:
        assert hashlib.sha256((PILOT / checkpoint["path"]).read_bytes()).hexdigest() == checkpoint["sha256"]
    rows = pd.read_csv(PILOT / "metrics.csv")
    samples = pd.read_csv(PILOT / "test_indices.csv")
    assert samples.test_id.nunique() == manifest["test_samples"]
    assert len(rows) == 2 * len(manifest["config"]["seeds"]) * len(CONDITIONS)
    assert rows.n.eq(manifest["test_samples"]).all()
    for stats in manifest["aggregate"]:
        part = rows[rows.variant == stats["variant"]]
        assert stats["clean_accuracy"] == pytest.approx(part[part.severity == 0].accuracy.mean())
        assert stats["mean_corruption_accuracy"] == pytest.approx(part[part.severity > 0].accuracy.mean())


@pytest.mark.parametrize("variant", ["baseline", "augmented"])
def test_gradcam_and_browser_attribution_agree(pair, variant):
    image = np.asarray(Image.open(next((PILOT / "examples").glob("*.png"))).convert("RGB"))
    model = pair[variant][0]
    cam, probs, target = gradcam(model, image)
    with torch.no_grad():
        logits, maps = BrowserModel(model)(preprocess(image))
        expected = maps[0, target].relu().numpy()
        expected -= expected.min()
        if expected.max():
            expected /= expected.max()
    assert cam.shape == (4, 4) and overlay(image, cam).shape == image.shape
    assert probs.sum() == pytest.approx(1.0)
    assert target == int(logits[0].argmax())
    np.testing.assert_allclose(cam, expected, atol=2e-6)
    np.testing.assert_allclose(probs, probabilities(model, image)[0], atol=1e-6)


def test_failure_record_matches_real_predictions(pair):
    failures = json.loads((PILOT / "failure_examples.json").read_text())
    for category in ("augmentation helps", "augmentation hurts", "both degrade"):
        r = next(row for row in failures if row["seed"] == 42 and row["category"] == category)
        test_id, k, severity = r["test_id"], r["corruption"], r["severity"]
        paths = [PILOT / "examples" / f"{test_id}{suffix}.png" for suffix in ("", f"-{k}-{severity}")]
        imgs = np.stack([np.asarray(Image.open(path).convert("RGB")) for path in paths])
        from visionrobust.model import CLASSES
        for variant, (model, _) in pair.items():
            outputs = probabilities(model, imgs)
            for view, output in zip(("clean", "corrupted"), outputs):
                assert CLASSES[output.argmax()] == r[f"{variant}_{view}"]
                assert float(output.max()) == pytest.approx(r[f"{variant}_{view}_confidence"], abs=2e-6)
