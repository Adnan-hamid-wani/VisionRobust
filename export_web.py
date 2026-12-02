"""Export the paired checkpoints, attribution maps, and measured benchmark to a static site."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from visionrobust.gradcam import gradcam
from visionrobust.model import CLASSES, MEAN, STD, load_model, preprocess


class BrowserModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        features = self.model.features(x)
        # d(logit_k)/d(feature_cij) = FC[k,c] / (H*W).
        # Positive constant cancels after ReLU and min-max normalisation.
        maps = F.conv2d(features, self.model.fc.weight[:, :, None, None])
        return self.model.classify(features), maps


def export_model(path, target, image):
    model, _ = load_model(path)
    wrapper = BrowserModel(model).eval()
    x = preprocess(image)
    torch.onnx.export(wrapper, (x,), str(target), input_names=["image"],
                      output_names=["logits", "maps"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(str(target))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    logits, maps = session.run(None, {"image": x.numpy()})
    with torch.no_grad():
        expected = model(x).numpy()
    np.testing.assert_allclose(logits, expected, atol=2e-5, rtol=1e-4)
    predicted = logits[0].argmax()
    heatmap = np.maximum(maps[0, predicted], 0)
    heatmap -= heatmap.min()
    if heatmap.max():
        heatmap /= heatmap.max()
    np.testing.assert_allclose(heatmap, gradcam(model, image, target=predicted)[0], atol=2e-5)
    return {"class": CLASSES[predicted], "logits": logits[0].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--ort-assets", type=Path, required=True, help="Extracted onnxruntime-web npm package")
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.js", "corruptions.js"):
        shutil.copyfile(source / "web" / name, args.out / name)
    for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copyfile(args.ort_assets / "dist" / name, args.out / name)
    shutil.copyfile(args.ort_assets / "LICENSE", args.out / "ONNX-Runtime-LICENSE.txt")
    shutil.copyfile(args.ort_assets / "ThirdPartyNotices.txt", args.out / "ONNX-Runtime-THIRD-PARTY.txt")
    data = args.out / "data"
    data.mkdir(exist_ok=True)
    for name in ("samples.json", "summary.json", "metrics.json", "metrics.csv", "per_class.csv",
                 "per_class.json", "paired_deltas.csv", "cpu_latency.csv", "cpu_latency.json",
                 "failure_examples.json", "confusion_matrices.json"):
        shutil.copyfile(args.run / name, data / name)
    for name in ("experimental-report.md", "methodology.md", "deployment.md", "model-card.md"):
        shutil.copyfile(source / "docs" / name, data / name)
    shutil.copyfile(source / "VisionRobust_Colab.ipynb", data / "VisionRobust_Colab.ipynb")
    shutil.copytree(args.run / "examples", data / "examples", dirs_exist_ok=True)
    summary = json.loads((args.run / "summary.json").read_text())
    sample = json.loads((args.run / "samples.json").read_text())[0]
    first_image = args.run / "examples" / f'{sample["test_id"]}.png'
    img = cv2.cvtColor(cv2.imread(str(first_image)), cv2.COLOR_BGR2RGB)
    parity = {"test_id": sample["test_id"], "preprocess": {"mean": MEAN, "std": STD}, "models": {}}
    for item in summary["checkpoints"]:
        path = Path(item["path"])
        target = data / f'{item["variant"]}-{item["seed"]}.onnx'
        parity["models"][target.stem] = export_model(args.run / path, target, img)
    (data / "export_parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    print(f"Exported and checked {len(parity['models'])} ONNX models")


if __name__ == "__main__":
    main()
