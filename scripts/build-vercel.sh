#!/bin/sh
set -eu

build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
python3 -m venv "$build_dir/venv"
python="$build_dir/venv/bin/python"
"$python" -m pip install --disable-pip-version-check --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' \
    'opencv-python-headless==4.11.0.86' 'numpy==2.3.5' 'Pillow==12.3.0' \
    -r requirements-export.txt

npm pack onnxruntime-web@1.23.2 --cache "$build_dir/npm-cache" --pack-destination "$build_dir"
tar -xzf "$build_dir/onnxruntime-web-1.23.2.tgz" -C "$build_dir"
"$python" - "$build_dir/package" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfile
import sys

target = Path(sys.argv[1])
for name in ("LICENSE", "ThirdPartyNotices.txt"):
    source = next(path for path in distribution("onnxruntime").files
                  if str(path) == f"onnxruntime/{name}")
    copyfile(source.locate(), target / name)
PY

"$python" export_web.py --run runs/pilot --out dist \
    --ort-assets "$build_dir/package" --site-url https://visionrobust.vercel.app/
git archive --format=zip --prefix=VisionRobust/ -o dist/data/VisionRobust-source.zip HEAD
