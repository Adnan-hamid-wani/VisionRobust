# VisionRobust

**Robustness and Interpretability in Image Classification**
Adnan Hamid Wani

VisionRobust is a research workbench for comparing how paired CIFAR-10 ResNet-18 classifiers respond to image degradation. It includes a Streamlit dashboard, a static ONNX Runtime Web deployment, reproducible training and evaluation scripts, four fully trained pilot checkpoints, measured results, and a GPU Colab notebook for the full protocol.

The shipped experiment is a **preliminary CPU pilot** using two paired training seeds, 6,000 training images, 1,000 validation images and 400 official test images per condition. Each model uses a width-16 CIFAR ResNet-18 and trains for six epochs. The full protocol expands to width 64, 80 epochs, three seeds and the entire official test set. Full-protocol results are pending.

## Verified pilot results

| Model | Clean accuracy | Mean corruption accuracy |
| --- | ---: | ---: |
| Baseline | 57.38% | 44.13% |
| Targeted augmentation | 56.00% | 47.59% |
| Augmented minus baseline | −1.38 pp | +3.46 pp |

Each cell averages two training seeds. Mean corruption accuracy averages seven corruption types and five severity levels. Both seed pairs showed higher mean corruption accuracy and lower clean accuracy after augmentation. The small held-out subset, the short budget and the shared corruption families limit the comparison. [Experimental report](docs/experimental-report.md) · [Experiment manifest](runs/pilot/summary.json)

## Run the dashboard

Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens with the shipped pilot artifacts and requires no CIFAR archive download or training. Select an official test image or upload an image, apply one of seven degradations, compare the two model predictions, and inspect Grad-CAM overlays. The ten output classes are fixed to CIFAR-10. The benchmark includes condition curves, per-class metrics, confusion matrices, confidence and measured CPU latency. The failure view uses recorded outcomes rather than a prediction simulator.

## Reproduce or extend the experiment

```bash
python train.py --config configs/pilot.json --out runs/reproduced-pilot
python evaluate.py --config configs/pilot.json --run runs/reproduced-pilot
VISIONROBUST_RUN=runs/reproduced-pilot streamlit run app.py
python -m pip install -r requirements-export.txt pytest
python -m pytest -q
```

The dataset downloads to `data/` on first use. A copy of the official Python archive can also be placed there as `cifar-10-python.tar.gz` before running. The split seed is 2026, the pilot test selection seed is 139, and the corruption seed is 1701. Use `--seed 42` to run a single configured training seed, then train the remaining seed before evaluating the full paired manifest. Exact outcomes may vary with hardware and library versions. For CUDA installation and training use [the Colab notebook](VisionRobust_Colab.ipynb), or set up a CUDA-enabled compatible PyTorch/Torchvision pair and start with `configs/full.json`.

```mermaid
flowchart LR
    A["Official training set"] --> B["Seeded stratified split"]
    B --> C["Shared training views"]
    C --> D["Baseline ResNet-18"]
    C --> E["Targeted corruption augmentation"]
    E --> F["Augmented ResNet-18"]
    B --> G["Clean validation"]
    G --> H["Checkpoint selection"]
    D --> H
    F --> H
    I["Official test set"] --> J["Shared clean and corrupted views"]
    H --> K["Paired evaluation"]
    J --> K
    K --> L["CSV, JSON and failure examples"]
    L --> M["Streamlit and browser workbenches"]
    H --> N["PyTorch inference and ONNX export"]
    N --> M
```

## Project files

- [Methodology and severity table](docs/methodology.md)
- [Experimental report](docs/experimental-report.md)
- [Model card](docs/model-card.md)
- [CIFAR-10 attribution](docs/dataset-attribution.md)
- [Streamlit and static deployment](docs/deployment.md)
- [Pilot training configuration](configs/pilot.json) and [full configuration](configs/full.json)
- [Pilot results and checkpoints](runs/pilot)
- [MIT license](LICENSE)
