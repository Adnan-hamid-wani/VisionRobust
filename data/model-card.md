# Model card

VisionRobust ships four CIFAR-10 ResNet-18 checkpoints from two paired training seeds. The baseline models use random crop and horizontal flip. The augmented models add seven targeted visual corruptions at severities 1–3. All checkpoints use a width-16 CIFAR stem, train for six epochs, and are selected on held-out clean validation accuracy.

**Intended use.** Teaching, exploratory research, and demonstrations of degradation, prediction confidence and qualitative attribution on tiny images.

**Inputs and outputs.** RGB images are resized to 32 × 32 and normalized with fixed training-set channel statistics. The classifier outputs ten logits. Dashboard confidence is the maximum softmax probability. PyTorch runs on CPU or CUDA. The static distribution runs the corresponding ONNX models through ONNX Runtime Web.

**Data and evaluation.** The checkpoints were trained from official CIFAR-10 training images and evaluated on 400 stratified official test images. The exact split, training configuration, model checksums and metrics are under [the pilot run](../runs/pilot/summary.json). See the [experimental report](experimental-report.md) for measured results.

**Limitations.** Each model always predicts one of the ten CIFAR-10 categories, even for unfamiliar images. Softmax scores are uncalibrated. The pilot uses a short budget, two seeds and a narrow network. The test suite measures synthetic corruptions from the same families used for training augmentation, so it does not establish robustness to new corruption families. Tiny images and coarse attribution maps limit spatial detail. This system is unsuitable for high-stakes decisions or general-purpose recognition.

**Reproduction.** Training commands, dataset attribution and deployment instructions are in the [README](../README.md).
