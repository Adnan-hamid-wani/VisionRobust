# Research methodology

VisionRobust measures how image corruption changes CIFAR-10 classification and whether targeted augmentation improves mean corruption accuracy under a matched training budget. Mean corruption accuracy and clean accuracy are the primary outcomes. Report both deltas so readers can judge the trade-off. The pilot protocol did not specify a non-inferiority margin for clean accuracy.

## Data and paired training

CIFAR-10 has 50,000 official training images and 10,000 official test images. All inputs are RGB and 32 × 32. The full protocol uses a stratified 45,000/5,000 split of the official training data. The CPU pilot holds out a stratified 1,000-image validation subset and takes 6,000 stratified training images from the remainder. It also uses a separately drawn stratified subset of 400 official test images, 40 per class. Split and test selection are fixed across all training seeds. The test images never participate in fitting, epoch selection, or parameter selection. The selected training, validation and test indices are fingerprinted with SHA-256. Test indices are also exported in CSV.

Both models are ResNet-18 with Torchvision BasicBlock stages [2, 2, 2, 2]. The ImageNet stem is replaced with a 3 × 3 convolution at stride 1 with padding 1. The stem max pool is removed. Stage resolutions are 32, 16, 8 and 4. Global average pooling feeds a ten-logit classifier. The full protocol uses channels [64, 128, 256, 512], and the pilot uses [16, 32, 64, 128] to fit CPU resources. Convolutions use Kaiming normal initialization and batch normalization starts with unit scale and zero offset. Each paired run verifies identical starting weights by hash.

Both variants use reflection-padded random crop and random horizontal flip, fixed channel normalization, cross-entropy and Nesterov SGD with cosine learning-rate decay. The augmented variant additionally corrupts 60% of training views. It selects one degradation uniformly and picks severity 1, 2 or 3 uniformly. Each augmentation stream is independent of the shared crop, flip and batch-order streams. Both variants run for the full configured budget. The earliest checkpoint with the highest clean validation accuracy is selected. Model weights, epoch histories and matched-pair metadata are retained.

| Configuration | CPU pilot | Full protocol |
| --- | ---: | ---: |
| Training / validation / test images | 6,000 / 1,000 / 400 | 45,000 / 5,000 / 10,000 |
| Epochs per model | 6 | 80 |
| Batch size | 128 | 128 |
| Initial learning rate | 0.08 | 0.10 |
| Momentum / weight decay | 0.90 / 0.0005 | 0.90 / 0.0005 |
| Training seeds | 42, 43 | 42, 43, 44 |
| Split / test subset / corruption seeds | 2026 / 139 / 1701 | 2026 / unused / 1701 |

## Corruptions

Degradations operate on RGB pixels before normalization. A seeded draw depends on the corruption seed and original test index. Gaussian noise reuses the same underlying noise draw across severities, and the sign or angle for each stochastic geometric or brightness corruption is also paired across severities. Reproducibility assumes the specified versions of OpenCV and NumPy. The source pixels are preserved.

| Degradation | Parameter | Severity 1 | 2 | 3 | 4 | 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian noise | Pixel standard deviation, zero mean | 8 | 16 | 24 | 32 | 48 |
| Gaussian blur | Kernel sigma in pixels | 0.45 | 0.75 | 1.10 | 1.50 | 2.20 |
| Motion blur | Line kernel length in pixels, angle uniform [0, 180°) | 3 | 5 | 7 | 9 | 13 |
| Rotation | Absolute degrees, random sign | 5 | 10 | 20 | 30 | 45 |
| Brightness variation | Multiplicative distance from 1, random sign | 0.12 | 0.24 | 0.36 | 0.48 | 0.60 |
| Contrast reduction | Deviation multiplier around each channel mean | 0.82 | 0.66 | 0.50 | 0.34 | 0.18 |
| JPEG compression | OpenCV JPEG quality | 80 | 55 | 35 | 20 | 8 |

Gaussian blur, motion blur and rotation reflect at image boundaries. Motion-blur kernels are normalized after rotation. Brightness applies a 1 ± parameter multiplier. Numeric operations clip results to the 8-bit range. The browser lab uses the same severity table with browser-native transforms, deterministic browser randomness and Canvas JPEG encoding. The benchmark and archived failure examples come from the Python/OpenCV reference implementation.

## Evaluation and attribution

Every image is evaluated clean and once per corruption severity, for 36 conditions. Both models receive the same rendered arrays. Mean corruption accuracy averages the 35 non-clean condition accuracies with equal weight. Clean-to-corrupted absolute changes are percentage points and relative changes divide by the clean accuracy. Model-to-model relative changes divide by the baseline. Results are reported per seed and then averaged over seed pairs. Macro metrics use the unweighted mean across all ten classes, with zero for undefined precision, recall or F1. Confidence is mean maximum softmax probability. Batch-one CPU latency covers model forward calls after 20 warmups and excludes loading, preprocessing and attribution. The evaluation records the number of threads, hardware and iterations.

Failure examples are deterministic selections from the sorted test indices. “Augmentation helps” means the baseline was correct on the clean image and wrong on the corrupted image while the augmented model was correct on the corrupted image. “Augmentation hurts” means the reverse. “Both degrade” means both were correct clean and wrong after corruption. The additional category covers other prediction flips. These examples are illustrative and do not estimate prevalence.

Grad-CAM targets the predicted class logit and differentiates it with respect to the output of the final residual stage. Channel-wise spatial mean gradients weight the feature maps. Their weighted sum passes through ReLU and min–max normalization and is then enlarged for display. In the ONNX export the output head is global average pooling followed by a linear layer, so the class gradient is the corresponding classifier weight divided by map area. The positive scale cancels in normalization, allowing the same Grad-CAM computation without browser autograd. Export checks verify logits and normalized heatmaps against PyTorch. The resulting 4 × 4 attribution is qualitative and cannot establish causal reasoning or correctness.

## References

- Alex Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. 2009. [CIFAR-10 project and attribution](https://www.cs.toronto.edu/~kriz/cifar.html)
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. [Paper](https://doi.org/10.1109/CVPR.2016.90)
- Ramprasaath R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017. [Paper](https://doi.org/10.1109/ICCV.2017.74)
