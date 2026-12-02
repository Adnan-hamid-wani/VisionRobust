"""Pixel-space degradations with fixed severity tables and seeded noise."""

import cv2
import numpy as np

LEVELS = {
    "noise": (8, 16, 24, 32, 48),
    "blur": (0.45, 0.75, 1.1, 1.5, 2.2),
    "motion": (3, 5, 7, 9, 13),
    "rotation": (5, 10, 20, 30, 45),
    "brightness": (0.12, 0.24, 0.36, 0.48, 0.60),
    "contrast": (0.82, 0.66, 0.50, 0.34, 0.18),
    "jpeg": (80, 55, 35, 20, 8),
}
LABELS = {
    "clean": "Clean",
    "noise": "Gaussian noise",
    "blur": "Gaussian blur",
    "motion": "Motion blur",
    "rotation": "Rotation",
    "brightness": "Brightness variation",
    "contrast": "Contrast reduction",
    "jpeg": "JPEG compression",
}
CONDITIONS = [("clean", 0)] + [(name, severity) for name in LEVELS for severity in range(1, 6)]


def image_rng(seed, sample_id=0):
    return np.random.default_rng(np.random.SeedSequence([seed, sample_id]))


def corrupt(image, kind="clean", severity=0, rng=None):
    """Return an independent RGB uint8 image. Reuse a seed to reproduce a draw."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image")
    if kind == "clean":
        if severity != 0:
            raise ValueError("Clean severity must be zero")
        return image.copy()
    if kind not in LEVELS or severity not in range(1, 6):
        raise ValueError("Choose a known corruption and severity from 1 to 5")
    value = LEVELS[kind][severity - 1]
    rng = np.random.default_rng(0) if rng is None else rng
    if kind == "noise":
        changed = image.astype(np.float32) + rng.standard_normal(image.shape, dtype=np.float32) * value
    elif kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), value, borderType=cv2.BORDER_REFLECT_101)
    elif kind == "motion":
        kernel = np.zeros((value, value), dtype=np.float32)
        center = value // 2
        kernel[center, :] = 1
        matrix = cv2.getRotationMatrix2D((center, center), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, matrix, (value, value))
        return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT_101)
    elif kind == "rotation":
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2),
                                         value * rng.choice([-1, 1]), 1)
        return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    elif kind == "brightness":
        changed = image.astype(np.float32) * (1 + value * rng.choice([-1, 1]))
    elif kind == "contrast":
        mean = image.mean(axis=(0, 1), keepdims=True)
        changed = (image - mean) * value + mean
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, value])
        if not ok:
            raise RuntimeError("OpenCV could not encode the JPEG")
        return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.clip(np.rint(changed), 0, 255).astype(np.uint8)
