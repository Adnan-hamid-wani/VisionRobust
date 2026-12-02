"""Train paired models on a common official-training-data partition."""

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from visionrobust.data import TrainingView, dataset, index_digest, training_indices
from visionrobust.model import CifarResNet18, preprocess


def seed_training(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@torch.inference_mode()
def validation_accuracy(model, images, labels, batch_size, device):
    model.eval()
    correct = 0
    for offset in range(0, len(images), batch_size):
        inputs = preprocess(images[offset:offset + batch_size], device)
        expected = torch.as_tensor(labels[offset:offset + batch_size], device=device)
        correct += (model(inputs).argmax(1) == expected).sum().item()
    return correct / len(images)


def train_one(data, train_ids, val_ids, config, seed, variant, output, device, workers, amp):
    seed_training(seed, device)
    augmented = variant == "augmented"
    view = TrainingView(data.data, data.targets, train_ids, seed,
                        config["augmentation_probability"] if augmented else 0.0,
                        config["augmentation_max_severity"])
    loader = DataLoader(view, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=workers,
                        pin_memory=device.startswith("cuda"))
    model = CifarResNet18(config["width"]).to(device=device, memory_format=torch.channels_last)
    initial_hash = hashlib.sha256(
        b"".join(value.detach().cpu().numpy().tobytes() for value in model.state_dict().values())
    ).hexdigest()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"], weight_decay=config["weight_decay"],
                                nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()
    val_images = data.data[val_ids]
    val_labels = np.asarray(data.targets)[val_ids]
    history = []
    best_acc, best_state, best_epoch = -1, None, 0

    for epoch in range(1, config["epochs"] + 1):
        view.epoch = epoch
        model.train()
        loss_sum = 0.0
        seen = 0
        for images, labels in loader:
            x = preprocess(images.numpy(), device)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = loss_fn(model(x), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().item() * len(images)
            seen += len(images)
        accuracy = validation_accuracy(model, val_images, val_labels, config["batch_size"], device)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        "validation_accuracy": accuracy, "learning_rate": scheduler.get_last_lr()[0]})
        if accuracy > best_acc:
            best_acc, best_epoch = accuracy, epoch
            best_state = copy.deepcopy({name: value.cpu() for name, value in model.state_dict().items()})
        scheduler.step()
        print(f"{variant} seed={seed} epoch={epoch}/{config['epochs']} "
              f"loss={loss_sum / seen:.4f} val={accuracy:.2%}", flush=True)

    metadata = {
        "schema": 1, "variant": variant, "seed": seed, "config": config, "best_epoch": best_epoch,
        "best_validation_accuracy": best_acc, "history": history, "initial_sha256": initial_hash,
        "train_samples": len(train_ids), "validation_samples": len(val_ids),
        "train_ids_sha256": index_digest(train_ids), "validation_ids_sha256": index_digest(val_ids),
        "training_device": device, "amp": amp, "torch_version": str(torch.__version__),
    }
    folder = output / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{variant}.tmp"
    torch.save(metadata | {"state_dict": best_state}, temporary)
    temporary.replace(folder / f"{variant}.pt")
    (folder / f"{variant}_history.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/full.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, action="append", help="Train only these configured seeds")
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision for both variants")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.amp and not device.startswith("cuda"):
        parser.error("--amp requires CUDA")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    config = json.loads(args.config.read_text())
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        parser.error("configure at least one distinct training seed")
    seeds = args.seed or config["seeds"]
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(config["seeds"]):
        parser.error("--seed values must be distinct and listed in the configuration")
    data = dataset(args.data, train=True)
    train_ids, val_ids = training_indices(data.targets, config["validation_size"],
                                         config["split_seed"], config["train_limit"])
    print(f"device={device} train={len(train_ids)} validation={len(val_ids)}", flush=True)
    for seed in seeds:
        for variant in ("baseline", "augmented"):
            train_one(data, train_ids, val_ids, config, seed, variant, args.out,
                      device, args.workers, args.amp)


if __name__ == "__main__":
    main()
