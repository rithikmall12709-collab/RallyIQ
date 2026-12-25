"""Train RallyIQ's 14-landmark court model on the public tennis keypoint set.

Dataset card: Gholamreza/tennis_court_keypoints_dataset (MIT metadata).
The archive is 7.26 GB. Use a GPU for practical training.
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from rallyiq.court_keypoints import build_court_keypoint_model


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 360
MAP_WIDTH = 320
MAP_HEIGHT = 180
ORIGINAL_WIDTH = 1280
ORIGINAL_HEIGHT = 720
SIGMA = 2.0
FLIP_PERMUTATION = [1, 0, 3, 2, 6, 7, 4, 5, 9, 8, 11, 10, 12, 13]


def safe_extract(zip_path: Path, destination: Path):
    destination = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
        archive.extractall(destination)


def locate_dataset(root: Path):
    candidates = [root, *[p for p in root.rglob("data_train.json") if p.is_file()]]
    for candidate in candidates:
        base = candidate.parent if candidate.name == "data_train.json" else candidate
        if (base / "data_train.json").exists() and (base / "data_val.json").exists() and (base / "images").is_dir():
            return base
    raise FileNotFoundError(
        f"Could not find data_train.json, data_val.json, and images/ under {root}. "
        "Inspect the extracted archive layout."
    )


def make_heatmaps(keypoints: np.ndarray):
    maps = np.zeros((14, MAP_HEIGHT, MAP_WIDTH), dtype=np.float32)
    valid = np.zeros((14,), dtype=np.float32)
    radius = int(np.ceil(3 * SIGMA))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    gaussian = np.exp(-(xx * xx + yy * yy) / (2 * SIGMA * SIGMA)).astype(np.float32)
    for index, (x, y) in enumerate(keypoints):
        if not np.isfinite([x, y]).all() or not (0 <= x <= ORIGINAL_WIDTH and 0 <= y <= ORIGINAL_HEIGHT):
            continue
        cx = int(round(x * MAP_WIDTH / ORIGINAL_WIDTH))
        cy = int(round(y * MAP_HEIGHT / ORIGINAL_HEIGHT))
        x0, x1 = max(0, cx - radius), min(MAP_WIDTH, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(MAP_HEIGHT, cy + radius + 1)
        gx0, gy0 = x0 - (cx - radius), y0 - (cy - radius)
        gx1, gy1 = gx0 + (x1 - x0), gy0 + (y1 - y0)
        maps[index, y0:y1, x0:x1] = np.maximum(
            maps[index, y0:y1, x0:x1], gaussian[gy0:gy1, gx0:gx1]
        )
        valid[index] = 1.0
    return maps, valid


class CourtDataset(Dataset):
    def __init__(self, root: Path, split: str, augment: bool = False):
        self.root = root
        self.augment = augment
        records = json.loads((root / f"data_{split}.json").read_text(encoding="utf-8"))
        self.records = [
            row for row in records
            if isinstance(row, dict)
            and "id" in row
            and np.asarray(row.get("kps", [])).shape == (14, 2)
        ]
        if not self.records:
            raise ValueError(f"No valid 14-keypoint records found in data_{split}.json")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.root / "images" / f"{record['id']}.png"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Missing court image: {path}")
        image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        keypoints = np.asarray(record["kps"], dtype=np.float32).copy()

        if self.augment and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            keypoints[:, 0] = ORIGINAL_WIDTH - keypoints[:, 0]
            keypoints = keypoints[FLIP_PERMUTATION]

        if self.augment:
            alpha = random.uniform(0.82, 1.18)
            beta = random.uniform(-16, 16)
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        image = image.astype(np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        image = ((image - mean) / std).transpose(2, 0, 1)
        heatmaps, valid = make_heatmaps(keypoints)
        return (
            torch.from_numpy(image.copy()).float(),
            torch.from_numpy(heatmaps).float(),
            torch.from_numpy(valid).float(),
            torch.from_numpy(keypoints).float(),
        )


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    batches = 0
    distances = []
    correct = []
    with torch.inference_mode():
        for images, targets, valid, keypoints in loader:
            images = images.to(device)
            targets = targets.to(device)
            valid = valid.to(device)
            predicted = model(images)
            per_channel = ((predicted - targets) ** 2).mean(dim=(2, 3))
            loss = (per_channel * valid).sum() / valid.sum().clamp_min(1.0)
            total_loss += float(loss.item())
            batches += 1
            peak = predicted.flatten(2).argmax(dim=2)
            pred_x = (peak % MAP_WIDTH).cpu().numpy() * (ORIGINAL_WIDTH / MAP_WIDTH)
            pred_y = (peak // MAP_WIDTH).cpu().numpy() * (ORIGINAL_HEIGHT / MAP_HEIGHT)
            gt = keypoints.numpy()
            mask = valid.cpu().numpy().astype(bool)
            dist = np.sqrt((pred_x - gt[:, :, 0]) ** 2 + (pred_y - gt[:, :, 1]) ** 2)
            distances.extend(dist[mask].tolist())
            correct.extend((dist[mask] <= 7.0).tolist())
    return {
        "loss": total_loss / max(1, batches),
        "mean_error_px": float(np.mean(distances)) if distances else None,
        "median_error_px": float(np.median(distances)) if distances else None,
        "pck_at_7px": float(np.mean(correct)) if correct else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/court_keypoints")
    parser.add_argument("--download", action="store_true", help="download and extract the 7.26 GB public dataset")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--no-imagenet-pretrain", action="store_true")
    parser.add_argument("--output", default="models/court_keypoints/court_keypoints_best.pt")
    args = parser.parse_args()

    root = Path(args.dataset_dir).resolve()
    if args.download:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("Install huggingface_hub first: pip install huggingface_hub") from exc
        archive = hf_hub_download(
            repo_id="Gholamreza/tennis_court_keypoints_dataset",
            repo_type="dataset",
            filename="tennis_court_det_dataset.zip",
        )
        root.mkdir(parents=True, exist_ok=True)
        print("Extracting the public court-keypoint archive...")
        safe_extract(Path(archive), root)

    dataset_root = locate_dataset(root)
    train_set = CourtDataset(dataset_root, "train", augment=True)
    val_set = CourtDataset(dataset_root, "val", augment=False)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: training on CPU will be slow. An NVIDIA GPU is recommended.")
    model = build_court_keypoint_model(pretrained=not args.no_imagenet_pretrain).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_error = float("inf")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        batches = 0
        for images, targets, valid, _keypoints in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                predicted = model(images)
                per_channel = ((predicted - targets) ** 2).mean(dim=(2, 3))
                loss = (per_channel * valid).sum() / valid.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            batches += 1

        metrics = evaluate(model, val_loader, device)
        scheduler.step(metrics["loss"])
        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={running / max(1, batches):.5f} "
            f"val_loss={metrics['loss']:.5f} "
            f"mean_error_px={metrics['mean_error_px']} "
            f"median_error_px={metrics['median_error_px']} "
            f"PCK@7px={metrics['pck_at_7px']}"
        )
        score = metrics["mean_error_px"]
        if score is not None and score < best_error:
            best_error = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "metadata": {
                        "dataset": "Gholamreza/tennis_court_keypoints_dataset",
                        "epochs": epoch,
                        "input_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
                        "output_size": [MAP_WIDTH, MAP_HEIGHT],
                        "keypoints": 14,
                        "validation": metrics,
                    },
                },
                output,
            )
            print(f"Saved best checkpoint to {output}")

    print(f"Finished. Best validation mean error: {best_error:.3f} px (1280x720 annotation scale).")
    print("Inspect the held-out video set before treating this checkpoint as production-ready.")


if __name__ == "__main__":
    main()
