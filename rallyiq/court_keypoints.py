"""Trainable 14-keypoint tennis-court detector.

The module is optional. If a locally trained checkpoint exists, court
registration can use learned heatmaps; otherwise RallyIQ falls back to
multi-frame OpenCV line-family geometry.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_court_checkpoint_safely(torch, checkpoint: str | Path):
    """Load tensor weights only; never fall back to unrestricted pickle."""
    try:
        return torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch version does not support safe weights-only checkpoint loading. "
            "Upgrade PyTorch before using the court-keypoint model."
        ) from exc


def court_quad_from_keypoints(keypoints, width: int, height: int):
    """Convert the 14-point reference layout to near-left/right, far-right/left.

    Reference order follows the TennisCourtDetector dataset:
      0-1 outer far baseline, 2-3 outer near baseline,
      4-5 left singles sideline, 6-7 right singles sideline,
      8-9 and 10-11 service lines, 12-13 center service line.
    """
    points = np.asarray(keypoints, dtype=np.float32)
    if points.shape != (14, 2) or not np.isfinite(points).all():
        return None
    left = points[[4, 5]]
    right = points[[6, 7]]
    first_y = float((left[0, 1] + right[0, 1]) / 2.0)
    second_y = float((left[1, 1] + right[1, 1]) / 2.0)
    if abs(first_y - second_y) < 0.03 * height:
        return None
    if second_y > first_y:
        quad = np.asarray([points[5], points[7], points[6], points[4]], dtype=np.float32)
    else:
        quad = np.asarray([points[4], points[6], points[7], points[5]], dtype=np.float32)

    if np.any(quad[:, 0] < -0.05 * width) or np.any(quad[:, 0] > 1.05 * width):
        return None
    if np.any(quad[:, 1] < -0.05 * height) or np.any(quad[:, 1] > 1.05 * height):
        return None
    if not cv2.isContourConvex(quad.astype(np.int32).reshape(-1, 1, 2)):
        return None
    area_ratio = abs(cv2.contourArea(quad)) / float(width * height)
    if area_ratio < 0.035 or area_ratio > 0.95:
        return None
    return quad


def build_court_keypoint_model(pretrained: bool = False):
    """Build a ResNet-18 heatmap network; imports torch only when called."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError("PyTorch and torchvision are required for the court-keypoint model.") from exc

    weights = ResNet18_Weights.DEFAULT if pretrained else None

    class CourtHeatmapNet(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = resnet18(weights=weights)
            self.backbone = nn.Sequential(*list(backbone.children())[:-2])
            self.decoder = nn.Sequential(
                nn.Conv2d(512, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 14, 1),
            )

        def forward(self, images):
            features = self.backbone(images)
            heatmaps = self.decoder(features)
            heatmaps = F.interpolate(heatmaps, size=(180, 320), mode="bilinear", align_corners=False)
            return torch.sigmoid(heatmaps)

    return CourtHeatmapNet()


class CourtKeypointDetector:
    """Load a trained checkpoint and infer all 14 landmarks in a single frame."""

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        import torch

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_court_keypoint_model(pretrained=False)
        package = load_court_checkpoint_safely(torch, checkpoint)
        state = package.get("state_dict", package) if isinstance(package, dict) else package
        if not isinstance(state, dict):
            raise ValueError("Court-keypoint checkpoint does not contain a state dictionary.")
        state = {key.removeprefix("module."): value for key, value in state.items() if hasattr(value, "shape")}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.input_width = 640
        self.input_height = 360

    def predict(self, frame: np.ndarray):
        torch = self.torch
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)[None]).float().to(self.device)
        with torch.inference_mode():
            heatmaps = self.model(tensor)[0].detach().cpu().numpy()

        keypoints = []
        confidences = []
        height, width = frame.shape[:2]
        map_height, map_width = heatmaps.shape[-2:]
        for heatmap in heatmaps:
            flat_index = int(np.argmax(heatmap))
            y, x = np.unravel_index(flat_index, heatmap.shape)
            # Soft-argmax in a local patch gives sub-pixel stability without
            # averaging over the entire court/background heatmap.
            y0, y1 = max(0, y - 3), min(heatmap.shape[0], y + 4)
            x0, x1 = max(0, x - 3), min(heatmap.shape[1], x + 4)
            patch = np.maximum(heatmap[y0:y1, x0:x1], 0.0)
            mass = float(patch.sum())
            if mass > 1e-8:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                x = float((xx * patch).sum() / mass)
                y = float((yy * patch).sum() / mass)
            keypoints.append((x * width / map_width, y * height / map_height))
            confidences.append(float(heatmap.max()))
        return np.asarray(keypoints, dtype=np.float32), np.asarray(confidences, dtype=np.float32)
