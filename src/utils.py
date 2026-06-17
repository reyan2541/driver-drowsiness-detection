"""Drawing utilities and image preprocessing."""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.config import IMAGE_SIZE


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def preprocess_face_crop(face_crop_bgr: np.ndarray, transform: transforms.Compose) -> torch.Tensor:
    """Convert BGR face crop to normalized tensor batch."""
    face_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(face_rgb)
    tensor = transform(pil_image)
    return tensor.unsqueeze(0)


def draw_results(
    image_bgr: np.ndarray,
    label: str,
    confidence: float,
    ear_avg: float,
    bbox: Optional[Tuple[int, int, int, int]],
    alert: bool,
    status_message: str,
) -> np.ndarray:
    """Draw technical HUD overlay on frame."""
    output = image_bgr.copy()
    h, w = output.shape[:2]

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        color = (0, 70, 255) if alert else (0, 220, 120)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        # Corner brackets (HUD style)
        for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(output, (cx, cy), (cx + 20 * dx, cy), color, 2)
            cv2.line(output, (cx, cy), (cx, cy + 20 * dy), color, 2)

    # Top HUD bar
    bar_h = 72
    overlay = output.copy()
    bar_color = (40, 40, 120) if alert else (30, 90, 60)
    cv2.rectangle(overlay, (0, 0), (w, bar_h), bar_color, -1)
    cv2.addWeighted(overlay, 0.75, output, 0.25, 0, output)

    state = "ALERT" if alert else "NORMAL"
    title = f"[{state}] {label}  {confidence * 100:.1f}%"
    cv2.putText(output, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
    cv2.putText(output, status_message[:55], (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 210, 220), 1)

    # Bottom telemetry strip
    cv2.rectangle(output, (0, h - 28), (w, h), (20, 25, 35), -1)
    cv2.putText(output, f"EAR: {ear_avg:.3f}", (14, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
    cv2.putText(output, "DDS v1.0 | EfficientNet+EAR", (w - 240, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 130, 150), 1)

    if alert:
        cv2.putText(output, "!! WARNING !!", (w // 2 - 80, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    return output


def get_alert_status(label: str) -> Tuple[bool, str]:
    """Return alert flag and human-readable status."""
    if label == "Awake":
        return False, "Status: AWAKE - Driver alert"
    if label == "Drowsy":
        return True, "WARNING: DROWSY - Take a break!"
    if label == "Yawning":
        return True, "WARNING: YAWNING - Fatigue detected!"
    return False, f"Status: {label}"
