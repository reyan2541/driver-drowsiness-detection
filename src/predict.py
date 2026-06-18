"""Inference pipeline: MediaPipe + CNN fusion for drowsiness detection."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.config import (
    CNN_CONFIDENCE_THRESHOLD,
    EAR_CONSEC_FRAMES,
    EAR_THRESHOLD,
)
from src.face_detector import FaceAnalysis, FaceDetector
from src.model import load_model
from src.utils import get_alert_status, get_inference_transform, preprocess_face_crop


@dataclass
class PredictionResult:
    label: str
    confidence: float
    ear_avg: float
    alert: bool
    status_message: str
    face_detected: bool
    probabilities: Dict[str, float]
    annotated_frame: np.ndarray


class DrowsinessPredictor:
    """End-to-end predictor combining MediaPipe EAR and CNN classification."""

    def __init__(self, model_path=None):
        from src.config import MODEL_PATH
        if model_path is None:
            model_path = MODEL_PATH
        self.face_detector = FaceDetector()
        self.model, self.class_names, self.device = load_model(model_path)
        self.transform = get_inference_transform()
        self.ear_counter = 0
        self.ear_threshold = EAR_THRESHOLD
        self.ear_consec_frames = EAR_CONSEC_FRAMES

    def _reset_ear_counter_if_open(self, eyes_closed: bool) -> None:
        if eyes_closed:
            self.ear_counter += 1
        else:
            self.ear_counter = 0

    def _cnn_predict(self, face_crop: np.ndarray) -> tuple[str, float, Dict[str, float]]:
        tensor = preprocess_face_crop(face_crop, self.transform).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        prob_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        best_idx = int(np.argmax(probs))
        return self.class_names[best_idx], float(probs[best_idx]), prob_dict

    def _fuse_decision(
        self,
        cnn_label: str,
        cnn_confidence: float,
        face: FaceAnalysis,
    ) -> tuple[str, float]:
        """Combine EAR-based rule with CNN prediction."""
        self._reset_ear_counter_if_open(face.eyes_closed)

        # Prolonged eye closure → Drowsy
        if self.ear_counter >= self.ear_consec_frames:
            return "Drowsy", max(cnn_confidence, 0.85)

        # Immediate eye closure with high CNN agreement
        if face.eyes_closed and cnn_label in ("Drowsy", "Yawning"):
            return cnn_label, cnn_confidence

        # CNN confident on non-awake state
        if cnn_confidence >= CNN_CONFIDENCE_THRESHOLD and cnn_label != "Awake":
            return cnn_label, cnn_confidence

        # Eyes closed but CNN unsure → still flag drowsy
        if face.eyes_closed:
            return "Drowsy", 0.75

        if cnn_confidence >= CNN_CONFIDENCE_THRESHOLD:
            return cnn_label, cnn_confidence

        return "Awake", cnn_confidence if cnn_label == "Awake" else 1.0 - cnn_confidence

    def predict_frame(self, frame_bgr: np.ndarray) -> PredictionResult:
        """Run full pipeline on a single BGR frame."""
        from src.utils import draw_results

        if frame_bgr is None or frame_bgr.size == 0:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            return PredictionResult(
                label="No Input",
                confidence=0.0,
                ear_avg=0.0,
                alert=False,
                status_message="No frame received",
                face_detected=False,
                probabilities={},
                annotated_frame=blank,
            )

        face = self.face_detector.analyze(frame_bgr, ear_threshold=self.ear_threshold)

        # Eye-crop images (dataset uploads): classify directly with CNN
        h, w = frame_bgr.shape[:2]
        if not face.face_detected and max(h, w) <= 300:
            cnn_label, cnn_conf, prob_dict = self._cnn_predict(frame_bgr)
            alert, status_msg = get_alert_status(cnn_label)
            annotated = draw_results(
                frame_bgr, cnn_label, cnn_conf, 0.0, None, alert, status_msg
            )
            return PredictionResult(
                label=cnn_label,
                confidence=cnn_conf,
                ear_avg=0.0,
                alert=alert,
                status_message=status_msg,
                face_detected=False,
                probabilities=prob_dict,
                annotated_frame=annotated,
            )

        if not face.face_detected or face.face_crop is None or face.face_crop.size == 0:
            annotated = draw_results(
                frame_bgr,
                label="No Face",
                confidence=0.0,
                ear_avg=0.0,
                bbox=None,
                alert=False,
                status_message="No face detected - face the camera",
            )
            return PredictionResult(
                label="No Face",
                confidence=0.0,
                ear_avg=0.0,
                alert=False,
                status_message="No face detected",
                face_detected=False,
                probabilities={},
                annotated_frame=annotated,
            )

        cnn_label, cnn_conf, prob_dict = self._cnn_predict(face.face_crop)
        final_label, final_conf = self._fuse_decision(cnn_label, cnn_conf, face)
        alert, status_msg = get_alert_status(final_label)

        annotated = draw_results(
            frame_bgr,
            label=final_label,
            confidence=final_conf,
            ear_avg=face.ear_avg,
            bbox=face.bbox,
            alert=alert,
            status_message=status_msg,
        )

        return PredictionResult(
            label=final_label,
            confidence=final_conf,
            ear_avg=face.ear_avg,
            alert=alert,
            status_message=status_msg,
            face_detected=True,
            probabilities=prob_dict,
            annotated_frame=annotated,
        )

    def predict_image(self, image_bgr: np.ndarray) -> PredictionResult:
        """Predict on static image (reset EAR counter)."""
        self.ear_counter = 0
        return self.predict_frame(image_bgr)

    def predict_video_frame(self, frame_bgr: np.ndarray) -> PredictionResult:
        """Predict on video/webcam frame (maintains EAR counter)."""
        return self.predict_frame(frame_bgr)

    def close(self):
        self.face_detector.close()
