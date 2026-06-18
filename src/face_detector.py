"""MediaPipe Face Mesh + OpenCV fallback for EAR-based drowsiness cues."""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import EAR_THRESHOLD, LEFT_EYE, RIGHT_EYE


@dataclass
class FaceAnalysis:
    face_detected: bool
    ear_left: float
    ear_right: float
    ear_avg: float
    eyes_closed: bool
    face_crop: Optional[np.ndarray]
    bbox: Optional[Tuple[int, int, int, int]]
    landmarks_px: Optional[np.ndarray]


class _OpenCVFaceFallback:
    """Fallback when MediaPipe is unavailable: Haar face + eye detection."""

    def __init__(self):
        cascade = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascade + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cascade + "haarcascade_eye.xml")

    def analyze(self, image_bgr: np.ndarray, ear_threshold: float) -> FaceAnalysis:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) == 0:
            return FaceAnalysis(False, 0, 0, 0, False, None, None, None)

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi_gray = gray[y:y + h, x:x + w]
        eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 8, minSize=(20, 20))

        if len(eyes) >= 2:
            ear_avg = 0.28
            eyes_closed = False
        elif len(eyes) == 1:
            ear_avg = 0.22
            eyes_closed = False
        else:
            ear_avg = 0.12
            eyes_closed = ear_avg < ear_threshold

        face_crop = image_bgr[y:y + h, x:x + w].copy()
        return FaceAnalysis(
            face_detected=True,
            ear_left=ear_avg,
            ear_right=ear_avg,
            ear_avg=ear_avg,
            eyes_closed=eyes_closed,
            face_crop=face_crop,
            bbox=(x, y, x + w, y + h),
            landmarks_px=None,
        )


class _MediaPipeDetector:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        face_mesh_module = None
        try:
            import mediapipe as mp
            face_mesh_module = mp.solutions.face_mesh
        except (ImportError, AttributeError):
            from mediapipe.python.solutions import face_mesh as face_mesh_module
        self._face_mesh = face_mesh_module.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    @staticmethod
    def _euclidean(p1, p2):
        return float(np.linalg.norm(p1 - p2))

    def compute_ear(self, landmarks, eye_indices):
        p1 = landmarks[eye_indices[0]]
        p2 = landmarks[eye_indices[1]]
        p3 = landmarks[eye_indices[2]]
        p4 = landmarks[eye_indices[3]]
        p5 = landmarks[eye_indices[4]]
        p6 = landmarks[eye_indices[5]]
        v1 = self._euclidean(p2, p6)
        v2 = self._euclidean(p3, p5)
        h = self._euclidean(p1, p4)
        return (v1 + v2) / (2.0 * h) if h > 1e-6 else 0.0

    def analyze(self, image_bgr, ear_threshold):
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return FaceAnalysis(False, 0, 0, 0, False, None, None, None)

        lms = results.multi_face_landmarks[0]
        landmarks_px = np.array([[int(p.x * w), int(p.y * h)] for p in lms.landmark], dtype=np.int32)
        ear_l = self.compute_ear(landmarks_px, LEFT_EYE)
        ear_r = self.compute_ear(landmarks_px, RIGHT_EYE)
        ear_avg = (ear_l + ear_r) / 2.0

        x_min, y_min = landmarks_px.min(axis=0)
        x_max, y_max = landmarks_px.max(axis=0)
        pad_x = int((x_max - x_min) * 0.25)
        pad_y = int((y_max - y_min) * 0.25)
        x1, y1 = max(0, x_min - pad_x), max(0, y_min - pad_y)
        x2, y2 = min(w, x_max + pad_x), min(h, y_max + pad_y)
        crop = image_bgr[y1:y2, x1:x2].copy()

        return FaceAnalysis(
            face_detected=True,
            ear_left=ear_l,
            ear_right=ear_r,
            ear_avg=ear_avg,
            eyes_closed=ear_avg < ear_threshold,
            face_crop=crop,
            bbox=(x1, y1, x2, y2),
            landmarks_px=landmarks_px,
        )

    def close(self):
        self._face_mesh.close()


class FaceDetector:
    """MediaPipe Face Mesh with OpenCV Haar fallback."""

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self._backend = None
        try:
            self._backend = _MediaPipeDetector(min_detection_confidence, min_tracking_confidence)
            self._mode = "mediapipe"
        except Exception:
            self._backend = _OpenCVFaceFallback()
            self._mode = "opencv"

    def analyze(self, image_bgr: np.ndarray, ear_threshold: float = EAR_THRESHOLD) -> FaceAnalysis:
        if image_bgr is None or image_bgr.size == 0:
            return FaceAnalysis(False, 0, 0, 0, False, None, None, None)
        return self._backend.analyze(image_bgr, ear_threshold)

    def close(self):
        if self._mode == "mediapipe":
            self._backend.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
