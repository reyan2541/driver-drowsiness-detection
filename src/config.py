"""Project configuration for drowsiness detection."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CROPPED_DATA_DIR = DATA_DIR / "cropped"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"

MODEL_PATH = MODELS_DIR / "drowsiness_model.pth"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"

# Classes (order matters — must match training)
CLASS_NAMES = ["Awake", "Drowsy", "Yawning"]

# Model
IMAGE_SIZE = 224
BACKBONE = "efficientnet_b0"

# MediaPipe eye aspect ratio (EAR) thresholds
EAR_THRESHOLD = 0.21
EAR_CONSEC_FRAMES = 15  # frames below threshold → drowsy alert

# MediaPipe Face Mesh landmark indices for EAR
# Left eye:  outer-left, inner-left, top, bottom points
LEFT_EYE = [33, 160, 158, 133, 153, 144]
# Right eye: outer-right, inner-right, top, bottom points
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Decision fusion weights
CNN_CONFIDENCE_THRESHOLD = 0.55

# Training defaults
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42
