"""Environment-backed service configuration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("with_mask", "without_mask", "mask_weared_incorrect")
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "models/best.pt")))
METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", str(ROOT / "models/model_metadata.json")))
DEVICE = os.getenv("MODEL_DEVICE", "cpu")
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_DIMENSION = 6000
IMGSZ = 640
COLORS = {"with_mask": "#0b9957", "without_mask": "#dc2626", "mask_weared_incorrect": "#d97706"}
