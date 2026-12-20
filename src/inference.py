"""Load the user's checkpoint once; serialize access to YOLO."""
import hashlib
import json
import threading
import time
from pathlib import Path
from PIL import Image
from src.config import CLASSES, DEVICE, IMGSZ, MODEL_PATH, METADATA_PATH
from api.schemas import Detection

class Detector:
    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH, device: str = DEVICE):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if tuple(metadata["class_names"]) != CLASSES:
            raise RuntimeError("Unexpected class mapping in metadata.")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["best_pt_sha256"]:
            raise RuntimeError("Checkpoint checksum mismatch. Use the original trusted model.")
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        if tuple(self.model.names[i] for i in range(len(self.model.names))) != CLASSES:
            raise RuntimeError("Checkpoint classes do not match metadata.")
        self.device = device
        self.lock = threading.Lock()

    def predict(self, image: Image.Image, confidence: float) -> tuple[list[Detection], float]:
        with self.lock:
            start = time.perf_counter()
            r = self.model.predict(source=image, imgsz=IMGSZ, conf=confidence,
                                   device=self.device, verbose=False, max_det=300)[0]
            rows = []
            if r.boxes is not None:
                for xyxy, conf, cls in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
                    cid = int(cls)
                    w,h = image.size
                    x1,y1,x2,y2 = xyxy
                    rows.append(Detection(class_id=cid, class_name=CLASSES[cid], confidence=float(conf),
                         bbox_xyxy=(max(0,min(w,x1)),max(0,min(h,y1)),max(0,min(w,x2)),max(0,min(h,y2)))))
            return rows, (time.perf_counter() - start) * 1000
