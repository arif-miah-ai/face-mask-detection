"""FastAPI service. Run uvicorn api.main:app --port 8000."""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from api.schemas import Prediction
from src.config import CLASSES, MAX_UPLOAD
from src.preprocessing import decode_image, ImageInputError
from src.inference import Detector
from src.utils import annotate, as_base64

logger = logging.getLogger("face_mask_api")

def create_app(detector_factory=Detector) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = detector_factory()
        yield
        app.state.detector = None

    app = FastAPI(title="Face Mask Detection API", version="1.0.0", lifespan=lifespan,
                  description="YOLO11n image inference. Portfolio demo, not a safety certification system.")

    @app.middleware("http")
    async def size_guard(request: Request, call_next):
        # Early bound when Content-Length is provided; reverse proxy should enforce a body cap too.
        length = request.headers.get("content-length")
        if length is not None:
            try:
                if int(length) > MAX_UPLOAD + 65536:
                    return JSONResponse({"detail":"Request exceeds upload limit."},status_code=413)
            except ValueError:
                return JSONResponse({"detail":"Invalid Content-Length."},status_code=400)
        return await call_next(request)

    @app.get("/")
    def root():
        return {"service": "face-mask-detection", "docs": "/docs", "health": "/health"}

    @app.get("/health")
    def health(request: Request):
        if getattr(request.app.state,"detector",None) is None:
            raise HTTPException(status_code=503,detail="Model not ready.")
        return {"status":"ok","model":"YOLO11n","classes":list(CLASSES)}

    @app.post("/predict", response_model=Prediction)
    def predict(request: Request, file: UploadFile = File(...),
                confidence: float = Form(0.25, ge=0.05, le=0.95),
                include_image: bool = Form(True)):
        try:
            raw=file.file.read(MAX_UPLOAD+1)
            if len(raw)>MAX_UPLOAD:
                raise HTTPException(status_code=413,detail="Image exceeds 8 MB.")
            try:
                image=decode_image(raw)
            except ImageInputError as exc:
                raise HTTPException(status_code=400,detail=str(exc)) from exc
            detector=getattr(request.app.state,"detector",None)
            if detector is None:
                raise HTTPException(status_code=503,detail="Model not ready.")
            detections,elapsed=detector.predict(image,confidence)
            counts={c:0 for c in CLASSES}
            for d in detections:
                counts[d.class_name]+=1
            return Prediction(image_width=image.width,image_height=image.height,
                confidence_threshold=confidence,inference_ms=round(elapsed,2),
                total_detections=len(detections),counts=counts,detections=detections,
                annotated_image_base64=as_base64(annotate(image,detections)) if include_image else None)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Inference failed")
            raise HTTPException(status_code=500,detail="Inference failed; check server logs.")
        finally:
            file.file.close()
    return app

app = create_app()
