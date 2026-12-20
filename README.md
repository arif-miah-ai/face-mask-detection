# MaskVision — Face Mask Detection
**Arif Miah | AI Engineering Portfolio**

End-to-end YOLO11n detector with a FastAPI service and Streamlit client. The provided checkpoint was trained in Google Colab on the MakeML face mask dataset. Data: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection (credit MakeML and Larxel/andrewmvd). No raw dataset is needed for inference.

## Model evaluation (actual uploaded training artifacts)
| Metric | Held-out test |
| --- | ---: |
| Precision | 84.20% |
| Recall | 80.37% |
| F1 from macro precision/recall | 82.24% |
| mAP50 | 85.03% |
| mAP50-95 | 58.15% |
| Test images | 85 |
| Completed epochs | 61 of 100 requested |

Classes: with_mask, without_mask, mask_weared_incorrect. Incorrect-mask AP50-95: 52.49%; relatively underrepresented in training. Split 598/170/85. Results are the original training run, not a new benchmark. Colab GPU inference latency ~8.24 ms/image; do not assume this CPU laptop latency. The checkpoint SHA-256 matches models/model_metadata.json. The original notebook and plots are included. The dataset paths inside results/data.yaml are for Colab, not local inference.

## Quickstart — Windows (Anaconda Prompt)
1. Extract the ZIP, open Anaconda Prompt and navigate into the folder, e.g.:
   ```bat
   cd /d "%USERPROFILE%\Downloads\face-mask-detection"
   conda create -n face-mask-ai python=3.13 -y
   conda activate face-mask-ai
   python --version
   python -m pip install --upgrade pip
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements.txt -r requirements-dev.txt
   ```
   Adjust the cd path to your extraction location. Python 3.13 matches the training major/minor version. The exact Ultralytics version is pinned to the checkpoint's exported version. PyTorch CPU wheels are used instead of the Colab CUDA build; availability/compatibility must be validated on your machine. If conda is not recognized, use Anaconda Prompt rather than standard CMD; open VS Code from the activated prompt using `code .` if installed. In VS Code choose the face-mask-ai interpreter.
2. Confirm unit/contract tests:
   ```bat
   python -m unittest discover -s tests -v
   ```
3. Start the API (terminal 1, leave open):
   ```bat
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   Open http://localhost:8000/docs and http://localhost:8000/health. If model loading fails, read the terminal error; check Python, Torch, Ultralytics and the model checksum.
4. Start UI in a second Anaconda Prompt, navigate to the same folder, activate the environment:
   ```bat
   conda activate face-mask-ai
   python -m streamlit run app.py
   ```
   Open http://localhost:8501. Upload your own photo, adjust confidence, and run detection. The UI calls the API. Camera capture is a still photo, not continuous webcam inference. Video analysis samples up to 30 frames and exports annotated JPGs + CSV; it is not tracking, full frame-by-frame video rendering or real-time monitoring.
5. Stop both servers using Ctrl+C.

## Architecture
Browser → Streamlit → HTTP POST /predict → FastAPI → Pillow validation → YOLO11n on CPU → JSON + annotated JPEG (base64). Model loaded once at startup; a lock protects the predictor from concurrent mutation. No uploaded image is intentionally persisted by the API, though multipart spooling may use temporary files. Video uploads use temporary files that are cleaned up.

## API
- GET /health: ready status and class names.
- GET /docs: interactive OpenAPI documentation.
- POST /predict multipart fields: file (JPEG/PNG/WebP, ≤8 MB), confidence (0.05–0.95, default 0.25), include_image (true/false). Return dimensions, detections with pixel coordinates, per-class counts, inference milliseconds and optional annotated image.
- Error codes: 400 invalid image; 413 too large; 422 request validation; 503 not ready; 500 inference failure.
- Example in Windows:
  ```bat
  curl.exe -X POST http://localhost:8000/predict -F "file=@sample.jpg" -F "confidence=0.25" -F "include_image=false"
  ```

## Docker (optional)
Install Docker Desktop, then:
```bash
docker compose up --build
```
Open http://localhost:8501 and http://localhost:8000/docs. CPU images may take several GB. Ports bound to localhost for safety. Stop with `docker compose down`. Docker build was not executed in the authoring environment.

## Environment
Variables: MODEL_DEVICE (cpu default), MODEL_PATH, MODEL_METADATA_PATH, MASK_API_URL (http://localhost:8000 default). .env.example is documentation; set variables in the shell or compose environment. In Anaconda Prompt, e.g. `set MASK_API_URL=http://localhost:8000`.

## Project directories
- models: trusted checkpoint, metadata and exported dependency version
- api: OpenAPI routes and typed schemas
- src: configuration, decoding, locked inference, annotated image rendering
- results: original held-out metrics and training plots; no raw dataset
- notebooks: Colab training pipeline
- tests: API contract tests using fake detector + checkpoint integrity tests
- .github/workflows: CI for model-independent tests

## Deployment and limitations
This is a production-oriented portfolio baseline. Actual checkpoint inference, UI interaction, Docker build and cloud deployment must be smoke-tested on a real environment. Unit tests do not prove model inference. To deploy publicly, host FastAPI separately from the Streamlit UI (set MASK_API_URL to its HTTPS URL), or deploy both via a container host. Add auth, TLS, reverse-proxy hard body-size limits including chunked requests, timeouts, rate limiting, monitoring, concurrency quotas and privacy/retention policies as needed. No automatic identity tracking. Do not use it as a certified health or safety enforcement system. Photos may contain people; use data you have permission to use.

## Licensing
Ultralytics code/models have AGPL-3.0 and commercial licensing options; review applicable terms before distribution or client work: https://www.ultralytics.com/license. Preserve source/dataset attribution. No blanket license is asserted over the trained weights or third-party dataset.
