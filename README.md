<div align="center">

# MaskVision — Face Mask Detection AI

**End-to-End Computer Vision Application | YOLO11n · FastAPI · Streamlit · Docker**

Detect correct, missing, and incorrectly worn face masks in images, camera captures, and sampled video frames.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://face-mask-detection-arif.streamlit.app/)
[![REST API](https://img.shields.io/badge/REST%20API-FastAPI-009688?logo=fastapi&logoColor=white)](https://face-mask-detection-xvz9.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-YOLO11n-6C3CE9)](https://docs.ultralytics.com/models/yolo11/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![CI](https://github.com/arif-miah-ai/face-mask-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/arif-miah-ai/face-mask-detection/actions/workflows/ci.yml)

Developed by **Arif Miah**

</div>

## Live application

| Resource | Link |
|---|---|
| Streamlit application | [Launch MaskVision](https://face-mask-detection-arif.streamlit.app/) |
| FastAPI Swagger documentation | [Explore the REST API](https://face-mask-detection-xvz9.onrender.com/docs) |
| API health endpoint | [Check backend readiness](https://face-mask-detection-xvz9.onrender.com/health) |
| Source code | [GitHub repository](https://github.com/arif-miah-ai/face-mask-detection) |

> The demo uses free cloud infrastructure. The backend may sleep when idle, so the first request can be slow. The live UI and API connectivity have been verified; cloud inference performance and resource limits should be tested separately.

## Overview

MaskVision is a production-oriented AI engineering portfolio project that takes a custom object detection model from data preparation and GPU training to a deployable application. It detects and localizes faces with three mask-wearing states, returns confidence scores and bounding boxes, and lets users inspect or export the prediction results.

The system separates the browser-facing Streamlit interface from the FastAPI inference service. Training runs in Google Colab; inference uses a saved checkpoint and does not require downloading the original dataset.

### Features

- **Image detection** — upload JPEG, PNG, or WebP files and compare original and annotated images.
- **Camera capture** — take a still photo and analyze it; this is not a continuous webcam stream.
- **Video analysis** — process up to 30 sampled frames and export annotated images with a frame-level CSV; no person tracking or continuous video rendering.
- **Configurable confidence threshold** — balance sensitivity and confidence filtering.
- **Detection results** — class labels, counts, confidence values, pixel bounding boxes, and inference timing.
- **Downloadable outputs** — annotated JPEG, JSON prediction data, and video frame analysis ZIP.
- **Typed REST API** — interactive OpenAPI documentation, readiness checks, image validation, and structured errors.
- **Deployment workflow** — Docker containers, Docker Compose, automated API contract tests, GitHub Actions, and separate cloud backend/frontend hosting.

## Model performance

The metrics below are from the saved, held-out test evaluation, not training accuracy.

| Metric | Result |
|---|---:|
| **mAP@50** | **85.03%** |
| mAP@50–95 | 58.15% |
| mAP@75 | 69.74% |
| Precision | 84.20% |
| Recall | 80.37% |
| F1 (harmonic mean of macro precision and recall) | 82.24% |
| Test images | 85 |

### Per-class detection performance

| Class | AP@50–95 |
|---|---:|
| `with_mask` | 63.97% |
| `without_mask` | 57.98% |
| `mask_weared_incorrect` | 52.49% |

The incorrectly worn mask class has relatively few training annotations and lower held-out AP. More representative images and class-specific error analysis are useful next steps.

**Qualitative evaluation — ground truth vs. predictions**

![Held-out test predictions](results/test_predictions.png)

<details>
<summary>View training curves and confusion matrix</summary>

![Training curves](results/training_plots/results.svg)

![Held-out normalized confusion matrix](results/test_plots/confusion_matrix_normalized.svg)

</details>

Raw evaluation artifacts: [test metrics](results/test_metrics.json) · [per-class AP](results/per_class_ap.csv) · [training history](results/training_results.csv).

The original Colab GPU evaluation recorded approximately 8.24 ms of model inference per image (excluding preprocessing, postprocessing and network overhead). This is **not** a laptop or Render CPU latency benchmark.

## Dataset and training

| Item | Details |
|---|---|
| Dataset | [MakeML Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) |
| Images | 853 |
| Annotation format | PASCAL VOC XML → YOLO labels |
| Train / validation / test | 598 / 170 / 85 images |
| Model | YOLO11n, initialized from pretrained weights |
| Image size | 640 × 640 |
| Batch size | 16 |
| Training run | 61 completed epochs; 100 requested |
| Random seed | 42 |
| Framework | Ultralytics 8.4.250 / PyTorch |
| Training environment | Google Colab GPU |
| Checkpoint | [models/best.pt](models/best.pt), approximately 5.5 MB |

Training workflow: dataset validation → EDA → bounding-box visualization → exact-duplicate grouping and split → VOC-to-YOLO conversion → transfer learning → held-out evaluation → artifact export.

The [Colab notebook](notebooks/model_training.ipynb), [split manifest](results/split_manifest.csv), [model metadata](models/model_metadata.json) and [training results](results/training_results.csv) are included for reproducibility. Byte-identical images are grouped to avoid exact-duplicate leakage; this does not guarantee isolation of visually similar frames or related scenes.

| Class | Train boxes | Validation boxes | Test boxes |
|---|---:|---:|---:|
| With mask | 2,291 | 597 | 344 |
| Without mask | 530 | 114 | 73 |
| Incorrect mask | 94 | 11 | 18 |

## System architecture

```mermaid
flowchart TD
    A[Dataset: images and VOC annotations] --> B[EDA and preprocessing]
    B --> C[Colab GPU: YOLO11n training]
    C --> D[Held-out evaluation]
    D --> E[best.pt and metadata]
    E --> F[FastAPI inference service: Render]
    G[Browser] --> H[Streamlit client: Community Cloud]
    H -->|Multipart POST /predict| F
    F --> I[Validate and decode image]
    I --> J[YOLO11n CPU inference]
    J --> K[Bounding boxes and annotations]
    K -->|JSON and annotated JPEG| H
    H --> G
```

The API loads the checkpoint at startup, verifies its SHA-256 checksum and class mapping against metadata, and serializes access to the YOLO predictor with a lock.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.13 |
| Object detection | YOLO11n, Ultralytics, PyTorch |
| Image and video processing | Pillow, OpenCV |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Testing | unittest, FastAPI TestClient |
| Containerization | Docker, Docker Compose |
| CI | GitHub Actions |
| Model training | Google Colab |
| Cloud hosting | Render (API), Streamlit Community Cloud (UI) |

## Repository structure

```text
face-mask-detection/
├── api/
│   ├── main.py                   # FastAPI endpoints
│   └── schemas.py                # Response schemas
├── src/
│   ├── config.py                 # Configuration and limits
│   ├── inference.py              # Checkpoint loading and prediction
│   ├── preprocessing.py          # Image validation and decoding
│   └── utils.py                  # Annotated result rendering
├── models/
│   ├── best.pt
│   ├── model_metadata.json
│   └── requirements-model.txt
├── notebooks/
│   └── model_training.ipynb
├── results/
│   ├── training_plots/
│   ├── test_plots/
│   ├── test_predictions.png
│   ├── test_metrics.json
│   ├── per_class_ap.csv
│   └── training_results.csv
├── tests/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── app.py                        # Streamlit interface
├── Dockerfile                    # Local container targets
├── Dockerfile.render             # Render API image
├── docker-compose.yml
├── requirements-api.txt
├── requirements-ui.txt
├── requirements-dev.txt
├── requirements.txt
└── README.md
```

## Local setup

Clone the repository (authenticate with GitHub if it is private):

```bash
git clone https://github.com/arif-miah-ai/face-mask-detection.git
cd face-mask-detection
```

Create a Python environment and install CPU dependencies:

```bash
conda create -n face-mask-ai python=3.13 -y
conda activate face-mask-ai
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
```

The model was originally trained with a CUDA-enabled PyTorch build. CPU wheels are intentional for local inference.

**Terminal 1 — start FastAPI**

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Swagger UI: http://localhost:8000/docs
- API health: http://localhost:8000/health

**Terminal 2 — start Streamlit**

Open another terminal in the repository directory, activate the same environment, then run:

```bash
conda activate face-mask-ai
python -m streamlit run app.py
```

Open http://localhost:8501. Keep both servers running during inference.

### Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `MASK_API_URL` | `http://localhost:8000` | Backend base URL used by Streamlit |
| `MODEL_DEVICE` | `cpu` | Inference device |
| `MODEL_PATH` | `models/best.pt` (project-relative default) | Trusted checkpoint |
| `MODEL_METADATA_PATH` | `models/model_metadata.json` (project-relative default) | Class mapping and checksum |

The `.env.example` documents supported settings; use shell variables or deployment environment settings to configure them.

## REST API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Model readiness |
| GET | `/docs` | Interactive OpenAPI documentation |
| POST | `/predict` | Image inference |

`POST /predict` accepts multipart form data:

| Field | Type | Description |
|---|---|---|
| `file` | File | JPEG, PNG, or WebP; max 8 MB, 12 megapixels and 6,000 pixels per side |
| `confidence` | Float | 0.05–0.95; default 0.25 |
| `include_image` | Boolean | Include an annotated JPEG encoded as Base64; default true |

### Example request

On Windows, use `curl.exe`; on Linux/macOS, use `curl`. Replace `sample.jpg` with a file you have permission to use.

```bash
curl.exe -X POST "http://localhost:8000/predict" -F "file=@sample.jpg" -F "confidence=0.25" -F "include_image=false"
```

### Example response (illustrative, not a benchmark)

```json
{
  "image_width": 640,
  "image_height": 480,
  "confidence_threshold": 0.25,
  "inference_ms": 125.4,
  "total_detections": 1,
  "counts": {
    "with_mask": 1,
    "without_mask": 0,
    "mask_weared_incorrect": 0
  },
  "detections": [
    {
      "class_id": 0,
      "class_name": "with_mask",
      "confidence": 0.91,
      "bbox_xyxy": [80.0, 60.0, 205.0, 230.0]
    }
  ],
  "annotated_image_base64": null
}
```

Invalid images and oversized requests are rejected; failed inference returns a structured error. The public demo is not intended for unrestricted production traffic.

## Docker and cloud deployment

### Local Docker Compose

With Docker Engine or Docker Desktop installed and running:

```bash
docker compose up --build -d
docker compose ps
```

The compose configuration uses separate backend and frontend containers, with an API readiness check and internal service networking. Open http://localhost:8501 and http://localhost:8000/docs.

```bash
docker compose down
```

The Render Docker build and backend startup succeeded. Local Docker Compose testing is separate and not yet verified.

### Cloud services

- **Render API:** Docker runtime, `Dockerfile.render`, CPU inference, `/health` readiness endpoint.
- **Streamlit Community Cloud:** frontend connects to the Render HTTPS API through `MASK_API_URL`.
- **GitHub Actions:** automated model-independent checks on commits and pull requests.

Set this Streamlit cloud configuration in app secrets / environment settings:

```toml
MASK_API_URL = "https://face-mask-detection-xvz9.onrender.com"
```

The live UI and backend connection have been observed. The free Render instance has limited CPU/RAM; cloud latency, full prediction testing and concurrency capacity are not guaranteed.

## Testing

```bash
python -m unittest discover -s tests -v
```

Nine automated tests passed in the project authoring environment:

- API health response
- Prediction response schema and annotated image
- JSON-only prediction
- Invalid image rejection
- Confidence threshold validation
- Oversized upload rejection
- Checkpoint integrity and metadata consistency
- Image decoding
- Empty image rejection

These contract tests use a fake detector and do not establish real model accuracy. Real model quality is reported separately from the held-out evaluation.

## Limitations and next steps

- Improve incorrect-mask class coverage and assess errors across lighting, distance and occlusion.
- Benchmark CPU and cloud inference latency; evaluate ONNX export and quantization if appropriate.
- Add robust API authentication, rate limits, reverse-proxy upload caps, bounded concurrent requests, and observability before production use.
- Validate deployment end to end with real image and video inputs; add real-inference CI smoke tests.
- Add optional object tracking and continuous video streaming only after measuring resource needs.

This is a portfolio demonstration, not a certified medical, safety, or compliance system. Video counts are detections per sampled frame and **not unique individuals**. Use images you are authorized to process, and do not upload sensitive or personal images to a public demo.

## Attribution and licensing

- **Dataset:** MakeML Mask Dataset, distributed on Kaggle by Larxel / andrewmvd. [Dataset page](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection).
- **Model framework:** [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
- **Licensing:** Review [Ultralytics licensing](https://www.ultralytics.com/license) and the dataset's applicable terms before redistributing weights or using this project commercially. This README does not assert a blanket license over third-party assets or model weights.

## Author

**Arif Miah** — AI Engineering Portfolio  
B.Sc. and M.Sc. in Computer Science and Engineering

[GitHub](https://github.com/arif-miah-ai) · [LinkedIn](https://www.linkedin.com/in/arif-miahai/) · [Live project](https://face-mask-detection-arif.streamlit.app/)

---

*Built as an end-to-end AI engineering project, from custom model training to cloud-hosted inference.*
