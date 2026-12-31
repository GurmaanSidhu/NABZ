# Nabz — AI-Powered Mobile Urban Intelligence Platform

> Turning everyday public transport fleets into a continuous, privacy-preserving urban sensing network for automated civic defect detection, spatial confirmation, and maintenance dispatch.

![Status](https://img.shields.io/badge/Phase%201%20Status-Implemented%20(v1.0)-success)
![Phase 2](https://img.shields.io/badge/Phase%202-Full%20Multi--Class%20Roadmap-blue)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Model-YOLOv8n-EE4C2C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![PostGIS](https://img.shields.io/badge/Database-PostgreSQL%20%2F%20PostGIS-336791?logo=postgresql&logoColor=white)
![Next.js](https://img.shields.io/badge/Dashboard-Next.js%20%2F%20TypeScript-000000?logo=nextdotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Infra-Docker%20Compose-2496ED?logo=docker&logoColor=white)

**Nabz** is an academic research and systems engineering project (motivated by Smart India Hackathon problem statement **SIH26124**) exploring low-cost, drive-by civic monitoring. Instead of deploying expensive stationary IoT sensors across every street or relying on infrequent manual inspections, Nabz leverages cameras mounted on regular public buses to detect road and urban anomalies, filter out single-frame noise through spatio-temporal database aggregation, and route actionable work orders to maintenance teams.

**Current Release Scope (`v1.0` — Phase 1):** Implements and validates the complete end-to-end pipeline for **single-class road pothole detection** (`YOLOv8n` + FastAPI + PostGIS spatial deduplication + live Next.js/Leaflet dashboard + OpenCV replay + rate-limited alerting).  
**Target Platform Scope (Phase 2 — Full System):** Extends the frozen microservice architecture to multi-class urban defects (road cracks, roadside garbage dumps, broken streetlights, blocked footpaths, drainage/waterlogging), bus-mounted edge hardware, monocular ground localization, severity-based prioritization, repair-crew route optimization, and a municipal/public tracking portal.

---

## Table of Contents

1. [Problem Statement & Research Motivation](#1-problem-statement--research-motivation)
2. [Full System Scope vs. Current Release Status](#2-full-system-scope-vs-current-release-status)
3. [System Architecture & Work Packages](#3-system-architecture--work-packages)
4. [Service Contracts & REST API Specification](#4-service-contracts--rest-api-specification)
5. [Machine Learning Pipeline & Evaluation (`WP-ML`)](#5-machine-learning-pipeline--evaluation-wp-ml)
6. [Real-Road Video Evaluation & Error Analysis](#6-real-road-video-evaluation--error-analysis)
7. [Spatial Aggregation, Alerting & Privacy by Design](#7-spatial-aggregation-alerting--privacy-by-design)
8. [Repository Structure](#8-repository-structure)
9. [Quickstart & Reproducibility](#9-quickstart--reproducibility)
10. [Known Limitations (Phase 1)](#10-known-limitations-phase-1)
11. [Phase 2 Engineering Roadmap](#11-phase-2-engineering-roadmap)
12. [Research Output & Contributors](#12-research-output--contributors)
13. [References](#13-references)
14. [License & Disclaimer](#14-license--disclaimer)

---

## 1. Problem Statement & Research Motivation

Municipalities face a structural sensing bottleneck:
- **Manual inspections** are labor-intensive and cover only a small fraction of urban road networks per cycle.
- **Dedicated roadside sensors** require high capital expenditure, power wiring, and ongoing maintenance across dense city layouts.
- **Crowdsourced complaint apps** generate sparse, unverified, and heavily duplicated reports.
- **Naive single-frame CV pipelines** trigger high false-positive rates from shadows, glare, and road patches—overwhelming operators instead of automating triage.

Mathematical modeling of drive-by urban sensing demonstrates that instrumenting even a small fraction of everyday transit vehicles achieves broad spatio-temporal street coverage at low marginal cost (O'Keeffe et al., 2019). Nabz pairs this drive-by acquisition model with **multi-frame spatial confirmation**: an anomaly is only promoted and dispatched after repeated detections cluster within a tight geographic radius across consecutive passes.

---

## 2. Full System Scope vs. Current Release Status

To keep engineering claims transparent and auditable, the table below maps every capability from the full platform specification against its current implementation status.

| Component / Capability | Phase 1 (`v1.0` — Implemented) | Phase 2 (Planned / In Development) |
| :--- | :--- | :--- |
| **Road Pothole Detection** | Single-class `YOLOv8n` (`best.pt`), evaluated on unseen test split and real-road video | Hard-negative mining with local patched/repaired road surfaces |
| **Surface Crack Detection** | Not yet trained (thin cracks observed as missed in Phase 1) | Multi-class training for longitudinal, transverse, and alligator cracks |
| **Roadside Garbage / Waste** | Deferred after TACO dataset size analysis (1,500 images) | Custom local dataset collection + illegal dumping detection class |
| **Streetlights, Footpaths & Drainage** | Architectural schema scoped in system design & IP filing | Additional defect classes (broken streetlights, encroachments, waterlogging) |
| **Video & Telemetry Input** | OpenCV recorded video replay (`WP-D`) with simulated GPS jitter or CSV track | Live bus-mounted cameras, edge-AI compute unit, GPS, and IMU sensors |
| **Edge Optimization** | Containerized CPU/GPU PyTorch inference (`POST /detect`) | ONNX / TensorRT quantization for low-power onboard deployment |
| **Defect Localization** | Capture-vehicle GPS approximation with confidence-weighted averaging | Monocular camera-height/pitch ground projection + road-network map snapping |
| **Noise Filtering & Deduplication** | `0.40` confidence floor, `capture_id` deduplication, `10 m` PostGIS merge, `10`-hit confirmation | Adaptive distance/speed thresholds and cross-vehicle temporal decay |
| **Dispatch & Alerting** | Rate-limited alert engine (`console` default; optional Twilio/Fast2SMS, masked logs) | Severity × traffic-exposure scoring + route-optimized crew dispatch (`OSRM` / `OR-Tools`) |
| **Dashboard & Public Portal** | Next.js + Leaflet live polling map (`2 s` interval), amber/red markers, counters | Municipal work-order dashboard + public status tracker (`Reported → Confirmed → Assigned → Fixed`) |
| **High-Throughput Streaming** | Direct REST ingestion (`POST /api/v1/observations`) | Optional event-driven streaming ingestion (e.g., Kafka) for city-wide fleet scale |

---

## 3. System Architecture & Work Packages

The platform follows a **contract-first microservice architecture**. A frozen shared specification (`nabz_v1_spec.json`) locks REST payloads, confidence thresholds, and spatial rules so all five modules develop, test, and swap independently without cross-service rewrites.

```mermaid
flowchart TB
    subgraph INPUT["Input Layer"]
        D["WP-D: Video Replay CLI (Phase 1)\nRecorded MP4 + Simulated GPS / CSV Track"]
        BUS["Phase 2: Bus-Mounted Edge Unit\nLive Camera + GPS + IMU + ONNX/TensorRT"]
    end

    subgraph ML["Inference Service"]
        M["WP-ML: FastAPI + YOLOv8n\nPOST /detect (In-Memory RAM Only)\nGET /health"]
    end

    subgraph CORE["Backend, Spatial DB & Aggregation"]
        A["WP-A: FastAPI Backend + PostgreSQL/PostGIS\nPOST /api/v1/observations (X-API-Key)\nGET /potholes, /stats, /alerts"]
        C["WP-C: Aggregation & Alert Engine\nConf >= 0.40 | Dedupe capture_id\nST_DWithin 10 m Merge | Confirm >= 10 Hits"]
    end

    subgraph OUT["Presentation & Action Layer"]
        B["WP-B: Next.js + TypeScript + Leaflet\n2s Polling | Amber/Red Markers\nMasked Alert Logs"]
        S["Safe Alert Service\nSMS_PROVIDER=console (default)\nOptional Twilio / Fast2SMS (Rate-Limited)"]
        P2["Phase 2: Prioritization & Dispatch\nMonocular Ground Localization | OSRM / OR-Tools\nMunicipal Portal & Public Status Tracker"]
    end

    D -- "JPEG/PNG frame" --> M
    M -- "JSON boxes + conf + latency" --> D
    D -- "detections + GPS + capture_id" --> A
    BUS -. "Phase 2 live stream" .-> M
    A <--> C
    C -- "1 alert per confirmed record" --> S
    B -- "GET every 2 s" --> A
    C -. "Phase 2 confirmed anomalies" .-> P2
```

### Work Package Breakdown

| Package | Responsibility | Stack |
| :--- | :--- | :--- |
| **`WP-ML`** *(Lead / ML)* | Literature review, IP specification, dataset curation, `YOLOv8n` training, threshold tuning, road-video evaluation, Dockerized FastAPI inference service, contract tests | Python, PyTorch, Ultralytics `YOLOv8n`, OpenCV, FastAPI, Docker, `pytest` |
| **`WP-A`** *(Backend & DB)* | Async REST API, PostgreSQL/PostGIS spatial schema, GeoJSON/stats endpoints, auth/RBAC routes, API test suite | FastAPI, PostgreSQL, PostGIS, Redis (extended module), `pytest` |
| **`WP-B`** *(Map Dashboard)* | Real-time polling web UI, candidate (amber) vs. confirmed (red) markers, summary counters, 5 s confirmation pulse, offline disconnect banner, mock mode | Next.js, TypeScript, Leaflet |
| **`WP-C`** *(Aggregation & Alerts)* | Confidence filtering (`>= 0.40`), `capture_id` idempotency, PostGIS `10 m` spatial merging, `10`-detection confirmation, rate-limited notification dispatch | Python, PostGIS / SQLite spatial test harness, Twilio / Fast2SMS, `ruff`, `pytest` |
| **`WP-D`** *(Infra & Replay)* | Docker Compose stack, `.env.example`, drop-in `detector_stub`, OpenCV replay CLI with GPS jitter/CSV interpolation, `DEMO_SCRIPT.md`, 15 automated tests | Docker Compose, OpenCV, Python, `pytest` |

---

## 4. Service Contracts & REST API Specification

All inter-service communication conforms to `nabz_v1_spec.json`:

| Connection | Interface / Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `WP-D` → `WP-ML` | `GET /health` | Internal | Readiness check and active model identifier |
| `WP-D` → `WP-ML` | `POST /detect` | Internal | Multipart JPEG/PNG upload → JSON detections + `inference_ms` |
| `WP-D` → `WP-A` | `POST /api/v1/observations` | `X-API-Key` | Submits non-empty frame detections with GPS and unique `capture_id` |
| `WP-A` ↔ `WP-C` | `ingest_observation()` / `dispatch_confirmation_alert()` | Internal | Filters `< 0.40`, merges within `10 m` in PostGIS, confirms at `10` hits, triggers background alert |
| `WP-B` → `WP-A` | `GET /api/v1/potholes`, `/stats`, `/alerts` | Public read-only | Polled every `2 s` for map markers, counters, and masked alert logs |

### Example `POST /detect` Response

```json
{
  "detections": [
    {
      "class_name": "pothole",
      "confidence": 0.7462,
      "bbox": [412.5, 298.1, 569.3, 418.7]
    }
  ],
  "inference_ms": 24.6
}
```

Clean road frames with no detections above `MIN_CONFIDENCE = 0.40` return `"detections": []`, allowing the replay client to skip downstream write requests.

---

## 5. Machine Learning Pipeline & Evaluation (`WP-ML`)

### 5.1 Dataset Strategy & Phase 1 Scoping

A survey of open urban-defect datasets informed the phased rollout strategy:
- **Road damage benchmarks** such as **RDD2022** provide **47,420 annotated images** (>55,000 damage instances across six countries, including India) spanning longitudinal cracks, transverse cracks, alligator cracks, and potholes (Arya et al., 2024).
- **Litter/waste benchmarks** such as **TACO** contain **1,500 images** (4,784 annotations), which is insufficient on its own for reliable real-world generalization on Indian urban roads without custom local data collection (Proença & Simões, 2020).

Accordingly, Phase 1 isolates **single-class `pothole` detection** to validate the full ingestion-to-confirmation pipeline before investing in multi-class local annotation for Phase 2.

### 5.2 Model Architecture & Training Configuration

We selected pretrained **`YOLOv8n` (Nano)** (~3.2M parameters) via transfer learning from Microsoft COCO weights (Lin et al., 2014). Compared to two-stage detectors such as Faster R-CNN, `YOLOv8n` is a single-stage anchor-free detector with a decoupled head, keeping inference latency low enough for frame-by-frame road video and future edge hardware deployment (Redmon et al., 2016; Zeng & Zhong, 2024).

| Hyperparameter / Setting | Value | Rationale |
| :--- | :--- | :--- |
| Base Architecture | `yolov8n.pt` (COCO-pretrained) | Lightweight (~3.2M params) for real-time video & future edge export |
| Task / Classes | Detection, `nc = 1` (`['pothole']`) | Phase 1 focused validation |
| Image Resolution | `imgsz = 640` | Uniform letterboxed tensor input (`640 × 640`) |
| Training Epochs | `50` | Validation losses leveled near epochs 35–50 without overfitting |
| Batch Size | `16` | Balanced GPU memory usage and gradient stability (`device=0`) |
| Checkpoint Selection | `best.pt` | Best validation fitness checkpoint across all epochs |
| Bounding-Box Loss | CIoU (`box_loss`) + DFL (`dfl_loss`) + BCE (`cls_loss`) | Improves localization on irregular pothole borders (Zheng et al., 2019) |
| Label Format | Normalized YOLO (`class x_c y_c w h` ∈ `[0, 1]`) | Resolution-invariant scaling across mixed cameras |

### 5.3 Evaluation Metric Formulation

Given ground-truth box $B_{\text{gt}}$ and predicted box $B_{\text{pred}}$, **Intersection over Union (IoU)** determines true positives ($\text{IoU} \ge 0.50$):

$$\text{IoU} = \frac{\vert{}B_{\text{pred}} \cap B_{\text{gt}}\vert{}}{\vert{}B_{\text{pred}} \cup B_{\text{gt}}\vert{}}$$

From True Positives ($\text{TP}$), False Positives ($\text{FP}$), and False Negatives ($\text{FN}$):

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 5.4 Quantitative Results (Held-Out Unseen Test Split)

All headline numbers below were evaluated strictly on the **untouched test split** (never used during training or checkpoint selection).

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **Precision (`P`)** | `0.681` (68.1%) | ~7 of every 10 single-frame predictions correspond to labeled potholes |
| **Recall (`R`)** | `0.558` (55.8%) | Detects over half of labeled potholes within any single standalone frame |
| **mAP@50** | `0.610` (61.0%) | Overall detection accuracy at standard 50% IoU overlap |
| **mAP@50–95** | `0.283` (28.3%) | Stricter average across IoU `0.50`–`0.95`; lower due to jagged, irregular pothole edges |
| **Peak F1 Score** | `0.67` @ `0.430` | Optimal precision–recall balance occurs near `0.430` confidence |
| **Production Cutoff** | `MIN_CONFIDENCE = 0.40` | Locked in `nabz_v1_spec.json` inside the flat peak F1 plateau (`0.25–0.55`) |

> **Note on Validation vs. Test Curves:** Across 50 epochs, training losses (`box_loss`, `cls_loss`, `dfl_loss`) decreased monotonically while validation `mAP@50` plateaued around `~0.65` and validation `mAP@50–95` stabilized near `~0.30` during epochs 35–50. Held-out test metrics are slightly lower (`0.610` / `0.283`), reflecting expected generalization on unseen roads.

#### Visual Diagnostics

*(Upload your exported plots to `docs/assets/` using the filenames below to render automatically on GitHub.)*

- **Training & Validation Curves (50 Epochs):** `docs/assets/results.jpg`  
  ![Training and Validation Curves](docs/assets/results.jpg)
- **F1-Confidence Curve (Threshold Justification):** `docs/assets/BoxF1_curve.png`  
  ![F1-Confidence Curve](docs/assets/BoxF1_curve.png)

> *Why the operating threshold is `0.40`:* The F1 curve peaks at `0.67` at `0.430` and declines steeply past `0.60`. Setting `MIN_CONFIDENCE = 0.40` preserves recall inside the peak plateau while downstream 10-detection spatial confirmation suppresses isolated false positives.

---

## 6. Real-Road Video Evaluation & Error Analysis

Beyond static benchmark images, `best.pt` was evaluated frame-by-frame on continuous recorded road footage (`road_test_final.mp4`):

![Sample Road Video Inference](docs/assets/road_test_comparison.jpg)

### Observed Strengths
- **Early multi-distance detection:** Potholes are picked up from roughly **10 m away**, with bounding boxes stabilizing and confidence rising as the camera approaches (distant detections around `0.41–0.58`, foreground potholes reaching `0.65–0.79`).
- **Strong multi-frame coverage:** Across the tested stretch, nearly every visible open pothole was boxed above `55%` confidence—providing ample consecutive frames for the backend's 10-hit confirmation threshold even when single-frame recall is `55.8%`.

### Honest Error Analysis (Failure Modes)
1. **False positives on patched/repaired potholes (`0.56–0.79` confidence):** Dark asphalt patches with rough repaired borders visually resemble open potholes from oblique dashcam angles. Because patches persist across consecutive frames, multi-frame counting alone cannot suppress them—requiring **hard-negative training samples** of repaired roads in Phase 2.
2. **Missed narrow surface cracks:** Thin linear cracks along road margins are missed in moving video, reflecting both motion/resolution constraints and Phase 1's single-class (`pothole`) training scope.

---

## 7. Spatial Aggregation, Alerting & Privacy by Design

### Spatio-Temporal Confirmation Logic (`WP-C`)
1. Drop any detection with `confidence < 0.40` or a duplicate `capture_id` (ensuring idempotent re-runs).
2. Query PostgreSQL/PostGIS for an existing candidate pothole within a **`10 m` spatial radius** (`ST_DWithin`).
3. If none exists, create a **Candidate** record (`count = 1`, displayed **amber** on the map). Otherwise, attach the observation, increment `count`, and refine coordinates via confidence-weighted averaging.
4. When `count >= 10`, promote the record to **Confirmed** (displayed **red** with a 5 s dashboard pulse) and dispatch **at most one** background alert (enforced via database uniqueness constraint and `MAX_SMS_PER_HOUR` rate limit).

### Privacy & Safety Guardrails
- **Zero raw image persistence:** Uploaded frames in `POST /detect` are read as raw bytes (`await file.read()`), decoded strictly in RAM via `np.frombuffer()` + `cv2.imdecode()`, passed to inference, and garbage-collected immediately. No road photos, pedestrian faces, or license plates are written to disk or database storage.
- **Safe default notification mode:** `SMS_PROVIDER` defaults to `console` (log-only). Optional live Twilio/Fast2SMS alerts target a single configured test recipient (`ALERT_PHONE_NUMBER`) and appear masked (`******1234`) in API responses and UI logs.
- **Zero unauthorized external contact:** No government portals, municipal APIs, or automated emails are connected in this academic build.
- **Secret management:** Credentials load exclusively from environment variables (`.env` is gitignored; only `.env.example` is committed). Write endpoints enforce `X-API-Key` validation.

---

## 8. Repository Structure

*(Reference monorepo layout—adjust folder names if organizing work packages across separate branches or directories.)*

```text
nabz/
├── specs/
│   └── nabz_v1_spec.json         # Frozen API contracts, thresholds & spatial rules
├── detector/                     # WP-ML: YOLOv8n FastAPI microservice
│   ├── app.py                    # In-memory /health and /detect endpoints
│   ├── best.pt                   # Exported Phase 1 weights (or downloaded via release/LFS)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── tests/
│       └── test_detector.py      # pytest contract suite
├── training/                     # Reproducible Colab/PyTorch training & eval scripts
│   ├── data.yaml                 # Dataset split config (nc: 1, names: ['pothole'])
│   ├── train.py                  # YOLOv8n fine-tuning (50 epochs, imgsz=640)
│   └── video_eval.py             # Frame-by-frame OpenCV inference script
├── backend/                      # WP-A: Async FastAPI + PostgreSQL/PostGIS backend
├── aggregation/                  # WP-C: Spatial merge, 10-hit confirmation & alert engine
├── frontend/                     # WP-B: Next.js + TypeScript + Leaflet dashboard
├── replay/                       # WP-D: OpenCV replay CLI, GPS jitter & detector_stub
├── docs/
│   ├── DEMO_SCRIPT.md            # Step-by-step local demo guide
│   └── assets/                   # results.jpg, BoxF1_curve.png, road_test_comparison.jpg
├── docker-compose.yml
├── .env.example
├── LICENSE
└── README.md
```

---

## 9. Quickstart & Reproducibility

### Option A — Full Stack via Docker Compose

```bash
git clone [https://github.com/GurmaanSidhu/nabz.git](https://github.com/GurmaanSidhu/nabz.git)
cd nabz

cp .env.example .env
# Defaults keep SMS_PROVIDER=console (safe log-only mode)

docker compose up --build
```

Verify the detector microservice is live:

```bash
curl http://localhost:8001/health
# Expected: {"status":"ok","model":"yolov8n-pothole","ready":true}

curl -X POST http://localhost:8001/detect \
  -F "file=@sample_road_frame.jpg"
```

### Option B — Running the ML Detector Standalone (`WP-ML`)

```bash
cd detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8001
```

### Reproducing Model Training & Test Evaluation

```python
from ultralytics import YOLO

# 1. Fine-tune pretrained YOLOv8n (transfer learning from COCO)
model = YOLO("yolov8n.pt")
model.train(
    data="training/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    project="nabz_runs",
    name="pothole_v1"
)

# 2. Evaluate strictly on the untouched test split
best_model = YOLO("nabz_runs/pothole_v1/weights/best.pt")
metrics = best_model.val(data="training/data.yaml", split="test")
```

### Running Automated Verification Checks

```bash
# WP-ML detector contract tests
pytest detector/tests -v

# WP-A backend API tests
pytest backend/tests/test_api.py -v

# WP-C aggregation tests & lint
pytest aggregation/tests -v
ruff check aggregation/

# WP-D replay & stub tests (15/15 checks)
pytest replay/tests -v

# WP-B dashboard lint & production build
cd frontend && npm run lint && npm run build
```

---

## 10. Known Limitations (Phase 1)

- **Simulated vehicle GPS:** Phase 1 attaches synthetic GPS jitter or a pre-recorded CSV track to recorded road footage rather than live GNSS telemetry.
- **Single defect class:** Only `pothole` is currently trained; thin surface cracks and non-pothole urban issues remain Phase 2 targets.
- **Patched-asphalt false positives:** Dark, rough-edged repaired patches can trigger repeated false positives across frames until hard-negative data is added.
- **Vehicle-position approximation:** Stored coordinates reflect camera capture position rather than true ground-projected distance from the lens to the road defect.
- **Route normalization across parallel branches:** `WP-ML`, `WP-B`, `WP-C`, and `WP-D` adhere strictly to `nabz_v1_spec.json`; extended standalone features in `WP-A` (e.g., JWT auth, RBAC, Redis caching, alternate ingestion routes) require final endpoint alignment for unified production deployment.

---

## 11. Phase 2 Engineering Roadmap

Because `POST /detect` and `/api/v1/observations` decouple sensing from aggregation and presentation, the following planned upgrades slot directly into the existing platform:

1. **Data Expansion & Hard-Negative Mining:** Curate local Indian road imagery spanning varied lighting, monsoon waterlogging/glare, and night conditions; explicitly add **repaired/patched asphalt as negative samples** to suppress patch false positives.
2. **Multi-Class Urban Defect Model:** Retrain multi-class detectors covering:
   - Road surface defects: potholes, longitudinal/transverse/alligator cracks.
   - Civic cleanliness & safety: roadside garbage dumps, blocked footpaths, damaged drainage/open manholes, broken streetlights.
3. **Edge-AI Bus Hardware Deployment:** Package quantized **ONNX / TensorRT** models onto low-power onboard compute modules paired with forward-facing dash cameras, GNSS receivers, and IMU orientation sensors on public transit buses.
4. **Monocular Ground Localization & Map Snapping:** Estimate real-world defect coordinates via camera mounting height, pitch/tilt geometry, and road-network map matching instead of raw vehicle GPS.
5. **Severity Scoring & Automated Crew Routing:** Rank confirmed defects by defect size/persistence and road traffic exposure, then assign maintenance crews via vehicle routing optimization (**OSRM** + **OR-Tools**).
6. **Municipal Integration & Public Transparency Portal:** Connect confirmed work orders to official civic ticketing systems and expose an open lifecycle tracker (`Reported → Confirmed → Assigned → Fixed`).
7. **Evaluation Benchmarks:** Track per-class `mAP@50`, `mAP@50–95`, precision–recall under low-light/wet conditions, end-to-end edge latency (FPS), and false-confirmation reduction rate across real transit corridors.

---

## 12. Research Output & Contributors

- **Research & IP Documentation:** Full system architecture, literature review, and a drafted **Form 2 Provisional Patent Specification** (India) covering the multi-modal bus-fleet civic monitoring and automated dispatch pipeline.

### Contributors

| Contributor | Work Package | Scope |
| :--- | :--- | :--- |
| **Gurmaanpreet Singh Insan** ([@GurmaanSidhu](https://github.com/GurmaanSidhu)) | `WP-ML` *(Project & ML Lead)* | Research, IP specification, API contract design, dataset prep, `YOLOv8n` training, road-video evaluation, Dockerized FastAPI detector |
| **Mohit Lalotra** | `WP-A` | Async FastAPI backend, PostgreSQL/PostGIS schema, GeoJSON/stats APIs, auth/RBAC & API tests |
| **Hardev Singh Bali** | `WP-B` | Next.js + TypeScript + Leaflet live polling dashboard, UI states & mock mode |
| **Gurwinder Singh** | `WP-C` | PostGIS `10 m` spatial merging, `capture_id` deduplication, `10`-hit confirmation & rate-limited alerting |
| **Subham Singh** | `WP-D` | Docker Compose orchestration, `.env.example`, `detector_stub`, OpenCV replay CLI & 15 automated tests |

*Developed at the School of Computer Science and Engineering, Lovely Professional University, Punjab, India.*

---

## 13. References

1. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*, 11(4), 846–862. https://doi.org/10.1002/gdj3.260
2. Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common Objects in Context. *arXiv:1405.0312*. https://doi.org/10.48550/arXiv.1405.0312
3. Ma, N., Fan, J., Wang, W., et al. (2022). Computer vision for road imaging and pothole detection: A state-of-the-art review of systems and algorithms. *Transportation Safety and Environment*, 4(4), tdac026. https://doi.org/10.1093/tse/tdac026
4. O'Keeffe, K. P., Anjomshoaa, A., Strogatz, S. H., Santi, P., & Ratti, C. (2019). Quantifying the sensing power of vehicle fleets. *Proceedings of the National Academy of Sciences*, 116(26), 12752–12757. https://doi.org/10.1073/pnas.1821667116
5. Proença, P. F., & Simões, P. (2020). TACO: Trash annotations in context for litter detection. *arXiv:2003.06975*. https://doi.org/10.48550/arXiv.2003.06975
6. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788. https://doi.org/10.1109/cvpr.2016.91
7. Zeng, J., & Zhong, H. (2024). YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model. *Scientific Reports*, 14(1). https://doi.org/10.1038/s41598-024-62933-z
8. Zheng, Z., Wang, P., Liu, W., Li, J., Ye, R., & Ren, D. (2020). Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. *Proceedings of the AAAI Conference on Artificial Intelligence* (`arXiv:1911.08287`). https://doi.org/10.48550/arXiv.1911.08287

---

## 14. License & Disclaimer

- **License:** Project source code is released for academic and research use under the MIT License (see `LICENSE`). Note that third-party dependency **Ultralytics YOLOv8** is distributed under **AGPL-3.0** unless licensed separately under Ultralytics Enterprise terms.
- **Disclaimer:** Nabz Phase 1 is an independent academic research prototype and is **not** affiliated with or connected to any municipal authority or government dispatch infrastructure. All test alerts run in safe `console` mode by default.
