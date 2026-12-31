# Nabz — Real-Time Urban Defect Perception & Inference Engine

> A modular computer-vision and API-contract architecture for transforming everyday public transport fleets into a continuous, privacy-preserving urban sensing network.

![Phase 1](https://img.shields.io/badge/Phase%201-Pothole%20Detector%20%26%20API%20(v1.0)-success)
![Roadmap](https://img.shields.io/badge/Phase%202-Multi--Class%20Urban%20Platform-blue)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Model-YOLOv8n-EE4C2C)
![FastAPI](https://img.shields.io/badge/Inference%20API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)

**Author:** Gurmaanpreet Singh Insan ([@GurmaanSidhu](https://github.com/GurmaanSidhu))  
**Context:** Academic research & systems engineering project (motivated by Smart India Hackathon problem statement **SIH26124**)  
**Repository Scope:** This public repository contains my **individual work** on Nabz—literature review, end-to-end system and contract design (`nabz_v1_spec.json`), dataset scoping, `YOLOv8n` training and evaluation, real-road video error analysis, and the containerized, in-memory FastAPI inference service. Downstream integration modules (spatial database, dashboard UI, replay runner, and alerting worker) are kept in a separate private repository.

---

## Table of Contents

1. [Motivation & Problem Framing](#1-motivation--problem-framing)
2. [Current Implementation vs. Full Platform Vision](#2-current-implementation-vs-full-platform-vision)
3. [System Architecture & Interface Contract](#3-system-architecture--interface-contract)
4. [Dataset Strategy & First-Principles ML Decisions](#4-dataset-strategy--first-principles-ml-decisions)
5. [Mathematical Formulation & Training Pipeline](#5-mathematical-formulation--training-pipeline)
6. [Quantitative Results & Threshold Justification](#6-quantitative-results--threshold-justification)
7. [Real-Road Video Evaluation & Error Analysis](#7-real-road-video-evaluation--error-analysis)
8. [Production Inference Service & Privacy by Design](#8-production-inference-service--privacy-by-design)
9. [Key Engineering & Research Takeaways](#9-key-engineering--research-takeaways)
10. [Repository Structure & Reproducibility](#10-repository-structure--reproducibility)
11. [Limitations & Phase 2 Roadmap](#11-limitations--phase-2-roadmap)
12. [Research Output & References](#12-research-output--references)
13. [License & Disclaimer](#13-license--disclaimer)

---

## 1. Motivation & Problem Framing

Municipal road and civic maintenance faces a structural sensing gap:

- **Manual inspections** are slow, labor-heavy, and sample only a small fraction of urban streets per cycle.
- **Dedicated roadside IoT sensors** demand high capital expenditure, power wiring, and ongoing maintenance across dense street grids.
- **Citizen complaint portals** produce sparse, unverified, and heavily duplicated reports.
- **Naive single-frame computer vision pipelines** suffer from false positives caused by shadows, glare, and patched asphalt—flooding human reviewers instead of automating triage.

Drive-by sensing research shows that instrumenting a small fraction of everyday city transit vehicles achieves wide spatio-temporal street coverage at low marginal cost (O'Keeffe et al., 2018). **Nabz** pairs opportunistic bus-fleet sensing with a **multi-frame spatial confirmation rule**: raw per-frame predictions are not treated as ground truth until repeated detections cluster within a tight geographic radius across consecutive frames.

---

## 2. Current Implementation vs. Full Platform Vision

This repository distinguishes strictly between what is trained, benchmarked, and runnable today (**Phase 1**) and what is specified in the system architecture and provisional patent design for subsequent expansion (**Phase 2**).

| Layer / Capability | Phase 1 (`v1.0` — Implemented Here) | Phase 2 (Architected / Planned) |
| :--- | :--- | :--- |
| **Road Potholes** | Single-class `YOLOv8n` (`best.pt`), evaluated on unseen test split and continuous road video | Hard-negative mining with local patched/repaired road surfaces |
| **Surface Cracks** | Observed as missed thin cracks in Phase 1 error analysis | Multi-class training for longitudinal, transverse, and alligator cracks |
| **Roadside Garbage / Waste** | Deferred after dataset-adequacy audit (`TACO`: 1,500 images) | Custom local dataset collection + illegal dumping class |
| **Streetlights, Footpaths & Drainage** | Scoped in full platform architecture & patent draft | Additional urban defect classes (broken streetlights, blocked footpaths, waterlogging/open drainage) |
| **Acquisition Hardware** | Recorded dash/phone road video (`road_test_final.mp4`) | Bus-mounted forward camera + edge-AI unit + GNSS + IMU sensors |
| **Edge Inference Runtime** | Dockerized FastAPI + PyTorch inference (`POST /detect`) | Quantized ONNX / TensorRT export for low-power onboard compute |
| **Defect Localization** | Camera capture position interface (`JSON` bounding boxes) | Monocular camera-height/pitch ground projection + road-network map snapping |
| **Confirmation & Deduplication** | Confidence threshold (`0.40`) locked in `nabz_v1_spec.json` | Downstream contract: `capture_id` deduplication, `10 m` PostGIS merge (`ST_DWithin`), `10`-hit confirmation |
| **Prioritization & Dispatch** | Safe alert-contract design (`console` default, masked phone logs, rate cap) | Severity × traffic-exposure scoring + route-optimized repair-crew dispatch |
| **Civic Portal & Streaming** | REST-first contract (`GET /health`, `POST /detect`) | Public lifecycle tracker (`Reported → Confirmed → Assigned → Fixed`) + optional Kafka stream ingestion |

---

## 3. System Architecture & Interface Contract

Rather than coupling PyTorch inference directly into application logic, I designed a **contract-first microservice boundary** (`nabz_v1_spec.json`). Locking input/output schemas, confidence thresholds, and failure behavior up front allowed the real AI model, stub detectors, and downstream storage/UI components to be developed and swapped independently without cross-service rewrites.

```mermaid
flowchart TB
    subgraph SRC["Input Layer"]
        VID["Phase 1: Video Frames\n(Recorded MP4 / Test Client)"]
        BUS["Phase 2: Bus-Mounted Edge Unit\n(Live Camera + GNSS + IMU)"]
    end

    subgraph THIS_REPO["This Public Repository (ML & Inference Core)"]
        INF["FastAPI + YOLOv8n Microservice\nGET /health | POST /detect\nIn-Memory RAM Decode Only"]
        SPEC["nabz_v1_spec.json\nMIN_CONFIDENCE = 0.40\nLocked JSON Schema"]
    end

    subgraph DOWNSTREAM["Downstream Integration Architecture (Private Repo / Phase 2)"]
        AGG["Spatial Aggregation & Confirmation\nDedupe capture_id | 10 m PostGIS Merge\nConfirm at >= 10 Hits"]
        OUT["Alerts & Live Map\n2 s Polling | Rate-Limited Notification\nMasked Logs (e.g. ******1234)"]
        P2["Phase 2: Multi-Class Urban Intelligence\nGround Localization | Priority Scoring\nCrew Routing | Public Status Portal"]
    end

    VID -- "multipart JPEG/PNG" --> INF
    BUS -. "Phase 2 edge stream" .-> INF
    SPEC -. "enforces schema & threshold" .-> INF
    INF -- "JSON boxes + conf + inference_ms" --> AGG
    AGG --> OUT
    AGG -. "confirmed civic defects" .-> P2
```

### API Contract (`nabz_v1_spec.json`)

| Endpoint | Method | Auth | Request | Response / Behavior |
| :--- | :---: | :---: | :--- | :--- |
| `/health` | `GET` | Internal | None | Service readiness, active model identifier, and weight-loaded flag |
| `/detect` | `POST` | Internal | `multipart/form-data` image (`JPEG`/`PNG`) | Pixel bounding boxes (`[x1, y1, x2, y2]`), class label, confidence (`>= 0.40`), and `inference_ms`; returns `[]` on clean frames |

Downstream ingestion interfaces specified in the same contract define `POST /api/v1/observations` (protected via `X-API-Key`), `10 m` spatial merging, `10`-hit confirmation, `console` default alerting with hourly caps (`MAX_SMS_PER_HOUR`), and read-only polling endpoints (`GET /api/v1/potholes`, `/stats`, `/alerts`) with masked recipient numbers.

**Illustrative `POST /detect` response payload:**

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

---

## 4. Dataset Strategy & First-Principles ML Decisions

Before writing training code, I evaluated candidate public datasets and model families against deployment constraints rather than jumping straight to multi-class training:

1. **Why Phase 1 Targets Potholes First:**
   - **Road damage benchmarks** such as **RDD2022** provide **47,420 annotated images** across multi-national roadways, including Indian roads (Arya et al., 2024)—giving solid signal for pavement distress.
   - **Outdoor waste benchmarks** such as **TACO** contain **1,500 images** (Proença & Simões, 2020), which is generally too sparse on its own to generalize reliably across varied Indian roadside clutter without dedicated local data collection.
   - Scoping Phase 1 to single-class `pothole` detection validated the entire perception-to-API pipeline cleanly before investing in multi-class local labeling.

2. **Why `YOLOv8n` Over Heavier Two-Stage Detectors:**
   - Two-stage detectors (e.g., Faster R-CNN) generate region proposals prior to classification, adding latency overhead that is poorly suited to continuous video streams on constrained hardware.
   - **`YOLOv8n` (Nano)** (~3.2M parameters) is a single-stage, anchor-free detector pretrained on Microsoft COCO (Lin et al., 2014; Redmon et al., 2016; Zeng & Zhong, 2024). Using transfer learning preserves low-level edge, texture, and shadow filters while fine-tuning only the task-specific detection head for road potholes.

3. **Resolution-Invariant Annotation Format (`data.yaml`):**
   - Ground-truth labels follow normalized YOLO format (`class_id x_center y_center width height` with coordinates scaled to `[0, 1]`). Dividing box geometry by source image dimensions lets mixed-resolution road imagery resize cleanly to `640 × 640` during training without corrupting bounding boxes.

---

## 5. Mathematical Formulation & Training Pipeline

### Loss Decomposition

During training, `YOLOv8n` optimizes a composite objective combining three terms:

- **`box_loss` (Complete-IoU / CIoU Loss):** Penalizes box overlap error, center-point distance, and aspect-ratio mismatch simultaneously (Zheng et al., 2019).
- **`cls_loss` (Binary Cross-Entropy Loss):** Measures classification error between `pothole` and road background.
- **`dfl_loss` (Distribution Focal Loss):** Refines bounding-box edge coordinates as probability distributions—useful for potholes, whose borders are jagged and irregular rather than sharp rectangles.

### Evaluation Metrics

Given predicted bounding box $B_{\text{pred}}$ and ground-truth box $B_{\text{gt}}$:

$$\text{IoU} = \frac{\vert{}B_{\text{pred}} \cap B_{\text{gt}}\vert{}}{\vert{}B_{\text{pred}} \cup B_{\text{gt}}\vert{}}$$

A prediction counts as a True Positive ($\text{TP}$) when $\text{IoU} \ge \tau$ (standard $\tau = 0.50$). Precision, Recall, and $F_1$ follow directly from $\text{TP}$, False Positives ($\text{FP}$), and False Negatives ($\text{FN}$):

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **`mAP@50`:** Mean Average Precision at $\tau = 0.50$.
- **`mAP@50–95`:** Average Precision computed across 10 stricter thresholds ($\tau \in \{0.50, 0.55, \dots, 0.95\}$), penalizing small localization discrepancies along rough road edges.

### Training Setup

| Parameter | Configuration | Purpose |
| :--- | :--- | :--- |
| Base Weights | `yolov8n.pt` (COCO-pretrained) | Transfer learning initialization |
| Classes | `nc = 1` (`['pothole']`) | Phase 1 controlled validation |
| Splits | Disjoint `train` / `val` / `test` | Held-out test evaluation on unseen images |
| Input Size | `imgsz = 640` | Uniform letterboxed GPU batching |
| Epochs | `50` | Stopped where validation loss flattened |
| Batch Size | `16` (`device=0`) | Stable gradient updates on Colab GPU |
| Checkpoint | `best.pt` (validation fitness) | Selected over final-epoch `last.pt` to avoid overfitting |
| Post-Processing | NMS inside `model.predict()` | Suppresses overlapping duplicate boxes on the same pothole |

---

## 6. Quantitative Results & Threshold Justification

### Held-Out Unseen Test Split

All primary metrics below were measured strictly on the **untouched test split** (excluded from training and checkpoint selection).

| Metric | Test Score | Practical Interpretation |
| :--- | :---: | :--- |
| **Precision (`P`)** | `0.681` (68.1%) | Roughly 7 of every 10 single-frame boxes correspond to real potholes |
| **Recall (`R`)** | `0.558` (55.8%) | Catches slightly over half of labeled potholes in any single isolated frame |
| **mAP@50** | `0.610` (61.0%) | Solid overall localization accuracy at standard 50% IoU overlap |
| **mAP@50–95** | `0.283` (28.3%) | Lower under tight overlap tolerances due to irregular, jagged pothole borders |
| **Peak F1 Score** | `0.67` at `0.430` | Best precision–recall balance sits near `0.430` confidence |
| **Selected Cutoff** | `MIN_CONFIDENCE = 0.40` | Locked inside the flat F1 plateau (`0.25–0.55`) |

> **Convergence & Generalization Note:** Over 50 epochs, training losses (`box_loss`, `cls_loss`, `dfl_loss`) fell smoothly while validation `mAP@50` climbed from roughly `0.40` to `~0.65` and validation `mAP@50–95` stabilized near `~0.30`. Validation box and DFL losses flattened between epochs 35 and 50, indicating clean convergence without severe overfitting. The modest gap between validation (`~0.65`) and unseen test (`0.610`) `mAP@50` reflects realistic generalization on new road images.

### Diagnostic Plots

*(Place exported figures in `docs/assets/` using these filenames to render automatically on GitHub.)*

![Training and Validation Loss and Metric Curves over 50 Epochs](docs/assets/results.jpg)
*Figure 1: 50-epoch training/validation loss curves (`box_loss`, `cls_loss`, `dfl_loss`) alongside precision, recall, `mAP@50`, and `mAP@50–95`.*

![F1-Confidence Curve for Pothole Class](docs/assets/BoxF1_curve.png)
*Figure 2: F1–Confidence curve peaking at `0.67` at `0.430` confidence and dropping sharply above `0.60`. Setting `MIN_CONFIDENCE = 0.40` keeps inference inside the optimal operating plateau rather than picking an arbitrary default like `0.25` or `0.70`.*

---

## 7. Real-Road Video Evaluation & Error Analysis

Benchmark metrics on static photos do not capture motion blur, perspective shifts, or repeated exposures. To probe real failure modes, I ran `best.pt` frame-by-frame via OpenCV on continuous road footage (`road_test_final.mp4`).

![Real-Road Video Detection Sample Frames](docs/assets/road_test_comparison.jpg)
*Figure 3: Sample frames from `road_test_final.mp4` highlighting multi-distance detection (`0.41–0.79` confidence), false positives on repaired asphalt patches, and missed thin cracks.*

### What Worked Well
- **Early detection (~10 m range) with monotonic confidence growth:** Potholes are detected at distance (`0.41`–`0.58` confidence) and tracked with tighter boxes and rising confidence (`0.65`–`0.79`) as the camera approaches.
- **High effective multi-frame coverage:** Across the test clip, almost every visible open pothole was captured at `>55%` confidence. While single-frame recall is `55.8%`, passing vehicles observe each road patch across many consecutive frames—providing ample observations for downstream multi-frame confirmation.

### Observed Failure Modes (Honest Diagnosis)
1. **Patched/repaired pothole false positives (`0.56`–`0.79` confidence):** Foreground asphalt patches in both sample frames (`0.79` and `0.56` left; `0.62` right) are flagged as active potholes because darker fill material and rough borders resemble open depressions from oblique viewing angles. Unlike fleeting shadow flickers, patches stay stationary across frames—so temporal voting alone cannot filter them out; **hard-negative training data** of repaired roads is required.
2. **Missed narrow surface cracks:** Thin longitudinal/margin cracks (visible on the left edge of the right frame) go undetected. Both lower pixel contrast in moving video and Phase 1's single-class (`pothole`) label space contribute to this miss, motivating a dedicated crack class in Phase 2 (Hamishebahar et al., 2022).

---

## 8. Production Inference Service & Privacy by Design

To turn a Colab weight file into a deployable engineering component, I packaged `best.pt` inside a containerized FastAPI microservice (`detector/app.py`):

- **Single startup weight load (`lifespan`):** Uses FastAPI's `@asynccontextmanager` lifespan hook to load `best.pt` into RAM once at container boot instead of reloading per HTTP request, avoiding repetitive disk I/O latency.
- **In-memory decoding (Privacy by Design):** Uploaded images are read as raw bytes (`await file.read()`), cast with `np.frombuffer(..., dtype=np.uint8)`, and decoded straight into memory via `cv2.imdecode()`. No raw road frames, pedestrian faces, or license plates are written to disk or persisted in databases.
- **Latency instrumentation:** Inference runtime is timed with `time.perf_counter()` (monotonic high-resolution clock) and returned in every JSON response (`inference_ms`) for benchmarking.
- **Portable containerization:** Built on `python:3.11-slim` with minimal OpenCV system dependencies (`libgl1`, `libglib2.0-0`) so `cv2` runs cleanly in headless Linux environments, served via `uvicorn` on port `8001`.
- **Automated contract verification (`pytest`):** Uses FastAPI's `TestClient` inside a context manager (triggering `lifespan` startup) plus synthetic in-memory JPEGs (`np.full` + `cv2.imencode`) to test `/health`, valid bounding-box JSON schema, and empty-list handling on undamaged frames—without depending on external fixture files.

---

## 9. Key Engineering & Research Takeaways

Building Nabz end-to-end surfaced several core lessons that extend beyond this specific dataset:

- **Metric selection should match physical geometry:** A `0.610` `mAP@50` paired with a `0.283` `mAP@50–95` does not automatically signal a broken model—jagged pavement defects yield lower strict-IoU overlap even when localization is operationally accurate for maintenance dispatch.
- **Thresholds belong to the system, not just the model:** Inspecting the F1 plateau (`BoxF1_curve.png`) and pairing it with downstream multi-frame spatial aggregation justifies trading slightly lower single-frame precision (`0.40` cutoff) for higher multi-frame recall.
- **Qualitative video testing exposes blind spots invisible in aggregate tables:** Static test scores alone would not have revealed that repaired asphalt patches systematically mimic open potholes across consecutive frames—changing the Phase 2 data collection plan directly.
- **Interface contracts prevent integration bottlenecks:** Designing `nabz_v1_spec.json` before scaling implementation enabled clean decoupling, mock/stub substitution, and repeatable testing across independent services.
- **Privacy is cheaper to enforce architecturally than retroactively:** Avoiding disk writes entirely in `POST /detect` reduces both storage overhead and personal-data exposure risk from day one.

---

## 10. Repository Structure & Reproducibility

```text
nabz/
├── specs/
│   └── nabz_v1_spec.json           # Frozen API schema, confidence threshold & spatial rules
├── detector/                       # Containerized FastAPI inference microservice
│   ├── app.py                      # /health & in-memory /detect endpoints
│   ├── best.pt                     # Phase 1 checkpoint (or attach via GitHub Releases / LFS)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── tests/
│       └── test_detector.py        # pytest contract & schema verification suite
├── training/                       # Reproducible training & video evaluation pipeline
│   ├── data.yaml                   # Normalized YOLO dataset config (nc: 1, pothole)
│   ├── train.py                    # YOLOv8n transfer learning (50 epochs, imgsz=640)
│   └── video_eval.py               # Frame-by-frame OpenCV inference script
├── docs/
│   └── assets/
│       ├── results.jpg
│       ├── BoxF1_curve.png
│       └── road_test_comparison.jpg
├── .gitignore
├── LICENSE
└── README.md
```

### Run the Inference Service Locally

```bash
git clone [https://github.com/GurmaanSidhu/nabz.git](https://github.com/GurmaanSidhu/nabz.git)
cd nabz/detector

# Option 1: Docker
docker build -t nabz-detector .
docker run -p 8001:8001 nabz-detector

# Option 2: Python virtual environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8001
```

Smoke-test both endpoints:

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/detect -F "file=@sample_road_frame.jpg"
```

### Run Automated Contract Tests

```bash
pytest detector/tests -v
```

### Reproduce Training & Unseen Test Evaluation

```python
from ultralytics import YOLO

# Transfer learning from COCO-pretrained YOLOv8n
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

# Evaluate strictly on the untouched test split
best_model = YOLO("nabz_runs/pothole_v1/weights/best.pt")
metrics = best_model.val(data="training/data.yaml", split="test")
```

---

## 11. Limitations & Phase 2 Roadmap

### Current Limitations
- Single trained class (`pothole`); narrow surface cracks and non-pothole civic anomalies are not yet supported.
- Patched/repaired asphalt false positives persist in oblique video until local hard-negative samples are added.
- Phase 1 evaluates against recorded road footage rather than calibrated bus-mounted camera + GNSS/IMU rigs.
- Bounding boxes currently provide image-space pixel coordinates rather than metric ground distance from the vehicle.

### Planned Phase 2 Milestones
1. **Hard-Negative & Adverse-Condition Data:** Collect local Indian road imagery featuring repaired/patched asphalt (as negative examples), wet/glare surfaces, shadows, and low-light scenes (Bučko et al., 2022; Zanevych et al., 2024).
2. **Multi-Class Civic Defect Detection:** Extend from single-class potholes to **longitudinal/transverse/alligator cracks**, **roadside garbage dumps**, **broken streetlights**, **blocked footpaths**, and **drainage/waterlogging hazards**.
3. **Edge-AI Optimization & Bus Hardware:** Export quantized **ONNX / TensorRT** models targeting low-power onboard compute modules paired with dash cameras, GNSS receivers, and IMU orientation sensors.
4. **Monocular Ground Localization & Map Snapping:** Project image detections onto road-plane coordinates using camera mounting height and tilt geometry, followed by road-network snapping.
5. **Severity Scoring, Route Optimization & Public Portal:** Prioritize confirmed defects by size and road traffic exposure, route repair crews with vehicle-routing solvers, and expose an open repair lifecycle tracker (`Reported → Confirmed → Assigned → Fixed`).
6. **Expanded Benchmarking:** Report per-class `mAP@50`, `mAP@50–95`, lighting/weather ablations, end-to-end FPS/latency on edge hardware, and false-confirmation reduction rates across real transit routes.

---

## 12. Research Output & References

- **IP Documentation:** Drafted a **Form 2 Provisional Patent Specification** (India) outlining the multi-modal bus-fleet civic monitoring, spatio-temporal confirmation, and automated maintenance dispatch architecture.

### References

1. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*. https://doi.org/10.1002/gdj3.260
2. Bučko, B., Lieskovská, E., Zábovská, K., & Zábovský, M. (2022). Computer Vision Based Pothole Detection under Challenging Conditions. *Sensors*, *22*, 8878. https://doi.org/10.3390/s22228878
3. Hamishebahar, Y., Guan, H., So, S., & Jo, J. (2022). A Comprehensive Review of Deep Learning-Based Crack Detection Approaches. *Applied Sciences*, *12*, 1374. https://doi.org/10.3390/app12031374
4. Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common Objects in Context. *arXiv*. https://doi.org/10.48550/arxiv.1405.0312
5. Ma, N., Fan, J., Wang, W., et al. (2022). Computer vision for road imaging and pothole detection: A state-of-the-art review of systems and algorithms. *arXiv*. https://doi.org/10.1093/tse/tdac026
6. O'Keeffe, K. P., Anjomshoaa, A., Strogatz, S. H., Santi, P., & Ratti, C. (2018). Quantifying the sensing power of crowd-sourced vehicle fleets. *arXiv*. https://doi.org/10.1073/pnas.1821667116
7. Proença, P. F., & Simões, P. (2020). TACO: Trash annotations in context for litter detection. *arXiv*. https://doi.org/10.48550/arxiv.2003.06975
8. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788. https://doi.org/10.1109/cvpr.2016.91
9. Zanevych, Y., Yovbak, V., Basystiuk, O., et al. (2024). Evaluation of Pothole Detection Performance Using Deep Learning Models Under Low-Light Conditions. *Sustainability*, *16*, 10964. https://doi.org/10.3390/su162410964
10. Zeng, J., & Zhong, H. (2024). YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model. *Scientific Reports*, *14*. https://doi.org/10.1038/s41598-024-62933-z
11. Zheng, Z., Wang, P., Liu, W., et al. (2019). Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. *arXiv*. https://doi.org/10.48550/arxiv.1911.08287

---

## 13. License & Disclaimer

- **License:** Project source code is released for academic and research use under the MIT License (see `LICENSE`). Third-party dependency **Ultralytics YOLOv8** is distributed under **AGPL-3.0** unless separately licensed under Ultralytics Enterprise terms.
- **Disclaimer:** Nabz is an independent academic research project and is not affiliated with or connected to any municipal authority or public dispatch infrastructure.
