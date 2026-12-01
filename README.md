# Privacy-First Offline Intelligent Document Redaction System

Standalone, 100% offline desktop application for multi-modal PII detection (OCR + Hybrid NLP + Computer Vision), human-in-the-loop verification, and verified irreversible PDF sanitization.

## Team (MCA Semester IV — CUSAT)
- **Vineeth** — Architecture, Ingestion, OCR, CV Face & QR Detection, Irreversible Redaction
- **Mekhana** — Hybrid PII/NLP Detection, Validators, Synthetic Benchmark & Evaluation
- **Vishnupriya** — PySide6 Desktop UI, Interactive Canvas, Confidence Triage & Audit History
- **Guide:** Dr. Rafidha Rehiman K.A, Assistant Professor, Dept. of Computer Applications, CUSAT

## Key Features
- **100% Offline Execution:** All OCR (`rapidocr-onnxruntime` PP-OCRv4), NLP (`spaCy en_core_web_sm`), Face CV (`OpenCV YuNet`), QR Code CV (`cv2.QRCodeDetector`), and PDF redaction (`PyMuPDF`) run locally with zero external API calls.
- **In-Memory Image Handling:** Rendered page images stay in RAM (`PageData.image_bytes`) instead of writing sensitive PNGs to temp disk.
- **Multi-Modal PII Detection:**
  - *Rules & Checksums:* Aadhaar-like (Verhoeff + contextual OCR repair), PAN-like (+ OCR repair), Indian mobile, email, context/2D-table-gated DOB, configurable Bank/IFSC & Medical IDs.
  - *Offline NLP:* `spaCy` NER + Indian name cues, honorifics (`Shri/Smt/Dr`), and multi-line PIN-code address grouping.
  - *Computer Vision:* OpenCV YuNet face detection + OpenCV QR code detection.
- **Human-in-the-Loop & Dual-Layer Confidence Triage:** Interactive `QGraphicsView` canvas, Approve/Reject/Edit, manual box drawing, and per-page `LOW/MEDIUM/HIGH` triage risk scoring.
- **Verified Irreversible Redaction:** Destroys PDF text streams, image pixels, metadata, XMP, TOC bookmarks, intersecting hyperlinks/widgets, and embedded files, followed by automated post-redaction leakage verification and privacy-safe SQLite audit logging.

## Setup (One-Time Online)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py
```

## Run Application (100% Offline)
```powershell
.\venv\Scripts\python.exe -m app.main
```

## Run Tests & Benchmarks
```powershell
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\python.exe scripts\generate_synth_data.py --count 20
.\venv\Scripts\python.exe scripts\run_benchmarks.py
```

## Teammate Walkthrough
See [Project_Walkthrough_For_Teammates.pdf](Project_Walkthrough_For_Teammates.pdf) for an illustrated, beginner-friendly guide covering every model, phase, example, and benchmark result.
