# Privacy-First Offline Intelligent Document Redaction System

Standalone, 100% offline desktop application for multi-modal PII detection (OCR + Hybrid NLP + Computer Vision), human-in-the-loop verification, and irreversible PDF redaction.

## Team (MCA Sem IV — CUSAT)
- **Vineeth J** — Architecture, Ingestion, OCR, CV Face Detection, Irreversible Redaction
- **Mekhana Rajesh** — Hybrid PII/NLP Detection, Format Validators, Synthetic Dataset & Benchmarks
- **Vishnupriya K** — PySide6 Desktop UI, Interactive Canvas, Verification & Audit History
- **Guide:** Dr. Rafidha Rehiman K.A, Assistant Professor, Dept. of Computer Applications, CUSAT

## Setup (Phase 2)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py
```

## Run Application (Offline)

```powershell
python -m app.main
```

## Run Tests

```powershell
pytest -v
```
