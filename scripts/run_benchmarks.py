"""Phase 11 reproducible experimental evaluation & ablation benchmark runner."""

from __future__ import annotations

import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import enforce_offline_env  # noqa: E402
from app.core.ingestion import ingest_document  # noqa: E402
from app.core.metrics import (  # noqa: E402
    GroundTruthEntity,
    compute_cer,
    compute_wer,
    evaluate_detections,
)
from app.core.ocr_engine import RapidOCREngine  # noqa: E402
from app.core.pii_nlp import NLPPiiDetector  # noqa: E402
from app.core.pii_regex import RuleBasedPIIDetector  # noqa: E402
from app.core.pipeline import MultiModalPIIPipeline  # noqa: E402
from app.core.redactor import redact_document  # noqa: E402
from app.core.verifier import verify_redacted_pdf  # noqa: E402
from app.schemas import NormalizedBBox, PIICategory, ReviewStatus  # noqa: E402


def run_suite(gt_path: Path, out_dir: Path) -> None:
    enforce_offline_env()
    manifest = json.loads(gt_path.read_text(encoding="utf-8"))

    ocr = RapidOCREngine()
    rule_det = RuleBasedPIIDetector()
    nlp_det = NLPPiiDetector()
    hybrid_pipeline = MultiModalPIIPipeline()

    configs: List[tuple[str, Callable]] = [
        ("Rule-Only", lambda pages: rule_det.detect_pages(pages)),
        ("NLP-Only", lambda pages: nlp_det.detect_pages(pages)),
        ("Hybrid (Rule+NLP+CV)", lambda pages: hybrid_pipeline.run(pages)[0]),
    ]

    rows = []
    for split_name, pdf_key in [("Digital", "digital_pdf"), ("Scanned-OCR", "scanned_pdf")]:
        # Pre-ingest each split once so OCR time vs detector time is cleanly measured
        ingested = []
        cers, wers = [], []
        for entry in manifest:
            session = ingest_document(entry[pdf_key], ocr_engine=ocr)
            if split_name == "Scanned-OCR":
                hyp = session.pages[0].full_text if session.pages else ""
                cers.append(compute_cer(entry["reference_text"], hyp))
                wers.append(compute_wer(entry["reference_text"], hyp))
            gt_entities = [
                GroundTruthEntity(
                    category=PIICategory(e["category"]),
                    text=e["text"],
                    bbox=NormalizedBBox(*e["bbox"]),
                    page_index=e["page_index"],
                )
                for e in entry["entities"]
            ]
            ingested.append((entry["doc_id"], session, gt_entities))

        mean_cer = sum(cers) / len(cers) if cers else 0.0
        mean_wer = sum(wers) / len(wers) if wers else 0.0

        for cfg_name, detect_fn in configs:
            all_preds = []
            all_gts = []
            latencies = []
            leakage_passes = 0

            tracemalloc.start()
            for doc_idx, (doc_id, session, gt_entities) in enumerate(ingested):
                t0 = time.perf_counter()
                preds = detect_fn(session.pages)
                latencies.append(time.perf_counter() - t0)

                # Offset page_index by doc_idx in a separate list for pooled evaluation
                from dataclasses import replace

                for p in preds:
                    all_preds.append(replace(p, page_index=doc_idx))
                for g in gt_entities:
                    all_gts.append(
                        GroundTruthEntity(g.category, g.text, g.bbox, page_index=doc_idx)
                    )

                if cfg_name == "Hybrid (Rule+NLP+CV)":
                    red_preds = [replace(p, status=ReviewStatus.APPROVED) for p in preds]
                    red_out = out_dir / "redacted_check" / f"{split_name}_{doc_id}.pdf"
                    redact_document(session, red_preds, red_out)
                    if verify_redacted_pdf(red_out, red_preds).passed:
                        leakage_passes += 1

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            summary = evaluate_detections(all_preds, all_gts, iou_threshold=0.25)
            rows.append(
                {
                    "split": split_name,
                    "pipeline": cfg_name,
                    "docs": len(ingested),
                    "cer": round(mean_cer, 4),
                    "wer": round(mean_wer, 4),
                    "precision": round(summary.precision, 4),
                    "recall": round(summary.recall, 4),
                    "f1": round(summary.f1, 4),
                    "mean_iou": round(summary.mean_iou, 4),
                    "mean_latency_s": round(sum(latencies) / len(latencies), 4),
                    "peak_py_mem_mb": round(peak_bytes / (1024 * 1024), 2),
                    "leakage_pass_rate": (
                        f"{leakage_passes}/{len(ingested)}"
                        if cfg_name == "Hybrid (Rule+NLP+CV)"
                        else "N/A"
                    ),
                }
            )

        for _, session, _ in ingested:
            session.close()

    csv_path = out_dir / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== PHASE 11 BENCHMARK RESULTS ===")
    for r in rows:
        print(
            f"{r['split']:12s} | {r['pipeline']:21s} | "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
            f"IoU={r['mean_iou']:.3f} | CER={r['cer']:.3f} WER={r['wer']:.3f} | "
            f"t={r['mean_latency_s']:.3f}s | Sec={r['leakage_pass_rate']}"
        )
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


if __name__ == "__main__":
    bench_dir = ROOT_DIR / "data" / "benchmark"
    run_suite(bench_dir / "ground_truth.json", bench_dir)
