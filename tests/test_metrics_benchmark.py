"""Unit tests for Phase 11 evaluation metrics (CER, WER, Precision, Recall, F1, IoU)."""

from app.core.metrics import (
    GroundTruthEntity,
    compute_cer,
    compute_wer,
    evaluate_detections,
)
from app.schemas import DetectionItem, DetectionMethod, NormalizedBBox, PIICategory


def test_cer_and_wer():
    assert compute_cer("PAN ABCPE1234F", "PAN ABCPE1234F") == 0.0
    assert compute_wer("one two three", "one two four") == 1.0 / 3.0
    assert 0.0 < compute_cer("hello", "helo") < 0.3


def test_evaluate_detections_precision_recall_f1_iou():
    gt = [
        GroundTruthEntity(PIICategory.PAN_LIKE, "ABCPE1234F", NormalizedBBox(0.1, 0.1, 0.3, 0.2)),
        GroundTruthEntity(PIICategory.EMAIL, "a@b.com", NormalizedBBox(0.1, 0.3, 0.4, 0.4)),
    ]
    preds = [
        DetectionItem(0, PIICategory.PAN_LIKE, NormalizedBBox(0.1, 0.1, 0.3, 0.2), 0.95, DetectionMethod.REGEX_VALIDATOR, "ABCPE1234F"),
        DetectionItem(0, PIICategory.PHONE_NUMBER, NormalizedBBox(0.5, 0.5, 0.7, 0.6), 0.90, DetectionMethod.REGEX_VALIDATOR, "9876543210"),
    ]
    res = evaluate_detections(preds, gt, iou_threshold=0.25)
    assert res.true_positives == 1
    assert res.false_positives == 1
    assert res.false_negatives == 1
    assert res.precision == 0.5
    assert res.recall == 0.5
    assert res.f1 == 0.5
    assert res.mean_iou == 1.0
