"""Tests for zerostylo.en_ai (492d English AI-detection helper & EnAiDetector)."""

from __future__ import annotations

import numpy as np

import zerostylo


class _Mock3ClassBooster:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert X.shape[1] == 492
        return self._probs[: X.shape[0]]


def test_en_492_feature_names_and_extract_parity() -> None:
    names = zerostylo.en_492_feature_names()
    assert len(names) == 492
    assert len(set(names)) == 492

    samples = [
        "This is a clear human paragraph. It has normal punctuation, varied rhythm, and simple phrasing. "
        "We tested several approaches on small files before scaling up. None of them failed unexpectedly.",
        "In conclusion, moreover, it is crucial to underscore that the paradigm shift fosters seamless "
        "integration across diverse domains. Consequently, stakeholders must leverage robust frameworks.",
    ]
    X = zerostylo.extract_en_492_batch(samples)
    assert X.shape == (2, 492)
    assert X.dtype == np.float32
    assert np.isfinite(X).all()

    # Verify exact match against manual 5-call concatenation
    norm = zerostylo.normalize_structured_text_batch(samples)
    ta, tb = zerostylo.extract_ai_distill_batch(norm, max_sents=200)
    sh = zerostylo.extract_shuffle_excess_batch(norm, max_sents=200, n_shuffles=5)
    _, pol = zerostylo.extract_polar_rigidity_batch(norm, zerostylo.load_vocab("en_fw"), [], [])
    typ = zerostylo.extract_typography_stats_batch(samples)
    manual = np.concatenate([ta, tb, sh, pol, typ], axis=1).astype(np.float32)
    assert np.array_equal(X, manual)

    assert zerostylo.extract_en_492_batch([]).shape == (0, 492)


def test_en_ai_detector_score_and_scan_with_mock_booster() -> None:
    mock_probs = np.array(
        [
            [0.98, 0.01, 0.01],  # full doc / window 0
            [0.96, 0.02, 0.02],  # window 1
            [0.65, 0.25, 0.10],  # window 2 (contrast spike: p=0.35 >= 0.15, ratio > 5x)
            [0.97, 0.02, 0.01],  # window 3
            [0.98, 0.01, 0.01],  # window 4
        ],
        dtype=np.float64,
    )
    det = zerostylo.EnAiDetector(booster=_Mock3ClassBooster(mock_probs))
    scores = det.score_texts(["Hello world. This is a test sentence."])
    assert len(scores) == 1
    s = scores[0]
    assert abs(s["prob_ai"] - 0.02) < 1e-6
    assert s["band"] == "low"

    # Long synthetic document producing multiple 400w windows
    sent = "The committee reviewed each draft carefully and noted clear differences in cadence. "
    long_doc = (sent * 90).strip()
    report = det.scan_document(long_doc, window_words=400, stride_words=200)
    assert len(report["windows"]) >= 3
    assert report["ai_max"] >= 0.34
    assert isinstance(report["contrast_indices"], list)
