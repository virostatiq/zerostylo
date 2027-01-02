"""Tests for zerostylo.sl_ai (685d SL feature extractor, SlAiDetector, manifest verification)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import zerostylo


class _MockBooster3Cls:
    def predict(self, X: np.ndarray) -> np.ndarray:
        assert X.shape[1] == 685
        n = X.shape[0]
        probs = np.tile(np.array([[0.92, 0.05, 0.03]], dtype=np.float64), (n, 1))
        if n >= 3:
            probs[2] = [0.45, 0.45, 0.10]  # p_ai=0.55 < 0.70, ratio=6.875x >= 5.0x
        return probs


class _MockBoosterBin:
    def predict(self, X: np.ndarray) -> np.ndarray:
        assert X.shape[1] == 685
        return np.full((X.shape[0],), 0.25, dtype=np.float64)


def test_sl_685_feature_names_and_extract_shape() -> None:
    names = zerostylo.sl_685_feature_names()
    assert len(names) == 685
    assert len(set(names)) == 685
    assert names[192] == "has_prosody"
    assert names[-1] == "double_space_rate"

    empty = zerostylo.extract_sl_685_batch([])
    assert empty.shape == (0, 685)
    assert empty.dtype == np.float32

    sample = (
        "Vendar pa se v sodobni družbi pogosto pojavljajo vprašanja, ki zahtevajo trezen premislek. "
        "Načeloma to ni nič novega, saj so se podobni razmisleki pojavljali že pred desetletji. "
        "Toda danes je tempo življenja bistveno hitrejši, kar vpliva na našo pozornost in presojo. "
        "Zato je pomembno, da se občasno ustavimo in preverimo dejstva pred končno oceno. "
        "Tako lahko ohranimo jasno misel in se izognemo nepotrebnim posplošitvam v javni razpravi."
    )
    X = zerostylo.extract_sl_685_batch([sample, sample + "\n\n" + sample])
    assert X.shape == (2, 685)
    assert X.dtype == np.float32
    assert np.all(np.isfinite(X))
    assert X[0, 192] == 1.0  # has_prosody


def test_sl_ai_detector_3cls_and_binary() -> None:
    doc = " ".join(["Stavek se tukaj lepo nadaljuje in prinaša novo misel o času."] * 90)
    det3 = zerostylo.SlAiDetector(booster=_MockBooster3Cls())
    scores = det3.score_texts([doc])
    assert len(scores) == 1
    assert np.isclose(scores[0]["prob_ai"], 0.08)
    assert np.isclose(scores[0]["prob_edited"], 0.05)
    assert np.isclose(scores[0]["prob_generated"], 0.03)

    scan = det3.scan_document(doc, window_words=200, stride_words=100)
    assert len(scan["windows"]) >= 3
    assert scan["contrast_indices"] == [2]

    det_bin = zerostylo.SlAiDetector(booster=_MockBoosterBin())
    sb = det_bin.score_texts([doc])
    assert np.isclose(sb[0]["prob_ai"], 0.25)
    assert np.isclose(sb[0]["prob_human"], 0.75)


def test_manifest_verification_en_and_sl(tmp_path: Path) -> None:
    model_file = tmp_path / "dummy.txt"
    model_file.write_text("dummy booster bytes", encoding="utf-8")
    good_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()

    good_manifest = tmp_path / "manifest.json"
    good_manifest.write_text(
        json.dumps(
            {
                "schema_version": zerostylo.SL_685_SCHEMA,
                "min_zerostylo_version": "0.4.0",
                "sha256": good_sha,
            }
        ),
        encoding="utf-8",
    )
    det = zerostylo.SlAiDetector(
        model_file, booster=_MockBooster3Cls(), manifest_path=good_manifest
    )
    assert det.manifest is not None
    assert det.SCHEMA_VERSION == "sl_685_v1"

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps({"schema_version": "sl_674_v0", "sha256": good_sha}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        zerostylo.SlAiDetector(model_file, booster=_MockBooster3Cls(), manifest_path=bad_schema)

    bad_sha = tmp_path / "bad_sha.json"
    bad_sha.write_text(
        json.dumps({"schema_version": zerostylo.EN_492_SCHEMA, "sha256": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        zerostylo.EnAiDetector(model_file, booster=_MockBooster3Cls(), manifest_path=bad_sha)
