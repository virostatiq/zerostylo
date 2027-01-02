"""High-level zero-NLP English 492d AI-detection helpers (`extract_en_492_batch`, `EnAiDetector`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from zerostylo._zerostylo import (
    ai_distill_feature_names,
    extract_ai_distill_batch,
    extract_polar_rigidity_batch,
    extract_shuffle_excess_batch,
    extract_typography_stats_batch,
    normalize_structured_text_batch,
    polar_rigidity_scalar_names,
    shuffle_excess_feature_names,
    typography_stat_names,
)
from zerostylo.explain import flag_relative_contrast_spikes
from zerostylo.sl_ai import verify_model_manifest
from zerostylo.vocabs import load_vocab

EN_492_SCHEMA = "en_492_v1"

_EN_FW_CACHE: list[str] | None = None


def _get_en_fw() -> list[str]:
    global _EN_FW_CACHE
    if _EN_FW_CACHE is None:
        _EN_FW_CACHE = list(load_vocab("en_fw"))
    return _EN_FW_CACHE


def _risk_band(prob_ai: float) -> str:
    if prob_ai >= 0.85:
        return "very_high"
    if prob_ai >= 0.70:
        return "high"
    if prob_ai >= 0.50:
        return "moderate"
    return "low"


def en_492_feature_names() -> list[str]:
    """Return the 492 ordered feature names produced by :func:`extract_en_492_batch`.

    Layout:
      - `0..278`  : `TrackA` (strictly language-agnostic structural rhythm)
      - `278..451`: `TrackB_EN` (English closed-class & morph-skeleton dynamics)
      - `451..481`: `L1_shuffle_excess` (sequential Markov/LZ78 null excess)
      - `481..484`: `polar_rigidity` (`r_weighted_mean`, `r_unweighted_mean`, `r_std`)
      - `484..492`: `typography_stats` (computed on raw pre-normalized text)
    """
    ta_names, tb_names = ai_distill_feature_names()
    return (
        list(ta_names)
        + list(tb_names)
        + list(shuffle_excess_feature_names())
        + list(polar_rigidity_scalar_names())
        + list(typography_stat_names())
    )


def extract_en_492_batch(
    texts: Sequence[str],
    *,
    max_sents: int = 200,
    n_shuffles: int = 5,
) -> np.ndarray:
    """Extract the unified 492d zero-NLP English AI-detection matrix (`float32[N, 492]`).

    Accepts raw texts: applies ``normalize_structured_text_batch`` for the first 484
    features and runs ``extract_typography_stats_batch`` on the raw pre-normalized input.
    """
    raw = [str(t) for t in texts]
    if not raw:
        return np.zeros((0, 492), dtype=np.float32)

    norm = normalize_structured_text_batch(raw)
    ta, tb = extract_ai_distill_batch(norm, max_sents=max_sents)
    sh = extract_shuffle_excess_batch(norm, max_sents=max_sents, n_shuffles=n_shuffles)
    _, pol = extract_polar_rigidity_batch(norm, _get_en_fw(), [], [])
    typ = extract_typography_stats_batch(raw)
    return np.concatenate([ta, tb, sh, pol, typ], axis=1).astype(np.float32, copy=False)


def _make_word_windows(
    text: str,
    window_words: int = 400,
    stride_words: int = 200,
) -> list[tuple[int, int, str]]:
    words = text.split()
    n = len(words)
    if n == 0:
        return []
    wlen = max(150, int(window_words))
    step = max(75, int(stride_words))
    min_tail = min(wlen // 2, 300)
    if n <= wlen:
        return [(0, n, " ".join(words))]
    ranges: list[tuple[int, int]] = []
    st = 0
    while st < n:
        en = min(st + wlen, n)
        if ranges and en - st < min_tail:
            break
        ranges.append((st, en))
        if en >= n:
            break
        st += step
    if ranges and n - ranges[-1][1] >= 80:
        ranges.append((max(0, n - wlen), n))
    return [(s, e, " ".join(words[s:e])) for s, e in ranges]


class EnAiDetector:
    """Thin Python wrapper around a 492d 3-class LightGBM English AI-detection booster.

    ``lightgbm`` is imported lazily so ``zerostylo`` remains strictly ``numpy``-only
    when this class is not used. Pass an already-loaded booster or a ``.txt`` model path.
    Optionally pass ``manifest_path`` to enforce schema version, minimum ``zerostylo``
    version, and SHA-256 verification before loading.
    """

    SCHEMA_VERSION = EN_492_SCHEMA

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        booster: Any | None = None,
        manifest_path: str | Path | None = None,
    ) -> None:
        self.manifest: dict[str, Any] | None = None
        if manifest_path is not None:
            if model_path is None:
                raise ValueError("`model_path` is required when `manifest_path` is provided.")
            from zerostylo import __version__

            self.manifest = verify_model_manifest(
                model_path, manifest_path, EN_492_SCHEMA, __version__
            )
        if booster is not None:
            self.booster = booster
        elif model_path is not None:
            import lightgbm as lgb

            self.booster = lgb.Booster(model_file=str(model_path))
        else:
            raise ValueError("Provide either `model_path` or `booster`.")

    def predict_proba(
        self,
        texts: Sequence[str],
        *,
        max_sents: int = 200,
        n_shuffles: int = 5,
    ) -> np.ndarray:
        """Return raw class probabilities ``float64[N, C]`` (or ``[N]`` for binary boosters)."""
        X = extract_en_492_batch(texts, max_sents=max_sents, n_shuffles=n_shuffles)
        if X.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(self.booster.predict(X), dtype=np.float64)

    def score_texts(
        self,
        texts: Sequence[str],
        *,
        max_sents: int = 200,
        n_shuffles: int = 5,
    ) -> list[dict[str, Any]]:
        """Score a batch of texts into human / edited / generated probabilities and risk bands."""
        probs = self.predict_proba(texts, max_sents=max_sents, n_shuffles=n_shuffles)
        out: list[dict[str, Any]] = []
        for i, row in enumerate(probs):
            if np.ndim(row) == 0 or row.size == 1:
                p_ai = float(np.clip(np.asarray(row).item(), 0.0, 1.0))
                p_hum = 1.0 - p_ai
                p_edit = 0.0
                p_gen = p_ai
            else:
                p_hum = float(np.clip(row[0], 0.0, 1.0))
                p_edit = float(np.clip(row[1], 0.0, 1.0)) if row.size > 1 else 0.0
                p_gen = float(np.clip(row[2], 0.0, 1.0)) if row.size > 2 else 0.0
                p_ai = float(np.clip(1.0 - p_hum, 0.0, 1.0))
            out.append({
                "prob_ai": p_ai,
                "prob_human": p_hum,
                "prob_edited": p_edit,
                "prob_generated": p_gen,
                "band": _risk_band(p_ai),
                "word_count": len(str(texts[i]).split()),
            })
        return out

    def scan_document(
        self,
        text: str,
        *,
        window_words: int = 400,
        stride_words: int = 200,
        min_p: float = 0.15,
        min_delta: float = 0.15,
        min_ratio: float = 5.0,
        hard_threshold: float = 0.70,
        max_sents: int = 200,
        n_shuffles: int = 5,
    ) -> dict[str, Any]:
        """Run full-doc + sliding-window scoring with H106b relative-contrast spike flags."""
        full = self.score_texts([text], max_sents=max_sents, n_shuffles=n_shuffles)[0]
        win_specs = _make_word_windows(text, window_words=window_words, stride_words=stride_words)
        if not win_specs:
            return {**full, "ai_mean": 0.0, "ai_max": 0.0, "contrast_indices": [], "windows": []}

        win_scores = self.score_texts(
            [wt for _, _, wt in win_specs],
            max_sents=max_sents,
            n_shuffles=n_shuffles,
        )
        p_arr = np.asarray([s["prob_ai"] for s in win_scores], dtype=np.float64)
        spike = flag_relative_contrast_spikes(
            p_arr,
            hard_threshold=hard_threshold,
            min_prob=min_p,
            min_delta=min_delta,
            min_ratio=min_ratio,
        )
        flags = spike["flags"]
        ratios = spike["ratios"]
        windows = []
        for idx, ((ws, we, _), sc, fl, rat) in enumerate(zip(win_specs, win_scores, flags, ratios)):
            windows.append({
                "win_idx": idx,
                "word_start": ws,
                "word_end": we,
                "contrast_flag": bool(fl),
                "contrast_ratio": float(rat),
                **sc,
            })
        return {
            **full,
            "ai_mean": float(np.mean(p_arr)),
            "ai_max": float(np.max(p_arr)),
            "doc_median": float(spike["doc_median"]),
            "contrast_indices": list(spike["spike_indices"]),
            "windows": windows,
        }
