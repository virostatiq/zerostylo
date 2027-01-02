"""High-level zero-NLP Slovenian 685d AI-detection helpers (`extract_sl_685_batch`, `SlAiDetector`)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from zerostylo._zerostylo import (
    ai_distill_feature_names,
    ai_distill_sl_feature_names,
    extract_ai_distill_batch,
    extract_ai_distill_sl_batch,
    extract_polar_rigidity_batch,
    extract_prosodic_batch,
    extract_shuffle_excess_batch,
    extract_typography_stats_batch,
    normalize_structured_text_batch,
    polar_rigidity_scalar_names,
    prosody_feature_names,
    shuffle_excess_feature_names,
    typography_stat_names,
)
from zerostylo.explain import flag_relative_contrast_spikes
from zerostylo.vocabs import load_vocab

SL_685_SCHEMA = "sl_685_v1"

_SL_TIER1_CACHE: list[str] | None = None
_WS_RE = re.compile(r"\s+")


def _get_sl_tier1() -> list[str]:
    global _SL_TIER1_CACHE
    if _SL_TIER1_CACHE is None:
        _SL_TIER1_CACHE = list(load_vocab("sl_tier1"))
    return _SL_TIER1_CACHE


def _risk_band(prob_ai: float) -> str:
    if prob_ai >= 0.85:
        return "very_high"
    if prob_ai >= 0.70:
        return "high"
    if prob_ai >= 0.50:
        return "moderate"
    return "low"


def _parse_version(v: str) -> tuple[int, ...]:
    parts = []
    for tok in str(v).split("."):
        m = re.match(r"(\d+)", tok)
        if m:
            parts.append(int(m.group(1)))
    return tuple(parts)


def verify_model_manifest(
    model_path: str | Path,
    manifest_path: str | Path,
    expected_schema: str,
    current_version: str,
) -> dict[str, Any]:
    """Validate a model artifact against a JSON manifest (`schema_version`, `min_zerostylo_version`, `sha256`).

    Raises ``ValueError`` if any declared contract check fails.
    """
    mpath = Path(manifest_path)
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    schema = meta.get("schema_version")
    if schema is not None and schema != expected_schema:
        raise ValueError(
            f"Feature schema mismatch: manifest requires {schema!r}, "
            f"but this detector uses {expected_schema!r}."
        )
    min_ver = meta.get("min_zerostylo_version")
    if min_ver is not None and _parse_version(current_version) < _parse_version(min_ver):
        raise ValueError(
            f"zerostylo {current_version} is older than manifest minimum {min_ver}."
        )
    expected_sha = meta.get("sha256")
    if expected_sha is not None:
        h = hashlib.sha256()
        with Path(model_path).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if actual_sha.lower() != str(expected_sha).lower():
            raise ValueError(
                f"SHA-256 mismatch for {model_path}: expected {expected_sha}, got {actual_sha}."
            )
    return meta


def sl_685_feature_names() -> list[str]:
    """Return the 685 ordered feature names produced by :func:`extract_sl_685_batch`.

    Layout:
      - `0..96`   : `prosody` P96 (mean/std/MAD over 32 Slovenian channels)
      - `96..192` : `prosody_dyn` DYN96 (lag-1/lag-2/jump dynamics)
      - `192`     : `has_prosody` mask (`1.0` or `0.0`)
      - `193..471`: `TrackA` (`278d` strictly language-agnostic structural rhythm)
      - `471..501`: `L1_shuffle_excess` (`30d` sequential Markov/LZ78 null excess)
      - `501..674`: `TrackB_SL` (`173d` Slovenian closed-class & morph-skeleton dynamics)
      - `674..677`: `polar_rigidity` (`r_weighted_mean`, `r_unweighted_mean`, `r_std` on `sl_tier1`)
      - `677..685`: `typography_stats` (`8d`, computed on raw pre-normalized text)
    """
    p_names, d_names = prosody_feature_names(lang_agnostic=False)
    ta_names, _ = ai_distill_feature_names()
    return (
        list(p_names)
        + list(d_names)
        + ["has_prosody"]
        + list(ta_names)
        + list(shuffle_excess_feature_names())
        + list(ai_distill_sl_feature_names())
        + list(polar_rigidity_scalar_names())
        + list(typography_stat_names())
    )


def _normalize_sl_text(text: str) -> str:
    """Collapse newlines to spaces (H101 `<NL>` shortcut fix) before structured normalization."""
    return _WS_RE.sub(" ", text).strip()


def extract_sl_685_batch(
    texts: Sequence[str],
    *,
    max_sents: int = 200,
    min_sents: int = 5,
    n_shuffles: int = 5,
) -> np.ndarray:
    """Extract the unified 685d zero-NLP Slovenian AI-detection matrix (`float32[N, 685]`).

    Accepts raw texts: collapses line breaks and runs ``normalize_structured_text_batch``
    for the first 677 features, and runs ``extract_typography_stats_batch`` on the raw
    pre-normalized input so spacing and diacritic-drop signals are preserved.
    """
    raw = [str(t) for t in texts]
    if not raw:
        return np.zeros((0, 685), dtype=np.float32)

    norm = normalize_structured_text_batch([_normalize_sl_text(t) for t in raw])
    p96, d96, has_p = extract_prosodic_batch(
        norm, max_sents=max_sents, min_sents=min_sents, lang_agnostic=False
    )
    hp_col = has_p.astype(np.float32).reshape(-1, 1)
    ta, _ = extract_ai_distill_batch(norm, max_sents=max_sents)
    sh = extract_shuffle_excess_batch(norm, max_sents=max_sents, n_shuffles=n_shuffles)
    tb_sl = extract_ai_distill_sl_batch(norm, max_sents=max_sents)
    _, pol = extract_polar_rigidity_batch(norm, _get_sl_tier1(), [], [])
    typ = extract_typography_stats_batch(raw)
    return np.concatenate([p96, d96, hp_col, ta, sh, tb_sl, pol, typ], axis=1).astype(
        np.float32, copy=False
    )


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


class SlAiDetector:
    """Thin Python wrapper around a 685d binary or 3-class LightGBM Slovenian AI-detection booster.

    ``lightgbm`` is imported lazily so ``zerostylo`` remains strictly ``numpy``-only
    when this class is not used. Pass an already-loaded booster or a ``.txt`` model path.
    Optionally pass ``manifest_path`` to enforce schema version, minimum ``zerostylo``
    version, and SHA-256 verification before loading.
    """

    SCHEMA_VERSION = SL_685_SCHEMA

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
                model_path, manifest_path, SL_685_SCHEMA, __version__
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
        min_sents: int = 5,
        n_shuffles: int = 5,
    ) -> np.ndarray:
        """Return raw class probabilities ``float64[N, C]`` (or ``[N]`` for binary boosters)."""
        X = extract_sl_685_batch(
            texts, max_sents=max_sents, min_sents=min_sents, n_shuffles=n_shuffles
        )
        if X.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(self.booster.predict(X), dtype=np.float64)

    def score_texts(
        self,
        texts: Sequence[str],
        *,
        max_sents: int = 200,
        min_sents: int = 5,
        n_shuffles: int = 5,
    ) -> list[dict[str, Any]]:
        """Score a batch of texts into human / edited / generated probabilities and risk bands."""
        probs = self.predict_proba(
            texts, max_sents=max_sents, min_sents=min_sents, n_shuffles=n_shuffles
        )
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
        min_sents: int = 5,
        n_shuffles: int = 5,
    ) -> dict[str, Any]:
        """Run full-doc + sliding-window scoring with H106b relative-contrast spike flags."""
        full = self.score_texts(
            [text], max_sents=max_sents, min_sents=min_sents, n_shuffles=n_shuffles
        )[0]
        win_specs = _make_word_windows(text, window_words=window_words, stride_words=stride_words)
        if not win_specs:
            return {**full, "ai_mean": 0.0, "ai_max": 0.0, "contrast_indices": [], "windows": []}

        win_scores = self.score_texts(
            [wt for _, _, wt in win_specs],
            max_sents=max_sents,
            min_sents=min_sents,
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
