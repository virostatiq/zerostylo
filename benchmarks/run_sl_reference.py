"""Public Slovenian reference benchmark for `zerostylo` (`SloLitAA` LOBO + TOOB).

Uses ONLY `zerostylo` + `numpy` (exact end-user experience — zero PyTorch, zero sklearn).
Download `SloLitAA` (`slolitaa_clean.part*.csv.gz` and `slolitaa_splits.csv`) from
https://www.clarin.si/repository/xmlui/ and pass `--data-dir <path>`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import zerostylo


def _row_l2(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe, 0.0).astype(np.float32)


def _std_pair(xr: np.ndarray, xq: np.ndarray, clip: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    a = np.ascontiguousarray(xr, dtype=np.float32)
    b = np.ascontiguousarray(xq, dtype=np.float32)
    mu, sd = zerostylo.fit_standard_scaler(a)
    return (
        zerostylo.standardize_clip_l2(a, mu, sd, clip_val=clip),
        zerostylo.standardize_clip_l2(b, mu, sd, clip_val=clip),
    )


def _score_centroids_raw(xr: np.ndarray, yr: list[str], xq: np.ndarray) -> tuple[list[str], np.ndarray]:
    rn, qn = _row_l2(xr), _row_l2(xq)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, a in enumerate(yr):
        groups[a].append(i)
    authors = sorted(groups.keys())
    cents = _row_l2(np.vstack([rn[groups[a]].mean(axis=0) for a in authors]))
    return authors, np.ascontiguousarray(qn @ cents.T, dtype=np.float32)


def _eval_chunk_and_work(
    authors: list[str], scores: np.ndarray, yq: list[str], works: list[str]
) -> dict[str, float]:
    a_to_idx = {a: i for i, a in enumerate(authors)}
    n_a = len(authors)
    tp = np.zeros(n_a, dtype=np.int64)
    fp = np.zeros(n_a, dtype=np.int64)
    fn = np.zeros(n_a, dtype=np.int64)
    correct = 0
    work_scores: dict[str, list[np.ndarray]] = defaultdict(list)
    work_label: dict[str, int] = {}

    preds = np.argmax(scores, axis=1)
    for i, (yt, w) in enumerate(zip(yq, works)):
        t_idx = a_to_idx[yt]
        p_idx = int(preds[i])
        if p_idx == t_idx:
            correct += 1
            tp[t_idx] += 1
        else:
            fp[p_idx] += 1
            fn[t_idx] += 1
        work_scores[w].append(scores[i])
        work_label[w] = t_idx

    denom = 2 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)
    present = (tp + fn) > 0
    chunk_f1 = float(np.mean(f1s[present])) if np.any(present) else 0.0

    wtp = np.zeros(n_a, dtype=np.int64)
    wfp = np.zeros(n_a, dtype=np.int64)
    wfn = np.zeros(n_a, dtype=np.int64)
    for w, rows in work_scores.items():
        t_idx = work_label[w]
        p_idx = int(np.argmax(np.mean(rows, axis=0)))
        if p_idx == t_idx:
            wtp[t_idx] += 1
        else:
            wfp[p_idx] += 1
            wfn[t_idx] += 1
    wdenom = 2 * wtp + wfp + wfn
    wf1s = np.where(wdenom > 0, (2.0 * wtp) / np.maximum(wdenom, 1), 0.0)
    wpresent = (wtp + wfn) > 0
    work_f1 = float(np.mean(wf1s[wpresent])) if np.any(wpresent) else 0.0

    return {
        "top1": round(correct / len(yq), 5),
        "macro_f1": round(chunk_f1, 5),
        "work_f1": round(work_f1, 5),
    }


def _load_slolitaa(data_dir: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    docs: dict[str, dict[str, str]] = {}
    parts = sorted(data_dir.glob("slolitaa_clean.part*.csv.gz"))
    if not parts:
        raise FileNotFoundError(f"No slolitaa_clean.part*.csv.gz found in {data_dir}")
    for p in parts:
        with gzip.open(p, "rt", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                docs[row["sample_id"]] = {
                    "author": row["author"],
                    "work_id": row["work_id"],
                    "text": row["text"],
                }
    splits: dict[str, dict[str, str]] = defaultdict(dict)
    with (data_dir / "slolitaa_splits.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            splits[row["cell"]][row["sample_id"]] = row["part"]
    return docs, splits


def _fw_sqrt_rates(texts: list[str], vocab: list[str]) -> np.ndarray:
    vmap = {w: i for i, w in enumerate(vocab)}
    cnt = zerostylo.extract_fixed_vocab_counts(texts, vmap, ngram_min=1, ngram_max=1, mode="word")
    rs = np.maximum(cnt.sum(axis=1, keepdims=True), 1.0)
    return np.sqrt(cnt / rs).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--shrink", type=float, default=0.25)
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs, splits = _load_slolitaa(args.data_dir)
    all_ids = sorted(docs.keys())
    id_to_row = {sid: i for i, sid in enumerate(all_ids)}
    all_texts = [docs[sid]["text"] for sid in all_ids]
    print(f"Loaded SloLitAA: {len(all_ids)} chunks across {len(splits)} official split cells")

    sl_tier2 = zerostylo.load_vocab("sl_tier2")
    spec_words = sl_tier2[:150]

    # Precompute document-level stateless features once
    fw_all = _fw_sqrt_rates(all_texts, sl_tier2)
    p_all, _, _ = zerostylo.extract_prosodic_batch(all_texts, lang_agnostic=False)
    ta_all, _ = zerostylo.extract_ai_distill_batch(all_texts)
    spec_lin_all = zerostylo.extract_spectrogram_soft_batch(
        all_texts, spec_words, [], [], unit="sentence", n_bins=8, x_scale="linear_char"
    )
    spec_edge_all = zerostylo.extract_spectrogram_soft_batch(
        all_texts, spec_words, [], [], unit="sentence", n_bins=8, x_scale="dual_edge_log"
    )
    feat_sec = time.perf_counter() - t0
    print(f"Precomputed stateless features in {feat_sec:.2f}s ({len(all_ids)/feat_sec:.0f} chunks/s)")

    lobo_cells = sorted(c for c in splits if "leave_one_book" in c)[:1]
    toob_cells = sorted(c for c in splits if "two_out" in c or "toob" in c.lower())[:1]
    target_cells = lobo_cells + toob_cells
    if not target_cells:
        target_cells = sorted(splits.keys())[:2]

    out: dict[str, Any] = {
        "zerostylo_version": zerostylo.__version__,
        "dataset": "slolitaa",
        "feature_extraction_sec": round(feat_sec, 3),
        "cells": {},
    }

    for cell in target_cells:
        part_map = splits[cell]
        tr_ids = [sid for sid, pt in part_map.items() if pt == "train" and sid in id_to_row]
        te_ids = [sid for sid, pt in part_map.items() if pt == "test" and sid in id_to_row]
        tr_idx = [id_to_row[sid] for sid in tr_ids]
        te_idx = [id_to_row[sid] for sid in te_ids]
        tr_texts = [docs[sid]["text"] for sid in tr_ids]
        te_texts = [docs[sid]["text"] for sid in te_ids]
        y_tr = [docs[sid]["author"] for sid in tr_ids]
        y_te = [docs[sid]["author"] for sid in te_ids]
        w_te = [docs[sid]["work_id"] for sid in te_ids]

        print(f"\n=== Cell: {cell} ({len(tr_ids)} train / {len(te_ids)} test) ===")
        bg_vocab, bg_idf = zerostylo.fit_fw_masked_bigrams(tr_texts, sl_tier2, min_df=5, max_features=3000)
        bg_tr = zerostylo.transform_fw_masked_bigrams_batch(tr_texts, sl_tier2, bg_vocab, idf=bg_idf)
        bg_te = zerostylo.transform_fw_masked_bigrams_batch(te_texts, sl_tier2, bg_vocab, idf=bg_idf)

        tf_vocab, tf_idf = zerostylo.fit_tfidf_vocab(
            tr_texts, analyzer="word", ngram_min=1, ngram_max=1, max_features=10000
        )
        tf_tr = zerostylo.transform_tfidf_batch(tr_texts, tf_vocab, tf_idf, analyzer="word", ngram_min=1, ngram_max=1)
        tf_te = zerostylo.transform_tfidf_batch(te_texts, tf_vocab, tf_idf, analyzer="word", ngram_min=1, ngram_max=1)

        cell_res: dict[str, dict[str, float]] = {}

        def _eval(name: str, xr: np.ndarray, xq: np.ndarray, std: bool = False, whiten: bool = False) -> None:
            if std:
                xr, xq = _std_pair(xr, xq)
            if whiten:
                w = zerostylo.WithinAuthorWhitener(shrink=args.shrink).fit(xr, y_tr)
                authors, sc = w.score_centroids(xq, xr, y_tr)
            else:
                authors, sc = _score_centroids_raw(xr, y_tr, xq)
            m = _eval_chunk_and_work(authors, sc, y_te, w_te)
            cell_res[name] = m
            print(
                f"  {name:22s} | Top-1={m['top1']:.4f} | MacroF1={m['macro_f1']:.4f} | WorkF1={m['work_f1']:.4f}"
            )

        fw_tr, fw_te = fw_all[tr_idx], fw_all[te_idx]
        p_tr, p_te = p_all[tr_idx], p_all[te_idx]
        ta_tr, ta_te = ta_all[tr_idx], ta_all[te_idx]
        sl_tr, sl_te = spec_lin_all[tr_idx], spec_lin_all[te_idx]
        se_tr, se_te = spec_edge_all[tr_idx], spec_edge_all[te_idx]

        _eval("FW_only", fw_tr, fw_te, std=True)
        _eval("FW_whitened", fw_tr, fw_te, std=True, whiten=True)
        _eval("Bigrams_FW", bg_tr, bg_te)
        _eval("Spec_linear_char", sl_tr, sl_te, std=True)
        _eval("Spec_dual_edge_log", se_tr, se_te, std=True)

        fw_tr_s, fw_te_s = _std_pair(fw_tr, fw_te)
        p_tr_s, p_te_s = _std_pair(p_tr, p_te)
        ta_tr_s, ta_te_s = _std_pair(ta_tr, ta_te)
        bg_tr_n, bg_te_n = _row_l2(bg_tr), _row_l2(bg_te)
        joint_c_tr = np.ascontiguousarray(
            np.hstack([fw_tr_s, p_tr_s, ta_tr_s, bg_tr_n[:, :400]]), dtype=np.float32
        )
        joint_c_te = np.ascontiguousarray(
            np.hstack([fw_te_s, p_te_s, ta_te_s, bg_te_n[:, :400]]), dtype=np.float32
        )
        _eval("JointStyle_compact_raw", joint_c_tr, joint_c_te)
        _eval("JointStyle_whitened", joint_c_tr, joint_c_te, whiten=True)
        _eval("Lexical_10k_TFIDF", tf_tr, tf_te)

        out["cells"][cell] = cell_res

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
