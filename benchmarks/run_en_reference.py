"""Public English reference benchmark for `zerostylo` v0.2.0.

Uses ONLY `zerostylo` + `numpy` (+ `pyarrow` only when reading Parquet AI datasets).
Supports independent optional flags so users can run any subset they have:
  - `--transfer-dir`: evaluates `blogs_chrono.jsonl` / `amazon_xcat.jsonl` paired retrieval
  - `--raid-parquet`: evaluates zero-label polar rigidity (`R_f`) & conditional kNN spread
  - `--editlens-parquet`: evaluates zero-label polar rigidity (`R_f`) on EditLens (e.g. Llama 3.3 70B)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import zerostylo


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pure-NumPy exact ROC-AUC (ties handled via average ranks)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_s = ys[order]
    ranks = np.empty_like(sorted_s)
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    full_ranks = np.empty_like(ranks)
    full_ranks[order] = ranks
    sum_pos = float(np.sum(full_ranks[yt == 1]))
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _eval_paired_retrieval(path: Path, max_pairs: int = 400) -> dict[str, Any]:
    """Evaluate paired cross-time / cross-category retrieval using `symz_topk`."""
    rows_a: list[str] = []
    rows_b: list[str] = []
    by_author: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ta = rec.get("text_a") or rec.get("query_text") or rec.get("a")
            tb = rec.get("text_b") or rec.get("doc_text") or rec.get("b")
            if ta and tb:
                rows_a.append(str(ta))
                rows_b.append(str(tb))
            elif "author" in rec and "side" in rec and rec.get("text"):
                slot = by_author.setdefault(str(rec["author"]), {})
                side = str(rec["side"]).upper()
                if side not in slot:
                    slot[side] = str(rec["text"])
            if len(rows_a) >= max_pairs:
                break

    if not rows_a and by_author:
        for author in sorted(by_author):
            slot = by_author[author]
            sides = sorted(slot.keys())
            if len(sides) >= 2:
                rows_a.append(slot[sides[0]])
                rows_b.append(slot[sides[1]])
            if len(rows_a) >= max_pairs:
                break
    if not rows_a:
        raise ValueError(f"Could not extract any pairs from {path}")

    en_fw = zerostylo.load_vocab("en_skeleton_1k")
    spec_words = zerostylo.load_vocab("en_fw")[:150]
    vmap = {w: i for i, w in enumerate(en_fw)}

    def _mrr_top1(xa: np.ndarray, xb: np.ndarray) -> dict[str, float]:
        a = np.ascontiguousarray(xa, dtype=np.float32)
        b = np.ascontiguousarray(xb, dtype=np.float32)
        mu, sd = zerostylo.fit_standard_scaler(np.vstack([a, b]))
        az = zerostylo.standardize_clip_l2(a, mu, sd, clip_val=5.0)
        bz = zerostylo.standardize_clip_l2(b, mu, sd, clip_val=5.0)
        k = min(len(az), 200)
        idxs, _ = zerostylo.symz_topk(az, bz, k=k, exclude_self=False)
        top1 = 0
        mrr = 0.0
        for i in range(len(az)):
            if int(idxs[i, 0]) == i:
                top1 += 1
            hits = np.where(idxs[i] == i)[0]
            if hits.size > 0:
                mrr += 1.0 / float(int(hits[0]) + 1)
        return {"top1": round(top1 / len(az), 5), "mrr": round(mrr / len(az), 5)}

    all_t = rows_a + rows_b
    n = len(rows_a)

    cnt = zerostylo.extract_fixed_vocab_counts(all_t, vmap, ngram_min=1, ngram_max=1, mode="word")
    rs = np.maximum(cnt.sum(axis=1, keepdims=True), 1.0)
    fw = np.sqrt(cnt / rs).astype(np.float32)

    bg_vocab, bg_idf = zerostylo.fit_fw_masked_bigrams(all_t, spec_words, min_df=5, max_features=2500)
    bg = zerostylo.transform_fw_masked_bigrams_batch(all_t, spec_words, bg_vocab, idf=bg_idf)

    spec_lin = zerostylo.extract_spectrogram_soft_batch(
        all_t, spec_words, [], [], unit="sentence", n_bins=8, x_scale="linear_char"
    )
    spec_edge = zerostylo.extract_spectrogram_soft_batch(
        all_t, spec_words, [], [], unit="sentence", n_bins=8, x_scale="dual_edge_log"
    )
    pros, _, _ = zerostylo.extract_prosodic_batch(all_t, lang_agnostic=True)

    tf_vocab, tf_idf = zerostylo.fit_tfidf_vocab(
        all_t, analyzer="word", ngram_min=1, ngram_max=1, max_features=10000
    )
    tf = zerostylo.transform_tfidf_batch(all_t, tf_vocab, tf_idf, analyzer="word", ngram_min=1, ngram_max=1)

    res = {
        "n_pairs": n,
        "FW_only": _mrr_top1(fw[:n], fw[n:]),
        "Bigrams_FW": _mrr_top1(bg[:n], bg[n:]),
        "Spec_linear_char": _mrr_top1(spec_lin[:n], spec_lin[n:]),
        "Spec_dual_edge_log": _mrr_top1(spec_edge[:n], spec_edge[n:]),
        "JointStyle_raw": _mrr_top1(
            np.hstack([fw[:n], pros[:n], spec_edge[:n]]),
            np.hstack([fw[n:], pros[n:], spec_edge[n:]]),
        ),
        "Lexical_10k_TFIDF": _mrr_top1(tf[:n], tf[n:]),
    }
    print(f"\n=== EN Transfer: {path.name} ({n} pairs) ===")
    for k in ("FW_only", "Bigrams_FW", "Spec_linear_char", "Spec_dual_edge_log", "JointStyle_raw", "Lexical_10k_TFIDF"):
        print(f"  {k:22s} | Top-1={res[k]['top1']:.4f} | MRR={res[k]['mrr']:.4f}")
    return res


def _eval_ai_rigidity(parquet_path: Path, label_col: str, pos_values: set[Any], max_rows: int = 3000) -> dict[str, Any]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path, columns=["text", label_col])
    texts_all = tbl["text"].to_pylist()
    labels_all = tbl[label_col].to_pylist()

    pos_idx = [i for i, y in enumerate(labels_all) if y in pos_values and texts_all[i]]
    neg_idx = [i for i, y in enumerate(labels_all) if y == 0 or y == "human_written" and texts_all[i]]
    if not neg_idx:
        neg_idx = [i for i, y in enumerate(labels_all) if y not in pos_values and texts_all[i]]
    half = max_rows // 2
    sel = neg_idx[:half] + pos_idx[:half]
    texts = [str(texts_all[i]) for i in sel]
    y = np.array([1 if labels_all[i] in pos_values else 0 for i in sel], dtype=np.int64)

    words = zerostylo.load_vocab("en_fw")[:150]
    _, scalars = zerostylo.extract_polar_rigidity_batch(texts, words, [], [])
    n_words = np.array([len(t.split()) for t in texts], dtype=np.float64)
    r_wmean = scalars[:, 0]
    r_lres, _ = zerostylo.length_residualize(r_wmean, n_words)

    auc_raw = _roc_auc_binary(y, r_wmean)
    auc_lres = _roc_auc_binary(y, r_lres)

    what, _, _ = zerostylo.extract_prosodic_batch(texts, min_sents=2, lang_agnostic=True)
    where = zerostylo.extract_spectrogram_soft_batch(texts, words, [], [], x_scale="dual_edge_log")
    wz = zerostylo.zscore_by_corpus(np.ascontiguousarray(what, dtype=np.float32), clip=5.0)
    whz = zerostylo.zscore_by_corpus(np.ascontiguousarray(where, dtype=np.float32), clip=5.0)
    knn = zerostylo.conditional_knn_spread(wz, whz, k=16, exclude_self=True)
    # Human docs have higher conditional spread/error; invert for AI-detection AUC
    spread_lres, _ = zerostylo.length_residualize(knn["cond_spread"], n_words)
    auc_spread_inv = _roc_auc_binary(y, -spread_lres)

    res = {
        "n_docs": len(texts),
        "r_weighted_mean_auc_raw": round(auc_raw, 5),
        "r_weighted_mean_auc_lres": round(auc_lres, 5),
        "cond_spread_inv_auc_lres": round(auc_spread_inv, 5),
    }
    print(f"\n=== EN Zero-Label AI Rigidity: {parquet_path.name} ({len(texts)} docs) ===")
    print(
        f"  R_f raw AUC={auc_raw:.4f} | R_f lres AUC={auc_lres:.4f} | "
        f"-cond_spread lres AUC={auc_spread_inv:.4f}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer-dir", type=Path, default=None)
    parser.add_argument("--raid-parquet", type=Path, default=None)
    parser.add_argument("--editlens-parquet", type=Path, default=None)
    parser.add_argument("--max-pairs", type=int, default=400)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out: dict[str, Any] = {
        "zerostylo_version": zerostylo.__version__,
        "transfer": {},
        "ai_rigidity": {},
    }

    if args.transfer_dir is not None:
        for fn in ("blogs_chrono.jsonl", "amazon_xcat.jsonl"):
            fp = args.transfer_dir / fn
            if fp.exists():
                out["transfer"][fn.replace(".jsonl", "")] = _eval_paired_retrieval(
                    fp, max_pairs=args.max_pairs
                )

    if args.raid_parquet is not None and args.raid_parquet.exists():
        out["ai_rigidity"]["raid_clean"] = _eval_ai_rigidity(
            args.raid_parquet, "label", {1}, max_rows=3000
        )

    if args.editlens_parquet is not None and args.editlens_parquet.exists():
        out["ai_rigidity"]["editlens_llama_gen"] = _eval_ai_rigidity(
            args.editlens_parquet, "text_type", {"ai_generated"}, max_rows=3000
        )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(f"\nCompleted EN reference suite in {out['elapsed_sec']:.2f}s")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
