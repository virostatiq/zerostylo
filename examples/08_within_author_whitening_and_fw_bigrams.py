"""Example 08: Function-word-anchored masked bigrams & within-author whitening (Delo v2.1 recipe).

Demonstrates:
1. Reference-only `fit_fw_masked_bigrams` + `transform_fw_masked_bigrams_batch` (`Bigrams_FW`,
   dropping `<MASK> -> <MASK>` transitions and resetting at paragraph boundaries).
2. Combining `Bigrams_FW` with language-agnostic prosody (`P60`).
3. Fitting `WithinAuthorWhitener(shrink=0.25)` strictly on reference documents and scoring
   held-out queries against L2-normalized author centroids, compared against raw cosine.
"""

from __future__ import annotations

import numpy as np
import zerostylo

AUTHORS = ["author_a", "author_b", "author_c", "author_d"]

# Each author has a distinct closed-class syntactic habit, across varied topics.
TEMPLATES = {
    "author_a": [
        "However, the committee noted that {t1}. Moreover, the report showed that {t2}. In fact, {t3}.",
        "Although {t1}, the evidence suggests that {t2}. Yet {t3}; however, the timeline stayed tight.",
    ],
    "author_b": [
        "First, consider {t1} — because without {t2}, we cannot see {t3}. Wait: why ignore it?",
        "So we asked about {t1}: what if {t2}? Yes, {t3} — and nobody planned for that!",
    ],
    "author_c": [
        "Upon reviewing {t1}, one observes {t2} within the broader framework of {t3}. Thus it follows.",
        "Notwithstanding {t1}, the analysis indicates {t2} across several domains including {t3}.",
    ],
    "author_d": [
        "If you look at {t1}, you will notice {t2} right away. Then again, {t3} always changes things.",
        "We went through {t1} and found {t2}, which makes sense when {t3} happens every single week.",
    ],
}

TOPICS = [
    ("urban rail budgets", "maintenance schedules", "winter delays"),
    ("solar microgrids", "battery storage costs", "evening peak demand"),
    ("regional library hours", "weekend attendance", "municipal funding"),
    ("coastal flood barriers", "tidal surge models", "harbor insurance"),
    ("hospital staffing plans", "night shift rotations", "rural clinic access"),
    ("grain export corridors", "port throughput rates", "freight fuel prices"),
]


def _build_corpus() -> tuple[list[str], list[str], list[str], list[str]]:
    ref_texts, ref_ids, q_texts, q_ids = [], [], [], []
    for aid in AUTHORS:
        for i, (t1, t2, t3) in enumerate(TOPICS):
            tpl = TEMPLATES[aid][i % 2]
            para1 = tpl.format(t1=t1, t2=t2, t3=t3)
            para2 = tpl.format(t1=t3, t2=t1, t3=t2)
            doc = f"{para1}\n\n{para2}\n\n{para1}"
            if i < 4:
                ref_texts.append(doc)
                ref_ids.append(aid)
            else:
                q_texts.append(doc)
                q_ids.append(aid)
    return ref_texts, ref_ids, q_texts, q_ids


def _raw_centroid_acc(
    X_ref: np.ndarray, y_ref: list[str], X_q: np.ndarray, y_q: list[str]
) -> float:
    def _l2(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return np.where(n > 1e-12, m / np.where(n > 1e-12, n, 1.0), 0.0)

    rn = _l2(X_ref)
    qn = _l2(X_q)
    authors = sorted(set(y_ref))
    cents = _l2(np.vstack([rn[[i for i, y in enumerate(y_ref) if y == a]].mean(axis=0) for a in authors]))
    preds = [authors[int(i)] for i in np.argmax(qn @ cents.T, axis=1)]
    return sum(p == t for p, t in zip(preds, y_q)) / len(y_q)


def main() -> None:
    fw = zerostylo.load_vocab("en_fw")
    ref_texts, ref_ids, q_texts, q_ids = _build_corpus()

    # 1. Fit FW-anchored masked bigrams strictly on reference docs
    bg_vocab, bg_idf = zerostylo.fit_fw_masked_bigrams(ref_texts, fw, min_df=2)
    ref_bg = zerostylo.transform_fw_masked_bigrams_batch(
        ref_texts, fw, bg_vocab, idf=bg_idf, sqrt_tf=True, l2_norm=True
    )
    q_bg = zerostylo.transform_fw_masked_bigrams_batch(
        q_texts, fw, bg_vocab, idf=bg_idf, sqrt_tf=True, l2_norm=True
    )

    # 2. Combine with language-agnostic prosody (P60)
    ref_p, _, _ = zerostylo.extract_prosodic_batch(ref_texts, min_sents=2, lang_agnostic=True)
    q_p, _, _ = zerostylo.extract_prosodic_batch(q_texts, min_sents=2, lang_agnostic=True)
    X_ref = np.ascontiguousarray(np.hstack([ref_bg, ref_p]), dtype=np.float32)
    X_q = np.ascontiguousarray(np.hstack([q_bg, q_p]), dtype=np.float32)

    # 3. Compare raw cosine centroids vs. within-author shrinkage whitening
    raw_acc = _raw_centroid_acc(X_ref, ref_ids, X_q, q_ids)
    whitener = zerostylo.WithinAuthorWhitener(shrink=0.25).fit(X_ref, ref_ids)
    authors, scores = whitener.score_centroids(X_q, X_ref, ref_ids)
    preds = [authors[int(i)] for i in np.argmax(scores, axis=1)]
    w_acc = sum(p == t for p, t in zip(preds, q_ids)) / len(q_ids)

    print(f"Bigrams_FW vocab size: {len(bg_vocab)}")
    print(f"Sample bigrams: {bg_vocab[:8]}")
    print(f"Combined feature dim: {X_ref.shape[1]}")
    print(f"Raw cosine centroid Top-1: {raw_acc:.1%} ({int(round(raw_acc * len(q_ids)))}/{len(q_ids)})")
    print(
        f"Within-author whitened Top-1: {w_acc:.1%} ({int(round(w_acc * len(q_ids)))}/{len(q_ids)})"
    )
    assert w_acc >= raw_acc


if __name__ == "__main__":
    main()
