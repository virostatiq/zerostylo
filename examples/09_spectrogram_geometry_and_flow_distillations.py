"""Example 09: H99 spectrogram geometries, polar rigidity & Flow-JEPA distillations.

Demonstrates:
1. `dual_edge_log` and `polar_2d_fan` spectrograms vs. baseline `linear_char` at exact 8-bin parity.
2. `extract_polar_rigidity_batch` (`r_weighted_mean`, `r_unweighted_mean`, `r_std`) +
   `length_residualize` to remove text-length confounding.
3. `punct_vs_syntax_divergence` separating orthographic/punctuation edits from syntactic shifts.
4. `conditional_knn_spread` (O(k*D) model-free analogue of Flow-JEPA `cond_err`/`cond_spread`).
5. `intra_doc_dispersion` flagging an injected mismatched chunk inside a multi-chunk document.
"""

from __future__ import annotations

import numpy as np
import zerostylo


def main() -> None:
    words = ["the", "and", "but", "however", "in", "of", "to", "that"]
    docs = [
        "However, the committee reviewed the draft in the quiet room. The schedule remained firm.",
        "In the morning, the team checked the figures carefully. They noted that the costs fell.",
        "The report covered the regional plan in full detail. However, some questions stayed open.",
        "But wait — why did the crew stop the work early?! No one answered the question at all...",
        "Of course, the model predicts the curve cleanly. The fit improved across the whole range.",
        "To summarize the argument, the authors compared the two eras. The pattern held in both.",
    ]

    # 1. Drop-in 8-bin geometry upgrades
    spec_lin = zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], x_scale="linear_char")
    spec_edge = zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], x_scale="dual_edge_log")
    spec_fan = zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], x_scale="polar_2d_fan")
    print(
        f"Spectrogram shapes (8-bin parity): linear={spec_lin.shape} "
        f"dual_edge_log={spec_edge.shape} polar_2d_fan={spec_fan.shape}"
    )

    # 2. Polar rigidity + length residualization
    csr, scalars = zerostylo.extract_polar_rigidity_batch(docs, words, [], [])
    s_names = zerostylo.polar_rigidity_scalar_names()
    n_words = np.array([len(d.split()) for d in docs], dtype=np.float64)
    r_wmean = scalars[:, 0]
    resid, _ = zerostylo.length_residualize(r_wmean, n_words)
    corr_after = float(np.corrcoef(resid, np.log1p(n_words))[0, 1])
    print(f"Polar CSR shape: {csr.shape} | scalar names: {s_names}")
    print(f"r_weighted_mean: {np.round(r_wmean, 3).tolist()} | post-resid corr w/ log_len: {corr_after:+.2e}")

    # 3. Punctuation vs. syntax divergence
    pu_3, lm_3 = zerostylo.extract_spectrogram_3scale_batch(docs, words, [], [], x_scale="dual_edge_log")
    div = zerostylo.punct_vs_syntax_divergence(pu_3[0], lm_3[0], pu_3[3], lm_3[3])
    print(
        f"Punct vs Syntax (doc 0 vs doc 3): pu_dist={div['pu_dist']:.3f} "
        f"lm_dist={div['lm_dist']:.3f} diagnosis={div['diagnosis']}"
    )

    # 4. Conditional kNN spread (What -> Where)
    what_p, _, _ = zerostylo.extract_prosodic_batch(docs, min_sents=1, lang_agnostic=True)
    what_z = zerostylo.zscore_by_corpus(what_p, clip=5.0)
    where_z = zerostylo.zscore_by_corpus(spec_edge, clip=5.0)
    knn = zerostylo.conditional_knn_spread(what_z, where_z, k=3, exclude_self=True)
    print(
        f"Conditional kNN (k=3): cond_err={np.round(knn['cond_err'], 3).tolist()} "
        f"cond_spread={np.round(knn['cond_spread'], 3).tolist()}"
    )

    # 5. Intra-document dispersion (splice / mixed-provenance detection)
    base = (
        "The committee reviewed the proposal carefully and noted several practical points. "
        "However, the budget remained tight across every regional office in the country. "
        "We decided to postpone the expansion until the following spring quarter. "
    ) * 3
    splice = (
        "WAIT!!! OMG...??? ARE YOU KIDDING ME???!!! NO WAY... "
        "12345 67890!!! WHO CARES?! REALLY?! YES!! NO!! "
    ) * 6
    rep = zerostylo.intra_doc_dispersion([base, base, base, splice], words=words)
    print(rep.to_markdown())


if __name__ == "__main__":
    main()
