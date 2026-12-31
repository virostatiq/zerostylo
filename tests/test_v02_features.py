"""Tests for zerostylo v0.2.0 features (H99 spectrogram geometry, Delo v2.1, Flow-JEPA distillations)."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

import zerostylo

_STRUCT_NAMES = zerostylo.spectrogram_structural_names()
_TOKEN_RE = re.compile(
    r"(\.{2,})|(!\?+|\?+!)|(!{2,}|!)|(\?{2,}|\?)|(¤{2,}|¤)|([.,:;\-–—()\"])|"
    r"([A-Za-zČčŠšŽžĆćĐđ]+)|([0-9]+)|([\U0001F300-\U0001FAFF\u2600-\u27BF]+)"
)
_SINGLE_PUNCT = {
    ".": 0,
    ",": 2,
    ":": 8,
    ";": 9,
    "-": 10,
    "–": 10,
    "—": 10,
    "(": 11,
    ")": 12,
    '"': 13,
}


def _py_tent_add(arr: np.ndarray, row: int, u: float, n_bins: int, w: float = 1.0, off: int = 0) -> None:
    u = max(0.0, min(1.0, u))
    if n_bins == 1:
        arr[row, off] += w
        return
    sc = u * (n_bins - 1)
    b0 = int(sc)
    if b0 >= n_bins - 1:
        arr[row, off + n_bins - 1] += w
    else:
        frac = sc - b0
        arr[row, off + b0] += w * (1.0 - frac)
        arr[row, off + b0 + 1] += w * frac


def _py_h99_reference(sent: str, words: list[str], n_bins: int = 8, d_max: float = 8.0):
    w_map = {w: 23 + i for i, w in enumerate(words)}
    nf = 23 + len(words)
    lin_t = np.zeros((nf, n_bins), dtype=np.float64)
    cheb_c = np.zeros((nf, n_bins), dtype=np.float64)
    edge_l = np.zeros((nf, n_bins), dtype=np.float64)
    fan2d = np.zeros((nf, n_bins), dtype=np.float64)
    n_acc = np.zeros(nf, dtype=np.float64)
    cos_acc = np.zeros(nf, dtype=np.float64)
    sin_acc = np.zeros(nf, dtype=np.float64)

    matches = list(_TOKEN_RE.finditer(sent))
    n_toks = len(matches)
    L = len(sent)
    inv_2L = 0.5 / float(L)
    inv_nm1 = 1.0 / float(n_toks - 1) if n_toks > 1 else 0.0
    log1p_dmax = math.log1p(d_max)
    z_len = (math.log(float(n_toks)) - math.log(12.0)) / 0.6
    w_long = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_len))))
    w_short = 1.0 - w_long
    n_ang = n_bins // 2

    for ti, m in enumerate(matches):
        u_char = max(0.0, min(1.0, (m.start() + m.end()) * inv_2L))
        u_tok = ti * inv_nm1 if n_toks > 1 else 0.5
        u_cheb = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * u_char))) / math.pi
        d_l, d_r = ti, (n_toks - 1) - ti
        if d_l <= d_r:
            u_edge = 0.5 * min(1.0, math.log1p(float(d_l)) / log1p_dmax)
        else:
            u_edge = 1.0 - 0.5 * min(1.0, math.log1p(float(d_r)) / log1p_dmax)
        th = math.pi * u_char
        c_s, s_s = math.cos(th), math.sin(th)

        feats: list[int] = []
        g = m.lastindex
        if g == 7:
            tok = m.group(7)
            wl = len(tok)
            feats.append(20 if wl <= 3 else (21 if wl <= 6 else 22))
            if wl >= 2 and tok.isupper():
                feats.append(16)
            elif tok[0].isupper() and (wl == 1 or tok[1:].islower()):
                feats.append(17)
            wi = w_map.get(tok.lower())
            if wi is not None:
                feats.append(wi)
        elif g == 6:
            feats.append(_SINGLE_PUNCT[m.group(6)])
        elif g == 1:
            feats.append(1)
        elif g == 2:
            feats.append(7)
        elif g == 3:
            feats.append(4 if len(m.group(3)) >= 2 else 3)
        elif g == 4:
            feats.append(6 if len(m.group(4)) >= 2 else 5)
        elif g == 5:
            feats.append(15 if len(m.group(5)) >= 2 else 14)
        elif g == 8:
            feats.append(18)
        elif g == 9:
            feats.append(19)

        for fi in feats:
            _py_tent_add(lin_t, fi, u_tok, n_bins)
            _py_tent_add(cheb_c, fi, u_cheb, n_bins)
            _py_tent_add(edge_l, fi, u_edge, n_bins)
            _py_tent_add(fan2d, fi, u_char, n_ang, w=w_short, off=0)
            _py_tent_add(fan2d, fi, u_char, n_ang, w=w_long, off=n_ang)
            n_acc[fi] += 1.0
            cos_acc[fi] += c_s
            sin_acc[fi] += s_s

    prior_sin = 2.0 / math.pi
    denom = n_acc + 3.0
    c_f = cos_acc / denom
    s_f = (sin_acc + 3.0 * prior_sin) / denom
    r_f = np.sqrt(c_f * c_f + s_f * s_f)
    csr = np.stack([c_f, s_f, r_f], axis=1).astype(np.float32)

    active = n_acc >= 2.0
    r_wmean = float(np.sum(n_acc[active] * r_f[active]) / np.sum(n_acc[active])) if active.any() else 0.0
    r_umean = float(np.mean(r_f[active])) if active.any() else 0.0
    r_std = float(np.std(r_f[active])) if np.sum(active) >= 2 else 0.0
    scalars = np.array([r_wmean, r_umean, r_std], dtype=np.float32)

    def _fin(a: np.ndarray) -> np.ndarray:
        return np.log1p(a * 100.0).astype(np.float32).ravel()

    return {
        "linear_tok": _fin(lin_t),
        "chebyshev_char": _fin(cheb_c),
        "dual_edge_log": _fin(edge_l),
        "polar_2d_fan": _fin(fan2d),
        "csr": csr,
        "scalars": scalars,
    }


def test_spectrogram_h99_geometry_parity():
    assert tuple(int(p) for p in zerostylo.__version__.split(".")[:2]) >= (0, 2)
    sent = "However, the quick brown fox jumps over the lazy dog in the quiet forest!"
    words = ["however", "the", "over", "in", "and"]
    ref = _py_h99_reference(sent, words, n_bins=8, d_max=8.0)

    for scale in ("linear_tok", "chebyshev_char", "dual_edge_log", "polar_2d_fan"):
        got = zerostylo.extract_spectrogram_soft_batch(
            [sent], words, [], [], unit="sentence", n_bins=8, x_scale=scale, d_max=8.0
        )[0]
        np.testing.assert_allclose(got, ref[scale], atol=1e-5, rtol=1e-5)

    csr, scalars = zerostylo.extract_polar_rigidity_batch(
        [sent], words, [], [], unit="sentence", eb_alpha=3.0, min_active_count=2
    )
    assert zerostylo.polar_rigidity_scalar_names() == [
        "r_weighted_mean",
        "r_unweighted_mean",
        "r_std",
    ]
    np.testing.assert_allclose(csr[0], ref["csr"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(scalars[0], ref["scalars"], atol=1e-5, rtol=1e-5)


def test_spectrogram_linear_char_default_and_validation():
    docs = ["The cat sat on the mat. It was a very quiet afternoon in the garden."]
    words = ["the", "on", "in", "a"]
    a = zerostylo.extract_spectrogram_soft_batch(docs, words, [], [])
    b = zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], x_scale="linear_char")
    np.testing.assert_array_equal(a, b)

    pu, lm = zerostylo.extract_spectrogram_3scale_batch(docs, words, [], [], x_scale="dual_edge_log")
    assert pu.shape == (1, 3 * 20 * 8)
    assert lm.shape == (1, 3 * (3 + len(words)) * 8)

    with pytest.raises(ValueError):
        zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], x_scale="bogus")
    with pytest.raises(ValueError):
        zerostylo.extract_spectrogram_soft_batch(docs, words, [], [], n_bins=7, x_scale="polar_2d_fan")


def test_fw_masked_bigrams():
    fw = ["the", "of", "in", "and"]
    docs = [
        "The quick brown fox jumps in the forest.\n\nOf mice and men.",
        "The tall pine stands in the quiet valley.\n\nAnd rivers flow.",
        "Slow clouds move over the hill in the evening.\n\nOf time and wind.",
    ]
    vocab, idf = zerostylo.fit_fw_masked_bigrams(docs, fw, min_df=2)
    assert len(vocab) > 0
    assert len(idf) == len(vocab)
    assert "<MASK> <MASK>" not in vocab
    assert "in the" in vocab
    assert "the <MASK>" in vocab

    mat = zerostylo.transform_fw_masked_bigrams_batch(
        docs, fw, vocab, idf=idf, sqrt_tf=True, l2_norm=True
    )
    assert mat.shape == (3, len(vocab))
    norms = np.linalg.norm(mat, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)


def test_whiten_within_author_improves_separation():
    rng = np.random.default_rng(7)
    n_authors, per_author, d = 6, 8, 6
    centers = rng.normal(size=(n_authors, d))
    # Strong shared correlated noise direction inside every author
    noise_dir = rng.normal(size=(1, d))
    noise_dir /= np.linalg.norm(noise_dir)

    xs, ys = [], []
    for a in range(n_authors):
        for _ in range(per_author):
            nuisance = rng.normal(scale=12.0) * noise_dir[0]
            eps = rng.normal(scale=0.35, size=d)
            xs.append(centers[a] + nuisance + eps)
            ys.append(f"a{a}")
    X = np.vstack(xs).astype(np.float32)

    X_ref, y_ref = X[::2], ys[::2]
    X_q, y_q = X[1::2], ys[1::2]

    _, scores = zerostylo.WithinAuthorWhitener(shrink=0.05).fit(X_ref, y_ref).score_centroids(
        X_q, X_ref, y_ref
    )
    authors = sorted(set(y_ref))
    pred = [authors[int(i)] for i in np.argmax(scores, axis=1)]
    acc = sum(p == t for p, t in zip(pred, y_q)) / len(y_q)
    assert acc >= 0.90

    xw, qw, _ = zerostylo.whiten_within_author(X_ref, y_ref, shrink=0.25, X_query=X_q)
    np.testing.assert_allclose(np.linalg.norm(xw, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(qw, axis=1), 1.0, atol=1e-5)


def test_length_residualize():
    rng = np.random.default_rng(123)
    n_words = rng.integers(50, 5000, size=200)
    msl = rng.uniform(6.0, 28.0, size=200)
    scores = 0.5 * np.log1p(n_words) - 0.1 * msl + rng.normal(scale=0.3, size=200)
    resid, beta = zerostylo.length_residualize(scores, n_words, msl)
    assert beta.shape == (3,)
    corr = np.corrcoef(resid, np.log1p(n_words))[0, 1]
    assert abs(corr) < 1e-6


def test_punct_vs_syntax_divergence():
    pu_a = np.array([1.0, 0.0, 0.0])
    pu_b = np.array([0.0, 1.0, 0.0])
    lm_a = np.array([0.8, 0.6, 0.0])
    lm_b = np.array([0.8, 0.6, 0.0])
    res = zerostylo.punct_vs_syntax_divergence(pu_a, lm_a, pu_b, lm_b)
    assert res["diagnosis"] == "orthographic_shift"
    assert res["pu_dist"] > res["lm_dist"]


def test_conditional_knn_spread_matches_bruteforce():
    rng = np.random.default_rng(99)
    n, d, k = 30, 16, 6
    what = rng.normal(size=(n, d)).astype(np.float32)
    where = rng.normal(size=(n, d)).astype(np.float32)
    what /= np.linalg.norm(what, axis=1, keepdims=True)
    where /= np.linalg.norm(where, axis=1, keepdims=True)

    out = zerostylo.conditional_knn_spread(what, where, k=k, exclude_self=True)
    assert out["cond_err"].shape == (n,)
    assert out["cond_spread"].shape == (n,)
    for i in range(n):
        nbrs = where[out["neighbor_indices"][i]]
        sims = []
        for a in range(k):
            for b in range(a + 1, k):
                sims.append(float(np.dot(nbrs[a], nbrs[b])))
        bf_spread = 1.0 - float(np.mean(sims))
        assert abs(float(out["cond_spread"][i]) - bf_spread) < 1e-5


def test_intra_doc_dispersion_and_describe_feature():
    base = (
        "The committee reviewed the proposal carefully and noted several practical points. "
        "However, the budget remained tight across every regional office in the country. "
        "We decided to postpone the expansion until the following spring quarter. "
    ) * 3
    weird = (
        "WAIT!!! OMG...??? ARE YOU KIDDING ME???!!! NO WAY... "
        "12345 67890!!! WHO CARES?! REALLY?! YES!! NO!! "
    ) * 6
    rep = zerostylo.intra_doc_dispersion([base, base, base, weird], words=["the", "and", "in"])
    assert rep.n_chunks == 4
    assert 3 in rep.suspect_indices
    md = rep.to_markdown()
    assert "Intra-Document Dispersion" in md

    assert "rigidity" in zerostylo.describe_feature("r_weighted_mean", "HIGH").lower()
    assert "function-word bigram" in zerostylo.describe_feature("fw_bg:in <MASK>", "HIGH").lower()


def test_fuse_symz_scores():
    rng = np.random.default_rng(11)
    a = rng.normal(size=(8, 12)).astype(np.float32)
    b = rng.normal(size=(8, 12)).astype(np.float32)

    fused_raw = zerostylo.fuse_symz_scores([a, b], weights=[3.0, 1.0], apply_symz=False)
    expected_raw = 0.75 * a + 0.25 * b
    np.testing.assert_allclose(fused_raw, expected_raw, atol=1e-5)

    fused_sz = zerostylo.fuse_symz_scores([a, b], weights=[0.5, 0.5], apply_symz=True)
    expected_sz = 0.5 * zerostylo.symz_matrix(a) + 0.5 * zerostylo.symz_matrix(b)
    np.testing.assert_allclose(fused_sz, expected_sz, atol=1e-5)

    with pytest.raises(ValueError):
        zerostylo.fuse_symz_scores([a, np.zeros((4, 12), dtype=np.float32)])
    with pytest.raises(ValueError):
        zerostylo.fuse_symz_scores([a, b], weights=[1.0])
    with pytest.raises(ValueError):
        zerostylo.fuse_symz_scores([a, b], weights=[0.0, 0.0])
