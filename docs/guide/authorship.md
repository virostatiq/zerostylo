# Authorship Attribution

`zerostylo` supports zero-training authorship attribution from simple language-agnostic prosody up to multi-view late-fused `SymZ` ensembles.

## Baseline: Language-Agnostic Prosody + `SymZ`

```python
import zerostylo

# P60: mean/std/MAD over 20 language-agnostic sentence channels
p_docs, d_docs, has_p = zerostylo.extract_prosodic_batch(docs, lang_agnostic=True)

# Corpus Z-score -> Würzburg Cosine Delta -> Symmetric-Z normalization
z = zerostylo.zscore_by_corpus(p_docs, clip=6.0)
sim = zerostylo.classical_similarity_matrix(z, z, metric="wurzburg_cos")
symz = zerostylo.symz_matrix(sim)

# Streaming Top-K retrieval for large pools (O(N_pool) thread-local RAM)
top_idx, top_scores = zerostylo.symz_topk(z[:10], z, k=20, exclude_self=True)
```

Available classical metrics in `classical_similarity_matrix`:
- `"wurzburg_cos"` (default)
- `"burrows_l1"`
- `"canberra"`
- `"ruzicka"`
- `"quadratic_l2"`

You can also run `general_impostors_matrix` for impostors-based verification or `rank_probit_transform` for rank-based normalization.

## Reference-Only Within-Author Whitening (`WithinAuthorWhitener`)

When you have `>= 2` reference documents per author, shrinkage within-author covariance whitening suppresses topic/genre noise that varies *within* the same author while preserving consistent individual habits:

```python
import zerostylo

whitener = zerostylo.WithinAuthorWhitener(shrink=0.25, sqrt_tf=True)
whitener.fit(X_ref, y_ref)
X_ref_w = whitener.transform(X_ref)
X_qry_w = whitener.transform(X_qry)
```

!!! tip "Keep the whitened block compact"
    Aim for `d << N_ref - N_authors` (for example `sl_tier1` rather than unpruned `1,706d` `sl_tier2`). On `SloLitAA`, `WithinAuthorWhitener(shrink=0.25)` jumped `JointStyle` chunk Top-1 from **`70.15% → 99.37%`**.

## Function-Word-Anchored Masked Bigrams (`Bigrams_FW`)

`fit_fw_masked_bigrams` and `transform_fw_masked_bigrams_batch` build sparse-free dense L2-normalized bigram matrices that drop `<MASK>→<MASK>` transitions (keeping only `FW→FW`, `FW→MASK`, and `MASK→FW`), resetting at paragraph boundaries with reference-only `min_df` and smooth IDF:

```python
import zerostylo

fw_vocab = zerostylo.load_vocab("en_skeleton_1k")
bg_vocab, idf = zerostylo.fit_fw_masked_bigrams(train_docs, fw_vocab, min_df=5)
X_bg_train = zerostylo.transform_fw_masked_bigrams_batch(train_docs, fw_vocab, bg_vocab, idf=idf)
X_bg_test = zerostylo.transform_fw_masked_bigrams_batch(test_docs, fw_vocab, bg_vocab, idf=idf)
```

## Multi-View `SymZ` Late Fusion (`fuse_symz_scores`)

For maximum accuracy (100% `zerostylo` + `numpy`, zero ML libraries), fuse full-dimensional similarity matrices at the **`SymZ` score level**:

```python
import zerostylo

# Strictly topic- & time-blind zero-content fusion
scores_zc = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge],
    weights=[0.45, 0.25, 0.20, 0.10],
)

# Recommended max-accuracy (+ CharWB 3-5 morphological/orthographic view)
scores_best = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge, S_char_wb_8k],
    weights=[0.40, 0.15, 0.15, 0.05, 0.25],
)

# Same-register closed-set ensemble (+ 10k word TF-IDF)
scores_full = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge, S_char_wb_8k, S_lex_10k],
    weights=[0.35, 0.10, 0.10, 0.05, 0.25, 0.15],
)
```

See `examples/01_authorship_attribution.py` and `examples/08_within_author_whitening_and_fw_bigrams.py` for complete runnable scripts.
