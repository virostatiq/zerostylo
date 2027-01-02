# Spectrograms & Flow Distillations

Positional stylometric spectrograms capture *where* function words, punctuation, and morphological affixes occur across sentences, clauses, and posts — independently of topic vocabulary.

![Positional Stylometric Spectrograms](../assets/positional_spectrogram.png)

## Single-Scale & 3-Scale Spectrograms

`zerostylo` provides 23 built-in structural rows via `spectrogram_structural_names()`, plus configurable `words`, `morph_suffixes`, and `morph_prefixes`:

```python
import zerostylo

struct_names = zerostylo.spectrogram_structural_names()  # 23 rows
words = zerostylo.load_vocab("en_fw")

soft = zerostylo.extract_spectrogram_soft_batch(
    docs,
    words=words,
    morph_suffixes=[],
    morph_prefixes=[],
    unit="sentence",
    n_bins=8,
    x_scale="dual_edge_log",  # default "linear_char" preserves v0.1 parity
)

# 3-scale (sentence + clause + post), separating punctuation-on (pu) and punctuation-off (lm)
pu_3scale, lm_3scale = zerostylo.extract_spectrogram_3scale_batch(
    docs, words, [], [], n_bins=8, x_scale="dual_edge_log"
)
```

Supported `x_scale` geometries (all at exact 8-bin parity):

| `x_scale` | Description |
| :--- | :--- |
| `"linear_char"` | Default v0.1 normalized character offset in `[0, 1]` |
| `"linear_tok"` | Normalized token offset in `[0, 1]` |
| `"chebyshev_char"` | Chebyshev-spaced character bins emphasizing edges |
| `"dual_edge_log"` | Log-offset `d_L / d_R` from nearest unit boundary (`d_max=8.0`). Consistently `+4.3–+6.5 pp` stronger than `linear_char`. |
| `"polar_2d_fan"` | 2 radial log-length rings × 4 angular sectors on `[0, π]` |

## Polar Rigidity (`extract_polar_rigidity_batch`)

Computes Empirical-Bayes-shrunk semicircle coordinates `[C_f, S_f, R_f]` plus three zero-label rigidity scalars (`polar_rigidity_scalar_names()` → `r_weighted_mean`, `r_unweighted_mean`, `r_std`):

```python
csr, rigidity_scalars = zerostylo.extract_polar_rigidity_batch(
    docs, words=words, morph_suffixes=[], morph_prefixes=[]
)
names = zerostylo.polar_rigidity_scalar_names()
# ['r_weighted_mean', 'r_unweighted_mean', 'r_std']
```

Higher `r_weighted_mean` indicates tighter positional locking of function words across sentences (a strong zero-label signal separating rigid LLM prose from human variance).

## Model-Free Flow-JEPA Distillations (`zerostylo.explain`)

Four lightweight, zero-weight diagnostic primitives distilled from cross-modal What↔Where research:

1. **`length_residualize`:** OLS-regresses any raw dispersion, regularity, or originality score against `[log(n_words), mean_sent_len]` to eliminate document-length confounding.
2. **`punct_vs_syntax_divergence`:** Compares the `(pu_3scale, lm_3scale)` outputs to separate copy-editing / punctuation breakage from deeper syntactic shift.
3. **`conditional_knn_spread`:** Uses streaming Rust `symz_topk` in *What*-only space to measure each query's *Where* prediction error (`cond_err`) and neighbor spread (`cond_spread`).
4. **`intra_doc_dispersion`:** Splits a long document or account timeline into chunks and reports chunk-to-medoid dispersion (`DispersionReport`, `ChunkDispersion`) for mixed-provenance or splice screening.

See `examples/09_spectrogram_geometry_and_flow_distillations.py` for a runnable walkthrough.
