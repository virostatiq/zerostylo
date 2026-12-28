# `zerostylo` v0.2 Implementation Roadmap

> **Core Boundary Rule:** Keep `zerostylo` **100% model-free, NumPy-only, zero-PyTorch, dual `MIT OR Apache-2.0`, and WASM-ready**. Do not bundle neural weights; every item below is a pure Rust / NumPy primitive validated on independent benchmarks.

---

## Priority 1 — Spectrogram Geometry Upgrades (`src/spectrogram.rs`, from `H99`)

1. **`x_scale="dual_edge_log"` (drop-in 8-bin replacement for `linear_char`)**
   - **Target:** `src/spectrogram.rs` + Python wrapper + `_zerostylo.pyi`
   - **Signature:** Add optional `x_scale: str = "linear_char"` (`"linear_char" | "linear_tok" | "chebyshev_char" | "dual_edge_log"`) and `d_max: float = 8.0` to `extract_spectrogram_soft_batch` / `extract_spectrogram_3scale_batch` (default preserves v0.1 bit-for-bit parity).
   - **Formula:** For token index `i` in a unit of `N` tokens (`d_L = i`, `d_R = N - 1 - i`, `D_MAX = 8.0`):
     - If `d_L <= d_R`: `u = 0.5 * min(1.0, log1p(d_L) / log1p(D_MAX))`
     - Else: `u = 1.0 - 0.5 * min(1.0, log1p(d_R) / log1p(D_MAX))`
     - Project `u` into overlapping soft tent bins (identical shape to `linear_char`).
   - **Validated gain (`H99`):** Zero extra dims, zero rate confound:
     - Slovenian `pos_lex_morph`: **`0.0786 → 0.1204` (`+53%` rel.)**, `hn4` FPR **`1.93% → 0.99%` (`2×` safer)**
     - Slovenian `pos_all`: **`0.0936 → 0.1432` (`+53%` rel.)**, `hn4` FPR **`2.18% → 1.18%`**
     - English `val2` (3 scales): **`0.0559 → 0.0894` (`+60%` rel.)** Raw / **`0.0425 → 0.0611` (`+44%` rel.)** ZCA
     - AI detection (`LR-5f`): `RAID` **`0.9272 → 0.9487`**, `EditLens Llama` edit **`0.8424 → 0.8940` (`+5.16 pp`)**

2. **`polar_2d_fan` (parameter-matched 8-bin length × angle spectrogram)**
   - **Target:** `src/spectrogram.rs` + `_zerostylo.pyi`
   - **Formula:** Split each unit softly across 2 radial log-length rings (`w_long = sigmoid((log(N) - log(12.0)) / 0.6)`, `w_short = 1 - w_long`) × 4 angular tent sectors on `θ = π · u_char ∈ [0, π]` → `8` bins per feature.
   - **Validated gain (`H99`):** `hn4` FPR **`0.96%` / `1.11%`**, English `val2` **`0.0779` (`+39%` rel.)**, `RAID` **`0.9448`**, `Llama` edit **`0.8909` (`+4.85 pp`)**.

3. **`polar_rigidity_stats` (EB-shrunk circular `[C_f, S_f, R_f]` + zero-label AI scalars)**
   - **Target:** `src/spectrogram.rs` + `zerostylo.explain` + `_zerostylo.pyi`
   - **Formula:** On `θ = π · u_char ∈ [0, π]` with Empirical-Bayes prior `(0, 2/π)` and `α = 3.0`:
     - `C_f = Σ cos(θ) / (n_f + α)`
     - `S_f = (Σ sin(θ) + α · 2/π) / (n_f + α)`
     - `R_f = sqrt(C_f^2 + S_f^2) ∈ [0, 1]` (positional concentration / rigidity)
     - Document scalars over active features (`n_f >= 2`): `r_weighted_mean`, `r_unweighted_mean`, `r_std`.
   - **Validated gain (`H99`):** Single zero-label scalar `r_weighted_mean` (`+` dir., AI more positionally locked than humans) hits **`0.7682` raw / `0.7246` lres AUC on Llama 3.3 70B** (`RAID 0.6113 lres`), and `[C_f, S_f, R_f]` adds **`+5.0 pp` RAID synergy** over `rate_only` (`0.8940 → 0.9439`).

---

## Priority 2 — Reference-Only Attribution (`zerostylo.explain` & `src/ngrams.rs`, from *Delo* v2.1)

4. **`whiten_within_author(X, author_ids, shrink=0.25, sqrt_rates=False)`**
   - **Target:** `python/zerostylo/explain.py` (or `CorpusIndex` helper)
   - **Formula:** Fit pooled within-author covariance `Σ_W` strictly on reference docs, regularize `Σ_λ = (1 - λ) Σ_W + λ (tr(Σ_W)/d) I` (default `λ = 0.25`), project `x' = Σ_λ^{-1/2}(x - μ_ref)`, L2-normalize, score against L2-normalized author centroids. Pair with `sqrt(rate)` variance stabilization for function-word vectors.
   - **Validated gain (*Delo* v2.1):** Lifted 200-writer pure zero-content Top-1 from **`40.5% → 64.7%`** (`JointStyle_w`).

5. **`fw_anchored_masked_bigrams` (`Bigrams_FW`)**
   - **Target:** `src/ngrams.rs` + Python helper
   - **Formula:** Tokenize into `{FW} ∪ {MASK}`, reset at paragraph boundaries, **drop `MASK→MASK` transitions** (retaining only `FW→FW`, `FW→MASK`, `MASK→FW`), filter by reference-only `min_df` (default `5`), apply reference-only IDF weighting to `sqrt` relative frequencies, L2-normalize.
   - **Validated gain (*Delo* v2.1):** Jumped masked bigrams from **`14.8% → 50.2%` (`+35.4 pp`)**.

---

## Priority 3 — Model-Free Flow-JEPA Distillations (`zerostylo.explain` / `CorpusIndex`, from `H97`–`H97c`)

6. **`length_residualize(scores, n_words, mean_sent_len=None)`** — OLS residual against `[1, log1p(n_words), mean_sent_len]` to remove length confounding (`ρ: -0.24 → -0.02`).
7. **`punct_vs_syntax_divergence(pu_vec, lm_vec)`** — Compares punctuation-on vs. punctuation-off spectrogram profiles to separate orthographic/copy-editing shifts from true syntactic style shifts.
8. **`conditional_knn_spread(what_vecs, where_vecs, k=16)`** — Uses streaming `symz_topk` in `What`-only space to compute model-free `cond_err` (distance to neighbors' `Where` centroid) and `cond_spread` (mean pairwise cosine distance among neighbors' `Where` vectors).
9. **`intra_doc_dispersion(chunks)`** — Chunks a long doc/timeline and emits chunk-to-medoid dispersion + chunk-level `What↔Where` mismatch to flag mixed-provenance timelines and intrinsic-plagiarism splice candidates.

---

## Priority 4 — Packaging & Deployment
- `wasm32-unknown-unknown` build verification for browser-side `stylometr.io`.
- Optional pure-Rust LightGBM text-tree evaluator extra.
- Update `README.md`, `CHANGELOG.md`, `llms.txt`, `_zerostylo.pyi`, and add synthetic parity tests for every new function (`cargo test` + `pytest -v`).
