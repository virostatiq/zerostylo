# `zerostylo`

Fast, **model-free**, **zero-NLP** stylometry primitives implemented in Rust (`rayon`-parallel) with Python bindings (`abi3-py310` Stable ABI, NumPy-only runtime dependency).

- **Zero external NLP dependencies:** no POS taggers, lemmatizers, dependency parsers, or pretrained language models.
- **Model-free:** no bundled neural or trained classifier weights — deterministic features, classical metrics, retrieval kernels, and explainability utilities.
- **Language-agnostic + built-in vocabularies:** works on any language out of the box, with curated closed-class and entropy-gated English & Slovenian word lists included (~95 KB total).
- **Homoglyph & formatting robust:** strips zero-width characters, folds Cyrillic/Greek-to-Latin confusables, and normalizes Markdown/RST documents natively in Rust.
- **Dual licensed:** `MIT OR Apache-2.0`.

!!! tip "Live Browser Demo (SL/EN WASM)"
    Try the zero-server client-side Slovenian & English AI detector directly in your browser at **[virostatiq.com/projects/zerostylo](https://virostatiq.com/projects/zerostylo/)** — text never leaves your device.

## Installation

Prebuilt `abi3` wheels are published for **Linux (`x86_64`, `aarch64`)**, **macOS (`arm64`, `x86_64`)**, and **Windows (`x64`)** (Python `>= 3.10`, NumPy-only):

=== "pip"

    ```bash
    pip install zerostylo
    ```

=== "uv"

    ```bash
    uv pip install zerostylo
    ```

=== "From source"

    Requires Rust `1.85+` and `maturin`:

    ```bash
    pip install maturin numpy
    maturin develop --release
    ```

## Quickstart

```python
import zerostylo

# 1. Extract zero-parameter language-agnostic prosody (P60: mean/std/MAD over 20 channels)
p_docs, d_docs, has_p = zerostylo.extract_prosodic_batch(docs, lang_agnostic=True)

# 2. Corpus Z-score -> Würzburg Cosine Delta -> Symmetric-Z normalization
z = zerostylo.zscore_by_corpus(p_docs, clip=6.0)
top_idx, top_scores = zerostylo.symz_topk(z[:10], z, k=20, exclude_self=True)

# 3. Model-free pairwise explanation + Conflict Score C
p_names, _ = zerostylo.prosody_feature_names(lang_agnostic=True)
report = zerostylo.explain_pair(z[0], z[1], p_names, metric="cosine", top_k=10)
print(report.to_markdown())
```

![Model-Free Explainability and Sentence Outliers](assets/explainability_pair_and_outliers.png)

## Explore the Documentation

- **[Getting Started](guide/getting-started.md):** Built-in vocabularies and a Task → Recipe decision table.
- **[Authorship Attribution](guide/authorship.md):** `SymZ`, `WithinAuthorWhitener`, `Bigrams_FW`, and multi-view `fuse_symz_scores`.
- **[Corpus Indexing](guide/corpus-index.md):** `float16` `CorpusIndex`, one-to-many search, and Mutual-#1 `cross_check`.
- **[Spectrograms & Flow Distillations](guide/spectrograms.md):** `dual_edge_log`, `polar_2d_fan`, polar rigidity `R_f`, and Flow-JEPA distillations.
- **[AI Detection & Normalization](guide/ai-detection.md):** `track_a`, `track_b_en`, `track_b_sl`, `typography_stats`, `extract_en_492_batch`, and `EnAiDetector`.
- **[API Reference](api/index.md):** Full reference for Rust-backed primitives and pure-Python helpers.

!!! info "For AI Coding Agents"
    A compact single-file agent guide is published at **[`/llms.txt`](llms.txt)**. Complete PEP 561 type stubs ship in `zerostylo/_zerostylo.pyi`.

## When to Use `zerostylo` (and Where It Struggles)

### Where It Excels

- **Same-register or moderate-shift authorship attribution (`>= 300–500` words/profile):** books, essays, columns, parliamentary speeches, forum/Reddit histories, and cross-platform social aliases.
- **Large-scale multi-author triage (`1k–100k+` accounts):** streaming `SymZ`/`CSLS` + Mutual-#1 + Conflict Score `C` runs on CPU in milliseconds with `O(N_pool)` RAM.
- **Paraphrase- & homoglyph-robust AI-detection features:** `481d` / `492d` paired with a lightweight external `LightGBM` / `LogReg` classifier generalizes strongly across unseen LLMs, paraphrases, and homoglyph/ZWS attacks.
- **Intrinsic style-shift & splice scanning:** sliding-window medoid shift and exact Unicode sentence-outlier spans (`extract_sentence_frames` + `explain_outliers`) on longer documents (`>= 800` words).
- **CPU-only, offline, privacy-sensitive, or low-resource language workflows:** zero GPUs, zero cloud calls, zero POS taggers/lemmatizers/pretrained LMs.

### Where It Will Likely Struggle or Fail

- **Very short texts (`< 100–150` words or `< 5` sentences):** feature variance dominates and prosody returns zeros below `min_sents=5`. *Mitigation:* concatenate multiple posts per author (`>= 300–500` words) whenever possible.
- **Extreme cross-register jumps into large blind pools** *(e.g., heavily edited academic thesis vs. 20,000 casual social accounts)*: produces a **shortlist** (`Top-200/300`), not reliable top-1 identification. *Mitigation:* narrow the pool with metadata first and use `registers=[...]` per-register Z-scoring.
- **Heavily copy-edited, translated, or LLM-rewritten prose:** aggressive rewriting flattens individual rhythm and closed-class preferences.
- **Standalone calibrated AI probability out of the box:** `zerostylo` is **model-free** — calibrate FPR on known human texts from your target domain with an external classifier.
- **Code-heavy, tabular, or URL-only text:** minimal natural-language syntax. *Mitigation:* run `normalize_structured_text` or `clean_reddit_*` first.
- **High-stakes legal / disciplinary / unmasking proof:** stylometry is **triage and corroborating evidence**, never standalone proof.
