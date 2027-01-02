# `zerostylo`

**Documentation:** [virostatiq.github.io/zerostylo](https://virostatiq.github.io/zerostylo/) · **Live Browser Demo (SL/EN WASM):** [virostatiq.com/projects/zerostylo](https://virostatiq.com/projects/zerostylo/) · **Agent Guide:** [`llms.txt`](llms.txt)

Fast, **model-free**, **zero-NLP** stylometry primitives implemented in Rust (`rayon`-parallel) with Python bindings (`abi3-py310` Stable ABI, NumPy-only runtime dependency).

- **Zero external NLP dependencies:** no POS taggers, lemmatizers, dependency parsers, or pretrained language models.
- **Model-free:** no bundled neural or trained classifier weights — deterministic features, classical metrics, retrieval kernels, and explainability utilities.
- **Language-agnostic + built-in vocabularies:** works on any language out of the box, with curated closed-class and entropy-gated English & Slovenian word lists included (~95 KB total).
- **Homoglyph & formatting robust:** strips zero-width characters, folds Cyrillic/Greek-to-Latin confusables, and normalizes Markdown/RST documents natively in Rust.
- **Dual licensed:** `MIT OR Apache-2.0`.

## Installation

Prebuilt `abi3` wheels for **Linux (`x86_64`, `aarch64`)**, **macOS (`arm64`, `x86_64`)**, and **Windows (`x64`)** (Python `>= 3.10`, NumPy-only):

```bash
pip install zerostylo
```

Or with `uv`:

```bash
uv pip install zerostylo
```

### Build from source

Requires Rust `1.85+` and `maturin`:

```bash
pip install maturin numpy
maturin develop --release
```

## Quickstart

### 1. Built-in Vocabularies

```python
import zerostylo

print(zerostylo.list_vocabs())
# ['en_fw', 'en_skeleton_1k', 'en_skeleton_8k', 'sl_invariable', 'sl_tier1', 'sl_tier2']

en_fw = zerostylo.load_vocab("en_fw")
sl_tier2 = zerostylo.load_vocab("sl_tier2")
```

> **Which built-in English vocabulary?**
> - `"en_fw"` (`313` words) — best for **short texts (`< 300` words)**.
> - `"en_skeleton_1k"` (`1,618` entries) — **recommended default for essays, articles, and books (`>= 500` words)**; same extraction speed, substantially stronger discrimination.
> - `"en_skeleton_8k"` (`7,982` entries) — best for large-scale or high-precision literary/editorial attribution.

### 2. Zero-Training Authorship Attribution (`SymZ` / `CSLS` / Classical Delta)

```python
import numpy as np
import zerostylo

# Extract zero-parameter language-agnostic prosody (P60: mean/std/MAD over 20 channels)
p_docs, d_docs, has_p = zerostylo.extract_prosodic_batch(docs, lang_agnostic=True)

# Corpus Z-score -> Würzburg Cosine Delta -> Symmetric-Z normalization
z = zerostylo.zscore_by_corpus(p_docs, clip=6.0)
sim = zerostylo.classical_similarity_matrix(z, z, metric="wurzburg_cos")
symz = zerostylo.symz_matrix(sim)

# Streaming Top-K retrieval for large pools (O(N_pool) thread-local RAM)
top_idx, top_scores = zerostylo.symz_topk(z[:10], z, k=20, exclude_self=True)
```

### 3. Model-Free Explainability (Pairwise Attribution & Sentence Outliers)

```python
import zerostylo

# Exact additive feature attribution + Conflict Score C
p_names, _ = zerostylo.prosody_feature_names(lang_agnostic=True)
report = zerostylo.explain_pair(z[0], z[1], p_names, metric="cosine", top_k=10, labels=("Doc A", "Doc B"))
print(report.to_markdown())

# Pinpoint anomalous sentences directly in source text using exact Unicode char spans
frames, spans = zerostylo.extract_sentence_frames(doc_text, lang_agnostic=True)
f_names = zerostylo.prosody_frame_names(lang_agnostic=True)
outliers = zerostylo.explain_outliers(doc_text, frames, spans, f_names, top_k=5)
print(outliers.to_markdown())
```

![Model-Free Explainability and Sentence Outliers](assets/explainability_pair_and_outliers.png)

### 4. Positional Stylometric Spectrograms (`v0.2` Geometry Upgrades)

```python
import zerostylo

struct_names = zerostylo.spectrogram_structural_names()  # 23 built-in structural rows
words = ["the", "and", "but", "however", "i"]
soft = zerostylo.extract_spectrogram_soft_batch(
    docs,
    words=words,
    morph_suffixes=[],
    morph_prefixes=[],
    unit="sentence",
    n_bins=8,
    x_scale="dual_edge_log",  # default "linear_char" preserves v0.1 parity
)
# Also available: "linear_tok", "chebyshev_char", "polar_2d_fan",
# 3-scale (sentence + clause + post) spectrograms, and polar rigidity:
csr, rigidity_scalars = zerostylo.extract_polar_rigidity_batch(
    docs, words=words, morph_suffixes=[], morph_prefixes=[]
)
pu_3scale, lm_3scale = zerostylo.extract_spectrogram_3scale_batch(
    docs, words, [], [], n_bins=8, x_scale="dual_edge_log"
)
```

![Positional Stylometric Spectrograms](assets/positional_spectrogram.png)

### 5. Zero-Parameter AI-Detection & Structural-Rhythm Features (`v0.3`)

```python
import zerostylo

# Normalize Markdown/RST documents before feature extraction
clean = zerostylo.normalize_structured_text(markdown_doc)

# track_a: 278d strictly language-agnostic (zero words) — strong for BOTH AI detection and zero-word authorship attribution
# track_b_en: 173d static English closed-class + morph skeleton
track_a, track_b_en = zerostylo.extract_ai_distill_batch([clean])
a_names, b_names = zerostylo.ai_distill_feature_names()

# 30d seeded shuffle-null sequential excess features
shuf = zerostylo.extract_shuffle_excess_batch([clean], max_sents=200, n_shuffles=5)

# v0.3.0: 8d raw-surface typography & orthographic hygiene stats
typo = zerostylo.extract_typography_stats_batch([markdown_doc])
typo_names = zerostylo.typography_stat_names()

# v0.3.1: Unified 492d English extractor (track_a + track_b_en + shuffle_excess + polar_rigidity_3d + typography_8d)
X_en = zerostylo.extract_en_492_batch([markdown_doc])
en_names = zerostylo.en_492_feature_names()

# Optional thin LightGBM wrapper (lazy-imports lightgbm; zerostylo itself stays numpy-only)
det = zerostylo.EnAiDetector("path/to/en_492d_3cls.txt")
report = det.scan_document(markdown_doc, window_words=400, stride_words=200)
# report["contrast_indices"] flags Mode-C rewrite spikes via zerostylo.flag_relative_contrast_spikes()
```

For document-level splice / AI-regularity highlighting, [`examples/07_windowed_ai_annotation.py`](examples/07_windowed_ai_annotation.py) slides a 5-sentence window over exact Unicode spans and combines medoid style-shift with `481d` model-free regularity cues (and shows the 1-line hook to plug in an external `LightGBM` / `LogisticRegression` classifier):

![Windowed AI-Regularity & Document Annotation](assets/windowed_ai_annotation.png)

## Runnable Examples

Self-contained scripts using synthetic English & Slovenian samples in `examples/data/` (zero external data or NLP dependencies):

| Script | Demonstrates |
| :--- | :--- |
| `examples/01_authorship_attribution.py` | Zero-training authorship matching (`en_fw` + `P60` + `wurzburg_cos` + `SymZ`, `6/6` top-1) |
| `examples/02_explainability_and_outliers.py` | `explain_pair`, Conflict Score `C`, English splice detection & Slovenian Unicode spans |
| `examples/03_ai_features_and_normalization.py` | `normalize_structured_text`, `track_a`/`track_b_en`/`shuffle_excess`, homoglyph + ZWS defense |
| `examples/04_benchmark_throughput.py` | Reproducible local CPU throughput benchmark (`--quick` for CI) |
| `examples/05_spectrogram_and_plots.py` | Regenerates all README showcase PNGs in `assets/` (optional `matplotlib`) |
| `examples/06_corpus_index_and_crosscheck.py` | `CorpusIndex` persistence, one-to-many search & Mutual-#1 alias cross-check |
| `examples/07_windowed_ai_annotation.py` | Windowed AI-regularity & style-shift scan with final annotated document output (`--plot` optional) |
| `examples/08_within_author_whitening_and_fw_bigrams.py` | *Delo* v2.1 recipe: `Bigrams_FW` (`fit/transform_fw_masked_bigrams`) + `WithinAuthorWhitener` |
| `examples/09_spectrogram_geometry_and_flow_distillations.py` | `H99` `dual_edge_log`/`polar_2d_fan`, polar rigidity `R_f`, `length_residualize`, `conditional_knn_spread`, `intra_doc_dispersion` |

```bash
python examples/01_authorship_attribution.py
python examples/02_explainability_and_outliers.py
python examples/03_ai_features_and_normalization.py
python examples/04_benchmark_throughput.py
python examples/05_spectrogram_and_plots.py
python examples/06_corpus_index_and_crosscheck.py
python examples/07_windowed_ai_annotation.py --plot assets/windowed_ai_annotation.png
```

## Multi-Author Indexing & Cross-Checking (`CorpusIndex`)

When you have hundreds or tens of thousands of documents from many authors, build a compact, pickle-free `CorpusIndex` (`vectors.npy` in `float16`, `scaler.npz`, `meta.json`):

```python
import zerostylo

# Build & persist once
index = zerostylo.CorpusIndex.from_texts(
    texts, ids, vocab="en_fw", include_prosody=True, lang_agnostic=True
)
index.save("my_index")

# Reload anytime in milliseconds
index = zerostylo.CorpusIndex.load("my_index")

# Workflow A — One-to-Many: "Who in the pool wrote this?"
hits = index.query_text(unknown_text, top_k=10, method="symz")
print(index.explain(unknown_text, hits[0].id, top_k=10).to_markdown())

# Workflow B — Many-to-Many: find duplicate / alias authors (no N×N matrix!)
pairs = index.cross_check(top_k=10, min_score=2.0, mutual_only=True)
for p in pairs:
    print(f"{p.id_a} <-> {p.id_b} | SymZ={p.score:.2f} | Conflict C={p.conflict_score:.2f}")

# Workflow C — Cross-Register: pass registers=[...] to Z-score each register separately
xreg_index = zerostylo.CorpusIndex.from_texts(texts, ids, registers=registers)
```

### Practical Rules of Thumb
1. **Concatenate short posts per author** (aim for `>= 300–500` words per indexed profile; 20-word posts are noisy).
2. **Never trust raw cosine alone** — use `SymZ` or `CSLS` to suppress hub documents, and check `gap_to_next` over `#2`.
3. **Prioritize Mutual-#1 + low Conflict `C`** — a pair where A's `#1` is B *and* B's `#1` is A with `Conflict C` near `1.0` is far stronger than a one-sided match.
4. **Treat shortlists as triage, not proof** — especially across strongly different registers or short texts.

## Throughput Benchmarks

![zerostylo Local CPU Throughput Benchmark](assets/throughput_benchmark.png)

### Reproducible Synthetic Benchmark (`examples/04_benchmark_throughput.py`)
Measured in release mode (`32` CPU threads, `N = 2,000` short ~150-word synthetic English documents):

| Operation | Docs | Time (s) | Throughput |
| :--- | ---: | ---: | ---: |
| `normalize_structured_text_batch` | 2,000 | 0.0017 | **1,182,655 docs/s** |
| `EnglishSkeletonTokenizer.encode_batch` | 2,000 | 0.0029 | **697,596 docs/s** |
| `extract_prosodic_batch (lang_agnostic)` | 2,000 | 0.0033 | **613,605 docs/s** |
| `extract_ai_distill_batch` | 2,000 | 0.0226 | **88,596 docs/s** |
| `extract_shuffle_excess_batch (5×)` | 2,000 | 0.0236 | **84,641 docs/s** |
| `symz_topk (500 × 5,000 × 256d, k=20)` | 500 q | 0.0521 | **9,588 q/s** |

### Real-Corpus Speedups (vs. Pure Python)
Measured on full multi-thousand-document research corpora:

| Operation | Throughput | Speedup vs. Python |
| :--- | :---: | :---: |
| `SkeletonTokenizer.encode_batch_chunks` (theses) | `703 MB/s` | `71.6×` |
| `extract_prosodic_batch` (`32,986` docs) | `16,270 docs/s` | `67.8×` |
| `extract_ai_distill_batch` (`6,194` RAID docs) | `41,014 docs/s` | `~93×` |
| `extract_shuffle_excess_batch` (`6,194` RAID docs, `5×`) | `39,915 docs/s` | `~70×` |
| `clean_reddit_comments_batch` (`243,989` rows) | `292,782 rows/s` | — |
| `extract_gender_v2_batch` (`200` docs) | — | `76.9×` |

## Research Benchmark Highlights *(Zero-NLP Features)*

`zerostylo` itself is **model-free** (it ships no trained weights). Below are verified downstream results obtained using `zerostylo` features with either zero training or lightweight external linear/GBDT classifiers:

| Benchmark | Task | Feature Set | Result | Note |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-register Conflict `C`** | True vs. false pair consensus | `compute_conflict_score` | **`0.9006` ROC-AUC** | Zero training (`328` cross-register pairs) |
| **RAID** (EN, 11 LLMs, 8 attacks) | AI detection (`LOMO` / `LORO` / `Atk`) | `track_a + track_b_en + shuffle_excess` + external `LightGBM` | **`0.9902` / `0.8942` / `0.9762`** | `paraphrase 0.973`, zero neural weights |
| **EditLens ICLR** (EN, 2025 LLMs) | Human vs. AI / Edit detection | `track_a + track_b_en + shuffle_excess` + external `LightGBM` | **`0.9928` / `0.8976`** | `llama` OOD `0.9304 / 0.8844` |
| **Late-2026 Frontier EN** (10 pre-2022 genres, `Mode A` & `Mode C`) | Opus 5.5/5.6 & Gemini 4 / Blind `gpt-5.5`, `deepseek-v4-pro`, `grok-4.7` | `extract_en_492_batch` (`492d`) + external 3-class `LightGBM` | **`0.9506` / `0.9233` AUC** | `0.23%` pre-2022 FPR@85% (`0/1,162` ESL, `Top-1 0.967`) |
| **SloLitAA** (SL literary, 20 authors) | Authorship (`LOBO` / Work F1) | `fw_rate` (`0M` neural) + external `LinearSVC` | **`0.9608` / `1.0000`** | Zero literary training |
| **siParl 4.0** (SL parliament, 1990–2022) | Speaker-disjoint Age & Ideology | `fw_rate` + external linear probe | **Age `r=0.644` / Ideo `0.840` AUC** | `2017–2020` window (beats TF-IDF on Age) |

## API Overview

| Area | Exports |
| :--- | :--- |
| Text normalization | `normalize_structured_text`, `normalize_structured_text_batch` |
| Skeleton tokenizers | `SkeletonTokenizer`, `EnglishSkeletonTokenizer` (`normalize_confusables=True`) |
| Prosody & spans | `extract_prosodic_features`, `extract_prosodic_batch`, `extract_sentence_frames`, `prosody_frame_names`, `prosody_feature_names` |
| AI-detection primitives | `extract_ai_distill_batch`, `extract_ai_distill_sl_batch`, `extract_shuffle_excess_batch`, `extract_typography_stats_batch`, `extract_en_492_batch`, `extract_sl_685_batch`, `EnAiDetector`, `SlAiDetector`, `EN_492_SCHEMA`, `SL_685_SCHEMA`, `verify_model_manifest`, `ai_distill_feature_names`, `ai_distill_sl_feature_names`, `shuffle_excess_feature_names`, `typography_stat_names`, `en_492_feature_names`, `sl_685_feature_names`, `flag_relative_contrast_spikes` |
| Features & spectrograms | `extract_features_v2_batch`, `dense_stat_names`, `extract_spectrogram_soft_batch`, `extract_spectrogram_3scale_batch` |
| TF-IDF & scaling | `fit_tfidf_vocab`, `transform_tfidf_batch`, `fit_standard_scaler`, `standardize_clip_l2` |
| Classical & retrieval | `zscore_by_corpus`, `rank_probit_transform`, `classical_similarity_matrix`, `general_impostors_matrix`, `symz_matrix`, `symz_topk`, `csls_topk` |
| Cadence, typography & corpus | `parse_vert_to_text`, `parse_vert_batch`, `compute_mattr`, `compute_cadence_stats`, `extract_typography_stats_batch`, `typography_stat_names`, `extract_fixed_vocab_counts` |
| Social cleaners | `clean_reddit_comment`, `clean_reddit_comments_batch`, `clean_reddit_en_comment`, `clean_reddit_en_comments_batch` |
| Demographics (SL) | `extract_gender_v2_*`, `extract_region_*`, `extract_age_*` |
| Built-in vocabs | `list_vocabs`, `load_vocab`, `vocab_path` |
| Explainability | `compute_conflict_score`, `describe_feature`, `explain_pair`, `explain_outliers`, `flag_relative_contrast_spikes` |
| Indexing & cross-check | `CorpusIndex`, `QueryHit`, `CrossCheckPair` |

Legacy `Rust*` and `*_rs` names remain exported at top level for backward compatibility.

## When to Use `zerostylo` (and Where It Struggles)

### Where It Excels
- **Same-register or moderate-shift authorship attribution (`>= 300–500` words/profile):** books, essays, columns, parliamentary speeches, forum/Reddit histories, and cross-platform social aliases.
- **Large-scale multi-author triage (`1k–100k+` accounts):** streaming `SymZ`/`CSLS` + Mutual-#1 + Conflict Score `C` runs on CPU in milliseconds with `O(N_pool)` RAM.
- **Paraphrase- & homoglyph-robust AI-detection features:** `481d` (`track_a + track_b_en + shuffle_excess`) paired with a lightweight external `LightGBM` / `LogReg` classifier generalizes strongly across unseen LLMs, paraphrases, and homoglyph/ZWS attacks.
- **Intrinsic style-shift & splice scanning:** sliding-window medoid shift and exact Unicode sentence-outlier spans (`extract_sentence_frames` + `explain_outliers`) on longer documents (`>= 800` words).
- **CPU-only, offline, privacy-sensitive, or low-resource language workflows:** zero GPUs, zero cloud calls, zero POS taggers/lemmatizers/pretrained LMs.

### Where It Will Likely Struggle or Fail *(with qualifications)*
- **Very short texts (`< 100–150` words or `< 5` sentences):** feature variance dominates and prosody returns zeros below `min_sents=5`. *Mitigation:* concatenate multiple posts per author (`>= 300–500` words) whenever possible.
- **Extreme cross-register jumps into large blind pools** *(e.g., heavily edited academic thesis vs. 20,000 casual social accounts)*: produces a **shortlist** (`Top-200/300`), not reliable top-1 identification. *Mitigation:* narrow the pool with metadata first and use `registers=[...]` per-register Z-scoring.
- **Heavily copy-edited, translated, or LLM-rewritten prose:** aggressive rewriting flattens individual rhythm and closed-class preferences. *Mitigation:* post-edited translation / translationese requires dedicated paired training data.
- **Standalone calibrated AI probability out of the box:** `zerostylo` is **model-free** — the built-in windowed example detects *within-document* regularity shifts, not calibrated global AI probability on a short standalone snippet. *Mitigation:* fit an external `LightGBM`/`LogReg` on `481d` features and calibrate FPR on known human texts from your target domain.
- **Code-heavy, tabular, or URL-only text:** minimal natural-language syntax. *Mitigation:* run `normalize_structured_text` or `clean_reddit_*` first.
- **High-stakes legal / disciplinary / unmasking proof:** stylometry is **triage and corroborating evidence**, never standalone proof. Always inspect `gap_to_next`, `Conflict Score C`, and independent evidence.

## Development & Testing

```bash
cargo test
pytest -v tests
```

## For AI Coding Agents

See [`llms.txt`](llms.txt) for a compact single-file agent guide containing a Task → Recipe decision table, exact shapes/dtypes/enums, and common pitfalls. Complete PEP 561 type stubs ship in `zerostylo/_zerostylo.pyi`.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
