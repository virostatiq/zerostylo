# Changelog

All notable changes to `zerostylo` are documented in this file.

## [0.4.0] - 2027-01-02

### Added
- **Unified Slovenian `685d` AI-Detection Helpers (`zerostylo.sl_ai`):** Added `SL_685_SCHEMA = "sl_685_v1"`, `sl_685_feature_names()`, `extract_sl_685_batch()`, and `SlAiDetector` (symmetric with `zerostylo.en_ai`). Combines `prosody` P96 + DYN96 + `has_prosody` (`193d`), `TrackA` (`278d`), `L1_shuffle_excess` (`30d`), `TrackB_SL` (`173d`), `polar_rigidity` (`3d`, `sl_tier1`), and raw-surface `typography_stats` (`8d`) with lazy `lightgbm` loading and `flag_relative_contrast_spikes()` scanning.
- **Manifest & Feature-Schema Guards (`v1.0.0` readiness):** Added `EN_492_SCHEMA = "en_492_v1"`, `verify_model_manifest()`, and optional `manifest_path=` verification (`schema_version`, `min_zerostylo_version`, `sha256`) on both `EnAiDetector` and `SlAiDetector`.
- **Rust Tokenizer Class Docstrings:** Added `///` class-level docstrings to `RustSkeletonTokenizer` and `RustEnglishSkeletonTokenizer`.

## [0.3.1] - 2026-12-31

### Added
- **Unified English `492d` AI-Detection Helpers (`zerostylo.en_ai`):** Added `en_492_feature_names()` and `extract_en_492_batch()` combining `TrackA` (`278d`), `TrackB_EN` (`173d`), `L1_shuffle_excess` (`30d`), `polar_rigidity` (`3d`), and raw-surface `typography_stats` (`8d`) in a single call (normalizing structured text for the first 484 features and running typography stats on raw text).
- **`EnAiDetector` Wrapper (`zerostylo.en_ai`):** Thin optional LightGBM wrapper (lazy-imports `lightgbm`; `zerostylo` itself remains NumPy-only) supporting whole-document scoring and sliding-window `scan_document()` with `flag_relative_contrast_spikes()` for `Mode C` rewrite bands.

## [0.3.0] - 2026-12-31

### Added
- **Slovenian `TrackB_SL` (`173d`) AI-Detection Primitives:** Pure-Rust, zero-NLP, zero-learned-weight Slovenian closed-class feature extractor (`extract_ai_distill_sl_batch` and `ai_distill_sl_feature_names`) mirroring `TrackB_EN`: 17×6 per-sentence SL prosody+dynamics (`clitic`, `pron`, `prep`, `sub`, `disc_formal`, `human_particle`, `archaic`, and SL suffix classes), SL FW-only Markov-1/2, FW/DM positional profiles, 20 SL closed-class simplexes & anchors (`vendar/ampak/toda`, `saj/ker`, `zgolj/le/samo`, `se`, `pa`, `ter/in`, clause-position-2 clitics), 11-class SL morph-skeleton Markov-1/2 + gaps + LZ78, and 14 SL punctuation-anchored syntactic boundary ratios.
- **Typography & Orthographic Hygiene (`8d`):** Pure-Rust, `rayon`-parallel `extract_typography_stats_batch` and `typography_stat_names` (`missing_space_after_punct_rate`, `space_before_punct_rate`, `multi_punct_rate`, `cap_sent_start_rate`, `all_caps_word_rate`, `diacritic_sibilant_ratio`, `sl_diacritic_drop_rate`, `double_space_rate`) from `H100` Phase 1.5 — URL/decimal-safe and unambiguous Slovenian caron-drop detection.
- **Relative-Contrast `Mode C` Spike Detector (`zerostylo.explain`):** `flag_relative_contrast_spikes(probs, hard_threshold=0.70, min_prob=0.15, min_delta=0.15, min_ratio=5.0, min_windows=3)` distilled from `H106b` to surface human→LLM rewritten passages that spike sharply above the document median while staying below hard absolute cutoffs.

## [0.2.0] - 2026-12-28

### Added
- **Spectrogram Geometry Upgrades (`H99`):** Optional `x_scale` (`"linear_char" | "linear_tok" | "chebyshev_char" | "dual_edge_log" | "polar_2d_fan"`) and `d_max` parameters on `extract_spectrogram_soft_batch` and `extract_spectrogram_3scale_batch` (default `"linear_char"` preserves v0.1 bit-for-bit parity).
- **Polar Rigidity Stats (`H99`):** `extract_polar_rigidity_batch` and `polar_rigidity_scalar_names` returning EB-shrunk semicircle coordinates `[C_f, S_f, R_f]` and zero-label rigidity scalars (`r_weighted_mean`, `r_unweighted_mean`, `r_std`).
- **Function-Word-Anchored Masked Bigrams (*Delo* v2.1):** `rayon`-parallel `fit_fw_masked_bigrams` and `transform_fw_masked_bigrams_batch` dropping `<MASK>→<MASK>` transitions, resetting at paragraph boundaries, with reference-only `min_df`, smooth IDF, `sqrt` TF, and L2 normalization.
- **Reference-Only Attribution (`zerostylo.explain`):** `WithinAuthorWhitener` and `whiten_within_author` (shrinkage within-author covariance whitening with optional `sqrt` stabilization and centroid scoring).
- **Model-Free Flow-JEPA Distillations (`zerostylo.explain`):** `length_residualize`, `punct_vs_syntax_divergence`, `conditional_knn_spread` (O(k·D) via streaming Rust `symz_topk`), and `intra_doc_dispersion` (`ChunkDispersion`, `DispersionReport`).
- Deterministic plain-language `describe_feature` labels for `r_weighted_mean`, `r_unweighted_mean`, `r_std`, and `fw_bg:*`.

## [0.1.0] - 2026-12-27

### Added
- Mixed Rust + Python `maturin` package layout (`zerostylo._zerostylo` wrapped by `python/zerostylo/`) with `abi3-py310` stable ABI wheels and NumPy-only runtime dependency.
- Pure-Rust testability (`crate-type = ["cdylib", "rlib"]` with optional `extension-module` Cargo feature) and standalone `cargo test` + `pytest` suites.
- Shared `src/text_norm.rs` with zero-width stripping, 36-char Cyrillic/Greek-to-Latin confusable folding, and pure-Rust `normalize_structured_text` / `normalize_structured_text_batch` for Markdown/RST documents.
- Homoglyph and zero-width character normalization enabled by default (`normalize_confusables=True`) in both `SkeletonTokenizer` and `EnglishSkeletonTokenizer`.
- Language-agnostic prosody mode (`lang_agnostic=True`, returning 20-channel `60d` dispersion & dynamics vectors) alongside the full 32-channel (`96d`) Slovenian mode.
- Built-in curated closed-class and entropy-gated vocabularies (`en_fw`, `en_skeleton_1k`, `en_skeleton_8k`, `sl_tier1`, `sl_tier2`, `sl_invariable`) via `list_vocabs()`, `load_vocab()`, and `vocab_path()`.
- Self-documenting feature-name registries (`prosody_frame_names`, `prosody_feature_names`, `ai_distill_feature_names`, `shuffle_excess_feature_names`, `dense_stat_names`).
- Sentence-span forensic tracing (`extract_sentence_frames`) returning exact Python Unicode character offsets.
- Model-free explainability module (`zerostylo.explain`): `compute_conflict_score`, `describe_feature`, `explain_pair`, and `explain_outliers` with `.to_dict()` and `.to_markdown()` renderers.
- PEP 561 `py.typed` marker and `_zerostylo.pyi` type stubs.
- Dual license (`MIT OR Apache-2.0`) and cross-platform GitHub Actions CI workflow.
- Backward-compatible aliases for legacy `Rust*` and `*_rs` symbols.
