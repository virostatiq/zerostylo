# API Reference

All public symbols are re-exported directly from the top-level `zerostylo` package.

| Module | Contents |
| :--- | :--- |
| **[Core Rust Primitives](core.md)** (`zerostylo._zerostylo`) | Text normalization, skeleton tokenizers, prosody & spans, AI-detection primitives, features & spectrograms, TF-IDF, classical metrics & streaming retrieval, social cleaners, and Slovenian demographic extractors |
| **[English 492d AI Detector](en-ai.md)** (`zerostylo.en_ai`) | `EN_492_SCHEMA`, `en_492_feature_names`, `extract_en_492_batch`, `EnAiDetector` |
| **[Slovenian 685d AI Detector](sl-ai.md)** (`zerostylo.sl_ai`) | `SL_685_SCHEMA`, `sl_685_feature_names`, `extract_sl_685_batch`, `SlAiDetector`, `verify_model_manifest` |
| **[Explainability & Whitening](explain.md)** (`zerostylo.explain`) | `explain_pair`, `compute_conflict_score`, `explain_outliers`, `WithinAuthorWhitener`, Flow-JEPA distillations, `flag_relative_contrast_spikes`, `fuse_symz_scores` |
| **[Corpus Index](corpus-index.md)** (`zerostylo.index`) | `CorpusIndex`, `QueryHit`, `CrossCheckPair` |
| **[Built-in Vocabularies](vocabs.md)** (`zerostylo.vocabs`) | `list_vocabs`, `load_vocab`, `vocab_path` |

Legacy `Rust*` and `*_rs` names remain exported at top level for backward compatibility.
