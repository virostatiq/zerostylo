# Core Rust Primitives (`zerostylo._zerostylo`)

Compiled `abi3-py310` Rust extension (`rayon`-parallel). All symbols below are also re-exported from the top-level `zerostylo` package (with clean aliases `SkeletonTokenizer`, `EnglishSkeletonTokenizer`, `clean_reddit_*`, `fit_tfidf_vocab`, `transform_tfidf_batch`, `fit_standard_scaler`, and `standardize_clip_l2`). For exact PEP 561 type signatures, see [`_zerostylo.pyi`](https://github.com/virostatiq/zerostylo/blob/master/python/zerostylo/_zerostylo.pyi).

## Text Normalization

::: zerostylo._zerostylo.normalize_structured_text
::: zerostylo._zerostylo.normalize_structured_text_batch

## Skeleton Tokenizers

::: zerostylo._zerostylo.RustSkeletonTokenizer
::: zerostylo._zerostylo.RustEnglishSkeletonTokenizer

## Corpus, Cadence & N-Grams

::: zerostylo._zerostylo.parse_vert_to_text
::: zerostylo._zerostylo.parse_vert_batch
::: zerostylo._zerostylo.compute_mattr
::: zerostylo._zerostylo.compute_cadence_stats
::: zerostylo._zerostylo.extract_fixed_vocab_counts
::: zerostylo._zerostylo.fit_fw_masked_bigrams
::: zerostylo._zerostylo.transform_fw_masked_bigrams_batch

## Prosody & Sentence Spans

::: zerostylo._zerostylo.extract_prosodic_features
::: zerostylo._zerostylo.extract_prosodic_batch
::: zerostylo._zerostylo.extract_sentence_frames
::: zerostylo._zerostylo.prosody_frame_names
::: zerostylo._zerostylo.prosody_feature_names

## Zero-Parameter AI-Detection & Typography Primitives

::: zerostylo._zerostylo.extract_ai_distill_batch
::: zerostylo._zerostylo.extract_ai_distill_sl_batch
::: zerostylo._zerostylo.extract_shuffle_excess_batch
::: zerostylo._zerostylo.extract_typography_stats_batch
::: zerostylo._zerostylo.ai_distill_feature_names
::: zerostylo._zerostylo.ai_distill_sl_feature_names
::: zerostylo._zerostylo.shuffle_excess_feature_names
::: zerostylo._zerostylo.typography_stat_names

## Unified Features, Spectrograms & Polar Rigidity

::: zerostylo._zerostylo.extract_features_v2_batch
::: zerostylo._zerostylo.dense_stat_names
::: zerostylo._zerostylo.extract_spectrogram_soft_batch
::: zerostylo._zerostylo.extract_spectrogram_3scale_batch
::: zerostylo._zerostylo.spectrogram_structural_names
::: zerostylo._zerostylo.extract_polar_rigidity_batch
::: zerostylo._zerostylo.polar_rigidity_scalar_names

## Classical Stylometry & Streaming Retrieval

::: zerostylo._zerostylo.zscore_by_corpus
::: zerostylo._zerostylo.rank_probit_transform
::: zerostylo._zerostylo.classical_similarity_matrix
::: zerostylo._zerostylo.general_impostors_matrix
::: zerostylo._zerostylo.symz_matrix
::: zerostylo._zerostylo.symz_topk
::: zerostylo._zerostylo.csls_topk

## TF-IDF & Scaling

::: zerostylo._zerostylo.fit_tfidf_vocab_rs
::: zerostylo._zerostylo.transform_tfidf_batch_rs
::: zerostylo._zerostylo.fit_standard_scaler_rs
::: zerostylo._zerostylo.standardize_clip_l2_rs

## Social Media Cleaners

::: zerostylo._zerostylo.clean_reddit_comment_rs
::: zerostylo._zerostylo.clean_reddit_comments_batch_rs
::: zerostylo._zerostylo.clean_reddit_en_comment_rs
::: zerostylo._zerostylo.clean_reddit_en_comments_batch_rs

## Slovenian Demographic Extractors

::: zerostylo._zerostylo.extract_gender_v2_streams
::: zerostylo._zerostylo.extract_gender_v2_batch
::: zerostylo._zerostylo.extract_region_streams
::: zerostylo._zerostylo.extract_region_batch
::: zerostylo._zerostylo.extract_age_streams
::: zerostylo._zerostylo.extract_age_batch
