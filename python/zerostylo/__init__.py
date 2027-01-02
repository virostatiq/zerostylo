"""zerostylo: Fast, model-free, zero-NLP stylometry primitives in Rust."""

from __future__ import annotations

from zerostylo._zerostylo import (
    RustEnglishSkeletonTokenizer,
    RustSkeletonTokenizer,
    ai_distill_feature_names,
    ai_distill_sl_feature_names,
    classical_similarity_matrix,
    clean_reddit_comment_rs,
    clean_reddit_comments_batch_rs,
    clean_reddit_en_comment_rs,
    clean_reddit_en_comments_batch_rs,
    compute_cadence_stats,
    compute_mattr,
    csls_topk,
    dense_stat_names,
    extract_age_batch,
    extract_age_streams,
    extract_ai_distill_batch,
    extract_ai_distill_sl_batch,
    extract_features_v2_batch,
    extract_fixed_vocab_counts,
    extract_gender_v2_batch,
    extract_gender_v2_streams,
    extract_polar_rigidity_batch,
    extract_prosodic_batch,
    extract_prosodic_features,
    extract_region_batch,
    extract_region_streams,
    extract_sentence_frames,
    extract_shuffle_excess_batch,
    extract_spectrogram_3scale_batch,
    extract_spectrogram_soft_batch,
    extract_typography_stats_batch,
    fit_fw_masked_bigrams,
    polar_rigidity_scalar_names,
    spectrogram_structural_names,
    fit_standard_scaler_rs,
    fit_tfidf_vocab_rs,
    general_impostors_matrix,
    normalize_structured_text,
    normalize_structured_text_batch,
    parse_vert_batch,
    parse_vert_to_text,
    prosody_feature_names,
    prosody_frame_names,
    rank_probit_transform,
    shuffle_excess_feature_names,
    standardize_clip_l2_rs,
    symz_matrix,
    symz_topk,
    transform_fw_masked_bigrams_batch,
    transform_tfidf_batch_rs,
    typography_stat_names,
    zscore_by_corpus,
)
from zerostylo.en_ai import (
    EN_492_SCHEMA,
    EnAiDetector,
    en_492_feature_names,
    extract_en_492_batch,
)
from zerostylo.sl_ai import (
    SL_685_SCHEMA,
    SlAiDetector,
    extract_sl_685_batch,
    sl_685_feature_names,
    verify_model_manifest,
)
from zerostylo.explain import (
    ChunkDispersion,
    DispersionReport,
    FeatureContribution,
    OutlierReport,
    PairExplanation,
    SentenceOutlier,
    WithinAuthorWhitener,
    compute_conflict_score,
    conditional_knn_spread,
    describe_feature,
    explain_outliers,
    explain_pair,
    flag_relative_contrast_spikes,
    fuse_symz_scores,
    intra_doc_dispersion,
    length_residualize,
    punct_vs_syntax_divergence,
    whiten_within_author,
)
from zerostylo.index import CorpusIndex, CrossCheckPair, QueryHit
from zerostylo.vocabs import list_vocabs, load_vocab, vocab_path

# Clean public aliases (legacy *_rs and Rust* names remain exported above for backward compatibility)
SkeletonTokenizer = RustSkeletonTokenizer
EnglishSkeletonTokenizer = RustEnglishSkeletonTokenizer
clean_reddit_comment = clean_reddit_comment_rs
clean_reddit_comments_batch = clean_reddit_comments_batch_rs
clean_reddit_en_comment = clean_reddit_en_comment_rs
clean_reddit_en_comments_batch = clean_reddit_en_comments_batch_rs
fit_tfidf_vocab = fit_tfidf_vocab_rs
transform_tfidf_batch = transform_tfidf_batch_rs
fit_standard_scaler = fit_standard_scaler_rs
standardize_clip_l2 = standardize_clip_l2_rs

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # Clean class aliases
    "SkeletonTokenizer",
    "EnglishSkeletonTokenizer",
    # Legacy class names
    "RustSkeletonTokenizer",
    "RustEnglishSkeletonTokenizer",
    # Text normalization
    "normalize_structured_text",
    "normalize_structured_text_batch",
    # Corpus & cadence
    "parse_vert_to_text",
    "parse_vert_batch",
    "compute_mattr",
    "compute_cadence_stats",
    "extract_typography_stats_batch",
    "typography_stat_names",
    "extract_fixed_vocab_counts",
    "fit_fw_masked_bigrams",
    "transform_fw_masked_bigrams_batch",
    # Prosody & forensic spans
    "extract_prosodic_features",
    "extract_prosodic_batch",
    "extract_sentence_frames",
    "prosody_frame_names",
    "prosody_feature_names",
    # Zero-parameter AI-detection features
    "extract_ai_distill_batch",
    "extract_ai_distill_sl_batch",
    "extract_shuffle_excess_batch",
    "ai_distill_feature_names",
    "ai_distill_sl_feature_names",
    "shuffle_excess_feature_names",
    "EN_492_SCHEMA",
    "SL_685_SCHEMA",
    "en_492_feature_names",
    "extract_en_492_batch",
    "EnAiDetector",
    "sl_685_feature_names",
    "extract_sl_685_batch",
    "SlAiDetector",
    "verify_model_manifest",
    # Unified features & spectrograms
    "extract_features_v2_batch",
    "dense_stat_names",
    "extract_spectrogram_soft_batch",
    "extract_spectrogram_3scale_batch",
    "spectrogram_structural_names",
    "extract_polar_rigidity_batch",
    "polar_rigidity_scalar_names",
    # TF-IDF (clean + legacy aliases)
    "fit_tfidf_vocab",
    "transform_tfidf_batch",
    "fit_standard_scaler",
    "standardize_clip_l2",
    "fit_tfidf_vocab_rs",
    "transform_tfidf_batch_rs",
    "fit_standard_scaler_rs",
    "standardize_clip_l2_rs",
    # Classical stylometry & retrieval
    "zscore_by_corpus",
    "rank_probit_transform",
    "classical_similarity_matrix",
    "general_impostors_matrix",
    "symz_matrix",
    "symz_topk",
    "csls_topk",
    # Reddit cleaners (clean + legacy aliases)
    "clean_reddit_comment",
    "clean_reddit_comments_batch",
    "clean_reddit_en_comment",
    "clean_reddit_en_comments_batch",
    "clean_reddit_comment_rs",
    "clean_reddit_comments_batch_rs",
    "clean_reddit_en_comment_rs",
    "clean_reddit_en_comments_batch_rs",
    # Demographics (Slovenian Level A)
    "extract_gender_v2_streams",
    "extract_gender_v2_batch",
    "extract_region_streams",
    "extract_region_batch",
    "extract_age_streams",
    "extract_age_batch",
    # Built-in vocabularies
    "list_vocabs",
    "load_vocab",
    "vocab_path",
    # Explainability & v0.2 distillations
    "FeatureContribution",
    "PairExplanation",
    "SentenceOutlier",
    "OutlierReport",
    "ChunkDispersion",
    "DispersionReport",
    "WithinAuthorWhitener",
    "compute_conflict_score",
    "describe_feature",
    "explain_pair",
    "explain_outliers",
    "whiten_within_author",
    "length_residualize",
    "punct_vs_syntax_divergence",
    "conditional_knn_spread",
    "intra_doc_dispersion",
    "flag_relative_contrast_spikes",
    "fuse_symz_scores",
    # Corpus index & cross-checking
    "CorpusIndex",
    "QueryHit",
    "CrossCheckPair",
]
