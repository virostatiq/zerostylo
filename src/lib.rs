use pyo3::prelude::*;

mod ai_distill;
mod cadence;
mod classical;
mod demographics;
mod features_v2;
mod ngrams;
mod prosody;
mod reddit;
mod reddit_en;
mod retrieval;
mod skeleton;
mod skeleton_en;
mod spectrogram;
mod text_norm;
mod tfidf;
mod typography;
mod vert;

#[pymodule]
fn _zerostylo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Text normalization & structured-doc cleaning
    m.add_function(wrap_pyfunction!(text_norm::normalize_structured_text, m)?)?;
    m.add_function(wrap_pyfunction!(text_norm::normalize_structured_text_batch, m)?)?;

    // Skeleton tokenizers
    m.add_class::<skeleton::RustSkeletonTokenizer>()?;
    m.add_class::<skeleton_en::RustEnglishSkeletonTokenizer>()?;

    // Corpus parsing
    m.add_function(wrap_pyfunction!(vert::parse_vert_to_text, m)?)?;
    m.add_function(wrap_pyfunction!(vert::parse_vert_batch, m)?)?;

    // Cadence, diversity, typography & n-grams
    m.add_function(wrap_pyfunction!(cadence::compute_mattr, m)?)?;
    m.add_function(wrap_pyfunction!(cadence::compute_cadence_stats, m)?)?;
    m.add_function(wrap_pyfunction!(typography::typography_stat_names, m)?)?;
    m.add_function(wrap_pyfunction!(typography::extract_typography_stats_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ngrams::extract_fixed_vocab_counts, m)?)?;
    m.add_function(wrap_pyfunction!(ngrams::fit_fw_masked_bigrams, m)?)?;
    m.add_function(wrap_pyfunction!(ngrams::transform_fw_masked_bigrams_batch, m)?)?;

    // Zero-parameter AI-detection & structural-rhythm features + registries
    m.add_function(wrap_pyfunction!(ai_distill::extract_ai_distill_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::extract_ai_distill_sl_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::extract_shuffle_excess_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::ai_distill_feature_names, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::ai_distill_sl_feature_names, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::shuffle_excess_feature_names, m)?)?;

    // Per-sentence prosody, dispersion, dynamics, spans & registries
    m.add_function(wrap_pyfunction!(prosody::extract_prosodic_features, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::extract_prosodic_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::extract_sentence_frames, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::prosody_frame_names, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::prosody_feature_names, m)?)?;

    // Social-media cleaners (Slovenian & English)
    m.add_function(wrap_pyfunction!(reddit::clean_reddit_comment_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit::clean_reddit_comments_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit_en::clean_reddit_en_comment_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit_en::clean_reddit_en_comments_batch_rs, m)?)?;

    // Retrieval & classical stylometry kernels
    m.add_function(wrap_pyfunction!(retrieval::symz_topk, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::csls_topk, m)?)?;
    m.add_function(wrap_pyfunction!(classical::zscore_by_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(classical::rank_probit_transform, m)?)?;
    m.add_function(wrap_pyfunction!(classical::classical_similarity_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(classical::general_impostors_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(classical::symz_matrix, m)?)?;

    // Level A demographic feature extractors (Slovenian)
    m.add_function(wrap_pyfunction!(demographics::extract_gender_v2_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_gender_v2_batch, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_region_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_region_batch, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_age_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_age_batch, m)?)?;

    // Unified v2 features, spectrograms & TF-IDF
    m.add_function(wrap_pyfunction!(features_v2::extract_features_v2_batch, m)?)?;
    m.add_function(wrap_pyfunction!(features_v2::dense_stat_names, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::extract_spectrogram_soft_batch, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::extract_spectrogram_3scale_batch, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::spectrogram_structural_names, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::extract_polar_rigidity_batch, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::polar_rigidity_scalar_names, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::fit_tfidf_vocab_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::transform_tfidf_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::fit_standard_scaler_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::standardize_clip_l2_rs, m)?)?;

    Ok(())
}
