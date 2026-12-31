from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

ClassicalMetric = Literal[
    "burrows_l1", "wurzburg_cos", "canberra", "ruzicka", "quadratic_l2"
]
TfidfAnalyzer = Literal["word", "char_wb"]
NgramMode = Literal["char", "word"]
SpectrogramUnit = Literal["sentence", "clause", "tweet"]
SpectrogramXScale = Literal[
    "linear_char", "linear_tok", "chebyshev_char", "dual_edge_log", "polar_2d_fan"
]

def normalize_structured_text(text: str) -> str: ...
def normalize_structured_text_batch(texts: Sequence[str]) -> list[str]: ...

class RustSkeletonTokenizer:
    def __init__(
        self,
        tok_to_id: dict[str, int],
        suf4: dict[str, int],
        suf3: dict[str, int],
        suf2: dict[str, int],
        morph_other: int,
        normalize_confusables: bool = True,
    ) -> None: ...
    def encode_text(
        self, text: str
    ) -> tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]: ...
    def encode_chunks(
        self,
        text: str,
        seq_len: int,
        stride: int | None = None,
        max_chunks: int = 16,
        min_tokens: int = 1,
    ) -> list[tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]]: ...
    def encode_batch_chunks(
        self,
        texts: Sequence[str],
        seq_len: int,
        max_chunks: int,
        min_tokens: int,
    ) -> list[
        tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]] | None
    ]: ...
    def pack_short_batch(
        self,
        texts: Sequence[str],
        seq_len: int,
        max_chunks: int,
        min_tokens: int,
        sep_id: int,
    ) -> tuple[NDArray[np.uint16], NDArray[np.uint8], NDArray[np.uint8]] | None: ...

class RustEnglishSkeletonTokenizer:
    def __init__(
        self,
        tok_to_id: dict[str, int],
        suf4: dict[str, int],
        suf3: dict[str, int],
        suf2: dict[str, int],
        morph_other: int,
        normalize_confusables: bool = True,
    ) -> None: ...
    def encode_text(
        self, text: str
    ) -> tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]: ...
    def encode_batch(
        self, texts: Sequence[str]
    ) -> list[tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8]]]: ...
    def encode_text_with_char_hash(
        self, text: str, n_buckets: int = 2048
    ) -> tuple[
        NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.int16]
    ]: ...
    def encode_batch_with_char_hash(
        self, texts: Sequence[str], n_buckets: int = 2048
    ) -> list[
        tuple[NDArray[np.int16], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.int16]]
    ]: ...

def parse_vert_to_text(raw: str) -> str: ...
def parse_vert_batch(docs: Sequence[str]) -> list[str]: ...

def compute_mattr(words: Sequence[str], window: int = 100) -> float: ...
def compute_cadence_stats(text: str, allowed_fw: set[str]) -> dict[str, float]: ...
def extract_fixed_vocab_counts(
    texts: Sequence[str],
    vocab: dict[str, int],
    ngram_min: int = 3,
    ngram_max: int = 5,
    mode: NgramMode = "char",
) -> NDArray[np.float32]: ...
def fit_fw_masked_bigrams(
    texts: Sequence[str],
    fw_vocab: Sequence[str],
    min_df: int = 5,
    max_features: int | None = None,
    split_single_newline: bool = False,
) -> tuple[list[str], NDArray[np.float32]]: ...
def transform_fw_masked_bigrams_batch(
    texts: Sequence[str],
    fw_vocab: Sequence[str],
    bigram_vocab: Sequence[str],
    idf: NDArray[np.float32] | None = None,
    sqrt_tf: bool = True,
    l2_norm: bool = True,
    split_single_newline: bool = False,
) -> NDArray[np.float32]: ...

def extract_ai_distill_batch(
    texts: Sequence[str], max_sents: int = 200
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def extract_ai_distill_sl_batch(
    texts: Sequence[str], max_sents: int = 200
) -> NDArray[np.float32]: ...
def extract_shuffle_excess_batch(
    texts: Sequence[str], max_sents: int = 200, n_shuffles: int = 5
) -> NDArray[np.float32]: ...
def ai_distill_feature_names() -> tuple[list[str], list[str]]: ...
def ai_distill_sl_feature_names() -> list[str]: ...
def shuffle_excess_feature_names() -> list[str]: ...

def extract_prosodic_features(
    text: str,
    max_sents: int = 200,
    min_sents: int = 5,
    lang_agnostic: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32], bool]: ...
def extract_prosodic_batch(
    texts: Sequence[str],
    max_sents: int = 200,
    min_sents: int = 5,
    lang_agnostic: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]: ...
def extract_sentence_frames(
    text: str, max_sents: int = 200, lang_agnostic: bool = False
) -> tuple[NDArray[np.float32], list[tuple[int, int]]]: ...
def prosody_frame_names(lang_agnostic: bool = False) -> list[str]: ...
def prosody_feature_names(
    lang_agnostic: bool = False,
) -> tuple[list[str], list[str]]: ...

def clean_reddit_comment_rs(
    text: str,
    sl_vocab: Sequence[str],
    max_stripped_frac: float,
    sl_only: bool,
    min_words: int,
) -> tuple[str, int]: ...
def clean_reddit_comments_batch_rs(
    texts: Sequence[str],
    sl_vocab: Sequence[str],
    max_stripped_frac: float,
    sl_only: bool,
    min_words: int,
) -> tuple[list[str], list[int]]: ...
def clean_reddit_en_comment_rs(
    text: str,
    fw_vocab: Sequence[str],
    max_stripped_frac: float = 0.50,
    min_words: int = 0,
    min_ascii_ratio: float = 0.85,
    min_fw_rate: float = 0.15,
    fw_check_min_words: int = 10,
) -> tuple[str, int]: ...
def clean_reddit_en_comments_batch_rs(
    texts: Sequence[str],
    fw_vocab: Sequence[str],
    max_stripped_frac: float = 0.50,
    min_words: int = 0,
    min_ascii_ratio: float = 0.85,
    min_fw_rate: float = 0.15,
    fw_check_min_words: int = 10,
) -> tuple[list[str], list[int]]: ...

def symz_topk(
    q: NDArray[np.float32],
    p: NDArray[np.float32],
    k: int = 200,
    exclude_self: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...
def csls_topk(
    q: NDArray[np.float32],
    p: NDArray[np.float32],
    k_top: int = 200,
    k_csls: int = 10,
    exclude_self: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...

def zscore_by_corpus(
    x: NDArray[np.float32], clip: float = 6.0
) -> NDArray[np.float32]: ...
def rank_probit_transform(x: NDArray[np.float32]) -> NDArray[np.float32]: ...
def classical_similarity_matrix(
    q: NDArray[np.float32],
    p: NDArray[np.float32],
    metric: ClassicalMetric = "wurzburg_cos",
    weights: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]: ...
def general_impostors_matrix(
    q: NDArray[np.float32],
    p: NDArray[np.float32],
    n_iter: int = 100,
    feat_frac: float = 0.5,
    n_impostors: int = 50,
    metric: ClassicalMetric = "wurzburg_cos",
    seed: int = 42,
) -> NDArray[np.float32]: ...
def symz_matrix(s: NDArray[np.float32]) -> NDArray[np.float32]: ...

def extract_gender_v2_streams(
    text: str,
    invariable_words: Sequence[str],
) -> tuple[str, str, str, str, str, NDArray[np.float64], NDArray[np.float64]]: ...
def extract_gender_v2_batch(
    texts: Sequence[str],
    invariable_words: Sequence[str],
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def extract_region_streams(
    text: str, closed_vocab: Sequence[str]
) -> tuple[str, NDArray[np.float32], int]: ...
def extract_region_batch(
    texts: Sequence[str], closed_vocab: Sequence[str]
) -> tuple[list[str], NDArray[np.float32], list[int]]: ...
def extract_age_streams(
    text: str,
    closed_vocab: Sequence[str],
    older_formal: Sequence[str],
    younger_colloq: Sequence[str],
    internet_slang: Sequence[str],
) -> tuple[str, NDArray[np.float32], int]: ...
def extract_age_batch(
    texts: Sequence[str],
    closed_vocab: Sequence[str],
    older_formal: Sequence[str],
    younger_colloq: Sequence[str],
    internet_slang: Sequence[str],
) -> tuple[list[str], NDArray[np.float32], list[int]]: ...

def extract_features_v2_batch(
    texts: Sequence[str],
    allowed_words: Sequence[str],
    invariable_words: Sequence[str],
) -> tuple[list[tuple[str, str, str, str, str, str, str, str, str]], NDArray[np.float64]]: ...
def dense_stat_names() -> list[str]: ...

def extract_spectrogram_soft_batch(
    texts: Sequence[str],
    words: Sequence[str],
    morph_suffixes: Sequence[str],
    morph_prefixes: Sequence[str],
    unit: SpectrogramUnit = "sentence",
    min_tweet_chars: int = 12,
    n_bins: int = 8,
    x_scale: SpectrogramXScale = "linear_char",
    d_max: float = 8.0,
) -> NDArray[np.float32]: ...
def extract_spectrogram_3scale_batch(
    texts: Sequence[str],
    words: Sequence[str],
    morph_suffixes: Sequence[str],
    morph_prefixes: Sequence[str],
    min_tweet_chars: int = 12,
    n_bins: int = 8,
    x_scale: SpectrogramXScale = "linear_char",
    d_max: float = 8.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def spectrogram_structural_names() -> list[str]: ...
def extract_polar_rigidity_batch(
    texts: Sequence[str],
    words: Sequence[str],
    morph_suffixes: Sequence[str],
    morph_prefixes: Sequence[str],
    unit: SpectrogramUnit = "sentence",
    min_tweet_chars: int = 12,
    eb_alpha: float = 3.0,
    min_active_count: int = 2,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def polar_rigidity_scalar_names() -> list[str]: ...
def typography_stat_names() -> list[str]: ...
def extract_typography_stats_batch(texts: Sequence[str]) -> NDArray[np.float32]: ...

def fit_tfidf_vocab_rs(
    texts: Sequence[str],
    analyzer: TfidfAnalyzer = "word",
    ngram_min: int = 1,
    ngram_max: int = 2,
    max_features: int = 2500,
) -> tuple[list[str], NDArray[np.float32]]: ...
def transform_tfidf_batch_rs(
    texts: Sequence[str],
    vocab: Sequence[str],
    idf: NDArray[np.float32],
    analyzer: TfidfAnalyzer = "word",
    ngram_min: int = 1,
    ngram_max: int = 2,
    sublinear_tf: bool = True,
) -> NDArray[np.float32]: ...
def fit_standard_scaler_rs(
    x: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def standardize_clip_l2_rs(
    x: NDArray[np.float32],
    mu: NDArray[np.float32],
    sd: NDArray[np.float32],
    clip_val: float = 5.0,
) -> NDArray[np.float32]: ...
