# Getting Started

## Installation

=== "pip"

    ```bash
    pip install zerostylo
    ```

=== "uv"

    ```bash
    uv pip install zerostylo
    ```

=== "From source"

    ```bash
    git clone https://github.com/virostatiq/zerostylo.git
    cd zerostylo
    pip install maturin numpy
    maturin develop --release
    ```

Verify your install:

```python
import zerostylo

print(zerostylo.__version__)
print(zerostylo.list_vocabs())
```

## Built-in Vocabularies

`zerostylo` bundles six audited, closed-class and entropy-gated word lists (~95 KB total):

```python
import zerostylo

print(zerostylo.list_vocabs())
# ['en_fw', 'en_skeleton_1k', 'en_skeleton_8k', 'sl_invariable', 'sl_tier1', 'sl_tier2']

en_fw = zerostylo.load_vocab("en_fw")
sl_tier2 = zerostylo.load_vocab("sl_tier2")
path = zerostylo.vocab_path("en_skeleton_1k")
```

| Vocabulary | Language | Size | Recommended Use |
| :--- | :---: | :---: | :--- |
| `en_fw` | English | `313` | Short texts (`< 300` words) and `polar_rigidity` anchor list |
| `en_skeleton_1k` | English | `1,618` | **Default for essays, articles, and books (`>= 500` words)** |
| `en_skeleton_8k` | English | `7,982` | Large-scale or high-precision literary/editorial attribution |
| `sl_tier1` | Slovenian | — | Compact Slovenian closed-class set (ideal for `WithinAuthorWhitener`) |
| `sl_tier2` | Slovenian | `1,706` | Full Slovenian discourse/syntax vocabulary (`SloLitAA` / long docs) |
| `sl_invariable` | Slovenian | — | Invariable Slovenian function/particle set |

## Task → Recipe Decision Table

| Task | Recommended Entry Points | Guide |
| :--- | :--- | :--- |
| One-to-one or small-pool authorship | `extract_prosodic_batch` + `zscore_by_corpus` + `classical_similarity_matrix` + `symz_matrix` | [Authorship Attribution](authorship.md) |
| Max-accuracy multi-view attribution | `WithinAuthorWhitener` + `fit_fw_masked_bigrams` + `extract_spectrogram_soft_batch(x_scale="dual_edge_log")` + `fuse_symz_scores` | [Authorship Attribution](authorship.md) |
| Large-scale search & alias discovery | `CorpusIndex.from_texts` + `query_text` + `cross_check(mutual_only=True)` | [Corpus Indexing](corpus-index.md) |
| Positional rhythm & originality checks | `extract_spectrogram_3scale_batch` + `extract_polar_rigidity_batch` + `length_residualize` + `conditional_knn_spread` | [Spectrograms & Flow](spectrograms.md) |
| Zero-NLP AI-detection features (EN/SL) | `normalize_structured_text` + `extract_ai_distill_batch` / `extract_ai_distill_sl_batch` + `extract_shuffle_excess_batch` + `extract_typography_stats_batch` | [AI Detection](ai-detection.md) |
| Unified English `492d` AI detector | `extract_en_492_batch` + `EnAiDetector` + `flag_relative_contrast_spikes` | [AI Detection](ai-detection.md) |
| Pairwise evidence & splice spans | `explain_pair` + `compute_conflict_score` + `extract_sentence_frames` + `explain_outliers` | [Explainability](explainability.md) |
