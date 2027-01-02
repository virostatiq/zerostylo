# AI Detection & Normalization

`zerostylo` is **model-free**: it ships no neural weights or pretrained models. Instead, it provides fast, homoglyph-safe, zero-NLP feature extractors in Rust plus an optional thin `EnAiDetector` wrapper for external LightGBM models.

![Windowed AI-Regularity & Document Annotation](../assets/windowed_ai_annotation.png)

## Structured Text Normalization

Always normalize Markdown, RST, or bulleted documents before extracting AI-detection features. `normalize_structured_text` strips zero-width characters, folds 36 Cyrillic/Greek-to-Latin confusables, and converts structured formatting into clean punctuated prose natively in Rust:

```python
import zerostylo

clean = zerostylo.normalize_structured_text(markdown_doc)
clean_batch = zerostylo.normalize_structured_text_batch(docs)
```

## Zero-Parameter AI-Detection Feature Families

| Extractor | Output Shape | Language | Description |
| :--- | :--- | :---: | :--- |
| `extract_ai_distill_batch(norm)` | `(track_a[N, 278], track_b_en[N, 173])` | Any + EN | `track_a`: strictly zero-word language-agnostic structural rhythm. `track_b_en`: static EN closed-class + morph skeleton. |
| `extract_ai_distill_sl_batch(norm)` | `track_b_sl[N, 173]` | SL | Slovenian closed-class clitics, particles, simplexes, 11-class morph-skeleton Markov-1/2 + LZ78, and boundary ratios. |
| `extract_shuffle_excess_batch(norm)` | `shuf[N, 30]` | Any | Seeded shuffle-null sequential excess features (`max_sents=200`, `n_shuffles=5`). |
| `extract_typography_stats_batch(raw)` | `typo[N, 8]` | Any / SL | URL/decimal-safe raw-surface orthographic hygiene & Slovenian caron-drop stats (`missing_space_after_punct_rate`, `sl_diacritic_drop_rate`, etc.). |
| `extract_en_492_batch(raw)` | `X[N, 492]` | EN | Unified `v0.3.1` matrix (`EN_492_SCHEMA = "en_492_v1"`): `track_a (278) + track_b_en (173) + shuffle_excess (30) + polar_rigidity (3) + typography (8)`. |
| `extract_sl_685_batch(raw)` | `X[N, 685]` | SL | Unified `v0.4.0` matrix (`SL_685_SCHEMA = "sl_685_v1"`): `prosody P96+DYN96+has_p (193) + track_a (278) + shuffle_excess (30) + track_b_sl (173) + polar_rigidity (3, sl_tier1) + typography (8)`. |

Exact ordered feature names are returned by `ai_distill_feature_names()`, `ai_distill_sl_feature_names()`, `shuffle_excess_feature_names()`, `typography_stat_names()`, `en_492_feature_names()`, and `sl_685_feature_names()`.

## Unified English `492d` & Slovenian `685d` Pipelines (`EnAiDetector` / `SlAiDetector`)

Both wrappers lazy-import `lightgbm` (so `zerostylo` itself remains strictly NumPy-only), support binary and 3-class boosters, expose `scan_document()` with `Mode C` relative-contrast spike detection, and accept an optional `manifest_path=` for `schema_version`, `min_zerostylo_version`, and `sha256` verification:

```python
import zerostylo

# English 492d
X_en = zerostylo.extract_en_492_batch([markdown_doc])
det_en = zerostylo.EnAiDetector("path/to/en_492d_3cls.txt", manifest_path="manifest_en.json")
report_en = det_en.scan_document(markdown_doc, window_words=400, stride_words=200)

# Slovenian 685d (v0.4.0)
X_sl = zerostylo.extract_sl_685_batch([sl_doc])
det_sl = zerostylo.SlAiDetector("path/to/sl_685d.txt", manifest_path="manifest_sl.json")
report_sl = det_sl.scan_document(sl_doc, window_words=400, stride_words=200)
```

## Relative-Contrast `Mode C` Spike Detection

Human→LLM in-place rewrites (`Mode C`) often spike sharply *relative to the rest of the document* while staying below an absolute `0.70` cutoff. `flag_relative_contrast_spikes` surfaces those windows without relaxing hard thresholds:

```python
import zerostylo

flags = zerostylo.flag_relative_contrast_spikes(
    probs,
    hard_threshold=0.70,
    min_prob=0.15,
    min_delta=0.15,
    min_ratio=5.0,
    min_windows=3,
)
```

See `examples/03_ai_features_and_normalization.py` and `examples/07_windowed_ai_annotation.py` for runnable scripts.
