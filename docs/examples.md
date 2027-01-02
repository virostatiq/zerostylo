# Runnable Examples

Self-contained scripts using synthetic English & Slovenian samples in `examples/data/` (zero external data or NLP dependencies):

| Script | Demonstrates |
| :--- | :--- |
| [`01_authorship_attribution.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/01_authorship_attribution.py) | Zero-training authorship matching (`en_fw` + `P60` + `wurzburg_cos` + `SymZ`, `6/6` top-1) |
| [`02_explainability_and_outliers.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/02_explainability_and_outliers.py) | `explain_pair`, Conflict Score `C`, English splice detection & Slovenian Unicode spans |
| [`03_ai_features_and_normalization.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/03_ai_features_and_normalization.py) | `normalize_structured_text`, `track_a`/`track_b_en`/`shuffle_excess`, homoglyph + ZWS defense |
| [`04_benchmark_throughput.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/04_benchmark_throughput.py) | Reproducible local CPU throughput benchmark (`--quick` for CI) |
| [`05_spectrogram_and_plots.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/05_spectrogram_and_plots.py) | Regenerates all showcase PNGs in `assets/` (optional `matplotlib`) |
| [`06_corpus_index_and_crosscheck.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/06_corpus_index_and_crosscheck.py) | `CorpusIndex` persistence, one-to-many search & Mutual-#1 alias cross-check |
| [`07_windowed_ai_annotation.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/07_windowed_ai_annotation.py) | Windowed AI-regularity & style-shift scan with final annotated document output (`--plot` optional) |
| [`08_within_author_whitening_and_fw_bigrams.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/08_within_author_whitening_and_fw_bigrams.py) | *Delo* v2.1 recipe: `Bigrams_FW` (`fit/transform_fw_masked_bigrams`) + `WithinAuthorWhitener` |
| [`09_spectrogram_geometry_and_flow_distillations.py`](https://github.com/virostatiq/zerostylo/blob/master/examples/09_spectrogram_geometry_and_flow_distillations.py) | `H99` `dual_edge_log`/`polar_2d_fan`, polar rigidity `R_f`, `length_residualize`, `conditional_knn_spread`, `intra_doc_dispersion` |

## Running Locally

```bash
python examples/01_authorship_attribution.py
python examples/02_explainability_and_outliers.py
python examples/03_ai_features_and_normalization.py
python examples/04_benchmark_throughput.py
python examples/05_spectrogram_and_plots.py
python examples/06_corpus_index_and_crosscheck.py
python examples/07_windowed_ai_annotation.py --plot assets/windowed_ai_annotation.png
python examples/08_within_author_whitening_and_fw_bigrams.py
python examples/09_spectrogram_geometry_and_flow_distillations.py
```
