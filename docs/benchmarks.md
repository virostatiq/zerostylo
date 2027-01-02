# Benchmarks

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
| **Late-2026 Frontier SL (`H107`)** (`≤2022` theses & columns, `Mode A` & `Mode C`) | Unseen Opus 5.5/5.6 & Gemini 4 Neon splices | `674d` (`extract_sl_685_batch[:, :674]`) + external `LightGBM` | **`0.9519` (`A 0.9988`, `C 0.9050`)** | **`0.00%` `≤2022` col FPR@85%** (`0/274`), `0.80%` theses (`2/250`), `Top-1 0.925` |
| **SloLitAA** (SL literary, 20 authors) | Authorship (`LOBO` / Work F1) | `fw_rate` (`0M` neural) + external `LinearSVC` | **`0.9608` / `1.0000`** | Zero literary training |
| **siParl 4.0** (SL parliament, 1990–2022) | Speaker-disjoint Age & Ideology | `fw_rate` + external linear probe | **Age `r=0.644` / Ideo `0.840` AUC** | `2017–2020` window (beats TF-IDF on Age) |

## Pinned `v0.2.0` Reference Benchmarks (`benchmarks/`)

Pure `zerostylo` + `numpy` (zero PyTorch, zero `scikit-learn`, zero neural weights):

### Slovenian Literary — `SloLitAA` (`20-0-leave_one_book_max`, `2.03s` extraction)

| Method | Chunk Top-1 | Macro-F1 | Work-F1 | Note |
| :--- | ---: | ---: | ---: | :--- |
| `FW_only` (`sl_tier2` sqrt) | `0.9335` | `0.9459` | **`1.0000`** | Zero neural weights |
| `FW_whitened` (`shrink=0.25`) | `0.9831` | `0.9777` | **`1.0000`** | `+4.96 pp` from whitening |
| `Bigrams_FW` (`min_df=5`) | `0.9441` | `0.9507` | **`1.0000`** | Drops `<MASK>→<MASK>` |
| `Spec_linear_char` (8-bin) | `0.5812` | `0.6028` | `0.6867` | v0.1 baseline |
| `Spec_dual_edge_log` (8-bin) | `0.6466` | `0.6547` | **`0.8000`** | `+6.54 pp` Top-1 / `+11.33 pp` Work-F1 |
| `JointStyle_compact_raw` | `0.7015` | `0.7117` | `0.9333` | Unwhitened concat |
| **`JointStyle_whitened`** | **`0.9937`** | **`0.9909`** | **`1.0000`** | **`+29.22 pp` over raw; beats Lexical!** |
| `Lexical_10k_TFIDF` *(ref)* | `0.9652` | `0.9711` | `1.0000` | Word 1-gram TF-IDF |

### English Cross-Time / Cross-Category (`400` pairs each, `symz_topk`)

| Method | `blogs_chrono` Top-1 / MRR | `amazon_xcat` Top-1 / MRR |
| :--- | :---: | :---: |
| `FW_only` (`en_skeleton_1k`) | `0.5325 / 0.6059` | `0.0725 / 0.1221` |
| `Bigrams_FW` (`min_df=5`) | `0.2175 / 0.2990` | `0.0275 / 0.0611` |
| `Spec_linear_char` | `0.3250 / 0.4255` | `0.0975 / 0.1474` |
| `Spec_dual_edge_log` | **`0.3725 / 0.4688`** | **`0.0975 / 0.1521`** |
| **`JointStyle_raw`** | `0.6225 / 0.6910` | **`0.1325 / 0.2006`** *(beats Lexical!)* |
| `Lexical_10k_TFIDF` *(ref)* | `0.7350 / 0.7918` | `0.1225 / 0.1737` |

### Regression Suite Commands

```bash
python benchmarks/run_sl_reference.py --data-dir /path/to/SloLitAA --out-json /tmp/out_sl.json
python benchmarks/run_en_reference.py \
    --transfer-dir /path/to/eval_en_transfer \
    --raid-parquet /path/to/raid_clean.parquet \
    --editlens-parquet /path/to/test_llama-00000-of-00001.parquet \
    --out-json /tmp/out_en.json
python benchmarks/check_regressions.py \
    --baseline benchmarks/baselines_v0.2.0.json \
    --sl-json /tmp/out_sl.json \
    --en-json /tmp/out_en.json \
    --tol 0.005
```
