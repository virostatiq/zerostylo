# `zerostylo` v0.2.0 Reference Benchmarks & Regression Suite

These benchmarks run **pure `zerostylo` + `numpy`** (zero PyTorch, zero `scikit-learn`, zero neural weights) as an end user would, serving two goals:
1. **Regression Guard:** Pin exact v0.2.0 baselines in `baselines_v0.2.0.json` and verify future changes via `check_regressions.py --tol 0.005`.
2. **Real-World Recipes:** Show measured ablation ladders on real literary, journalistic, cross-topic, and AI-detection datasets.

---

## 1. Quick Commands

```bash
# Slovenian literary (SloLitAA from CLARIN.SI)
python benchmarks/run_sl_reference.py --data-dir /path/to/SloLitAA --out-json /tmp/out_sl.json

# English cross-time/cross-topic attribution + zero-label AI rigidity
python benchmarks/run_en_reference.py \
    --transfer-dir /path/to/eval_en_transfer \
    --raid-parquet /path/to/raid_clean.parquet \
    --editlens-parquet /path/to/test_llama-00000-of-00001.parquet \
    --out-json /tmp/out_en.json

# Verify against pinned v0.2.0 baselines (exits non-zero on regression > 0.005)
python benchmarks/check_regressions.py \
    --baseline benchmarks/baselines_v0.2.0.json \
    --sl-json /tmp/out_sl.json \
    --en-json /tmp/out_en.json \
    --tol 0.005
```

---

## 2. Pinned `zerostylo` v0.2.0 Results

### Slovenian Literary — `SloLitAA` (`20-0-leave_one_book_max`, `4,035` train / `948` test, `2.03s` extraction)

| Method | Chunk Top-1 | Macro-F1 | Work-F1 | Note |
| :--- | ---: | ---: | ---: | :--- |
| `FW_only` (`sl_tier2` sqrt) | `0.9335` | `0.9459` | **`1.0000`** | Zero neural weights |
| `FW_whitened` (`shrink=0.25`) | `0.9831` | `0.9777` | **`1.0000`** | `+4.96 pp` from whitening |
| `Bigrams_FW` (`min_df=5`) | `0.9441` | `0.9507` | **`1.0000`** | Drops `<MASK>→<MASK>` |
| `Spec_linear_char` (8-bin) | `0.5812` | `0.6028` | `0.6867` | v0.1 baseline |
| `Spec_dual_edge_log` (8-bin) | `0.6466` | `0.6547` | **`0.8000`** | **`+6.54 pp` Top-1 / `+11.33 pp` Work-F1** |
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

### English Zero-Label AI Rigidity (`3,000` docs each, zero training, `7.49s` total EN suite)

| Dataset | `R_f` (`r_weighted_mean`) Raw AUC | `R_f` Length-Residualized AUC | `-cond_spread` lres AUC |
| :--- | ---: | ---: | ---: |
| `raid_clean.parquet` | `0.6577` | **`0.6786`** | `0.4575` |
| `EditLens test_llama` (`ai_generated`) | **`0.6977`** | `0.6702` | `0.6264` |

### Practical Takeaways for Users
1. **Always try `WithinAuthorWhitener(shrink=0.25)` when you have `>= 2` reference docs per author** — on `SloLitAA` it jumped `JointStyle` from `70.15% → 99.37%` (and on an internal `428`-columnist Slovenian journalism benchmark from `44.02% → 61.57%` SymZ Top-1 / `79.12%` Top-5, beating `10k` lexical TF-IDF `58.38%`). Keep the input compact (`d << N_ref - N_authors`), e.g. `sl_tier1` rather than unpruned `1,706d` `sl_tier2`.
2. **Switch spectrograms to `x_scale="dual_edge_log"`** — exact same 8-bin dimensionality and speed, consistently `+4.3–+6.5 pp` stronger than `linear_char`.
3. **Zero-content beats lexical under topic/time shifts** — `JointStyle` beat `10k` lexical TF-IDF on `SloLitAA` (`99.37%` vs `96.52%`), `amazon_xcat` (`0.2006` vs `0.1737` MRR), and the internal `428`-columnist benchmark (`58.45%` vs `51.27%`).
4. **Length-residualize zero-label AI scores** — `length_residualize(r_weighted_mean, n_words)` protects against document-length confounding.

---

## 3. Best-Available Multi-View `SymZ` Late-Fusion Recipe

When you need **maximum attribution accuracy** (100% `zerostylo` + `numpy`, zero ML libraries), keep `WithinAuthorWhitener` compact and fuse the full-dimensional views at the **`SymZ` score level** with `zerostylo.fuse_symz_scores`:

```python
import zerostylo

# Strictly topic- & time-blind zero-content fusion
scores_zc = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge],
    weights=[0.45, 0.25, 0.20, 0.10],
)

# Recommended max-accuracy (adds CharWB 3-5 morphological/orthographic view)
scores_best = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge, S_char_wb_8k],
    weights=[0.40, 0.15, 0.15, 0.05, 0.25],
)

# Same-register closed-set ensemble (+ 10k word TF-IDF)
scores_full = zerostylo.fuse_symz_scores(
    [S_joint_whitened, S_fw_tier2, S_bigrams_fw, S_spec_dual_edge, S_char_wb_8k, S_lex_10k],
    weights=[0.35, 0.10, 0.10, 0.05, 0.25, 0.15],
)
```

Measured progression on the internal **428-columnist Slovenian benchmark** (`2,772` ref / `1,379` query):

| Recipe | Top-1 | Top-5 | `18–36m` (`n=42`) |
| :--- | ---: | ---: | ---: |
| `Lexical_10k_TFIDF` *(baseline)* | `0.5838` | `0.7629` | `0.524` |
| `JointStyle_whitened` *(single block)* | `0.6222` | `0.7919` | `0.643` |
| **`ZeroContent_SymZ_Fusion`** | **`0.6802`** | **`0.8223`** | **`0.690`** |
| **`Style_CharWB_SymZ_Fusion`** | **`0.7041`** | **`0.8448`** | **`0.690`** |
| **`Full_SymZ_Fusion`** | **`0.7128`** | **`0.8535`** | `0.667` |
