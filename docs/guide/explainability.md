# Forensic Explainability

Stylometry should be auditable. `zerostylo.explain` provides deterministic, zero-LLM attribution reports for both document pairs and individual outlier sentences.

![Model-Free Explainability and Sentence Outliers](../assets/explainability_pair_and_outliers.png)

## Pairwise Feature Attribution (`explain_pair`)

Computes exact additive per-feature contributions to similarity or distance, plus the **Conflict Score `C`** (measuring whether features consistently agree across a pair):

```python
import zerostylo

p_names, _ = zerostylo.prosody_feature_names(lang_agnostic=True)
report = zerostylo.explain_pair(
    z[0],
    z[1],
    p_names,
    metric="cosine",
    top_k=10,
    labels=("Doc A", "Doc B"),
)
print(report.to_markdown())
# Or structured dict for APIs / JSON logging:
payload = report.to_dict()
```

You can also call `compute_conflict_score(u, v)` directly, or turn raw feature keys into plain-language labels with `describe_feature(name)`.

## Sentence-Level Outlier Spans (`explain_outliers`)

`extract_sentence_frames` returns per-sentence feature vectors together with **exact Python Unicode character offsets** `(start, end)`, so flagged outliers highlight cleanly in raw source text (including diacritics and emojis):

```python
import zerostylo

frames, spans = zerostylo.extract_sentence_frames(doc_text, lang_agnostic=True)
f_names = zerostylo.prosody_frame_names(lang_agnostic=True)
outliers = zerostylo.explain_outliers(doc_text, frames, spans, f_names, top_k=5)
print(outliers.to_markdown())
```

See `examples/02_explainability_and_outliers.py` for a full English splice & Slovenian Unicode span walkthrough.
