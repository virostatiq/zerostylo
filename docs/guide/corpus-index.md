# Corpus Indexing & Cross-Check

When searching hundreds or tens of thousands of authors, build a compact, pickle-free **`CorpusIndex`** backed by Rust streaming `symz_topk` / `csls_topk` (`vectors.npy` in `float16`, `scaler.npz`, `meta.json`).

## Build, Save, and Reload

```python
import zerostylo

# Build & persist once
index = zerostylo.CorpusIndex.from_texts(
    texts, ids, vocab="en_fw", include_prosody=True, lang_agnostic=True
)
index.save("my_index")

# Reload anytime in milliseconds
index = zerostylo.CorpusIndex.load("my_index")
```

## Workflows

### Workflow A — One-to-Many Search

"Who in the pool wrote this unknown text?"

```python
hits = index.query_text(unknown_text, top_k=10, method="symz")
for h in hits[:3]:
    print(f"{h.id}: score={h.score:.2f} (gap_to_next={h.gap_to_next:.2f})")

print(index.explain(unknown_text, hits[0].id, top_k=10).to_markdown())
```

### Workflow B — Many-to-Many Alias Cross-Check

Find duplicate or alias accounts across a large pool without materializing an `N × N` matrix:

```python
pairs = index.cross_check(top_k=10, min_score=2.0, mutual_only=True)
for p in pairs:
    print(f"{p.id_a} <-> {p.id_b} | SymZ={p.score:.2f} | Conflict C={p.conflict_score:.2f}")
```

### Workflow C — Cross-Register Z-Scoring

Pass `registers=[...]` to normalize each register separately before matching across domains:

```python
xreg_index = zerostylo.CorpusIndex.from_texts(texts, ids, registers=registers)
```

## Practical Rules of Thumb

1. **Concatenate short posts per author** (aim for `>= 300–500` words per indexed profile; 20-word posts are noisy).
2. **Never trust raw cosine alone** — use `SymZ` or `CSLS` to suppress hub documents, and inspect `gap_to_next` over `#2`.
3. **Prioritize Mutual-#1 + low Conflict `C`** — a pair where A's `#1` is B *and* B's `#1` is A with low Conflict `C` is far stronger than a one-sided match.
4. **Treat shortlists as triage, not proof** — especially across strongly different registers or short texts.

See `examples/06_corpus_index_and_crosscheck.py` for a full runnable example.
