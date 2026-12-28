use ahash::{AHashMap, AHashSet};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Count fixed-vocabulary character or word n-grams in parallel (`mode`: `"char"` or `"word"`).
///
/// Returns `float32[N, V]` where `V = max(vocab.values()) + 1`.
#[pyfunction]
#[pyo3(signature = (texts, vocab, ngram_min=3, ngram_max=5, mode="char"))]
pub fn extract_fixed_vocab_counts<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    vocab: std::collections::HashMap<String, usize>,
    ngram_min: usize,
    ngram_max: usize,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let v_dim = vocab.values().copied().max().map(|m| m + 1).unwrap_or(0);
    let vmap: AHashMap<String, usize> = vocab.into_iter().collect();
    let is_char = match mode {
        "char" => true,
        "word" => false,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mode must be 'char' or 'word'",
            ))
        }
    };
    let n_docs = texts.len();

    let flat: Vec<f32> = py.allow_threads(|| {
        let rows: Vec<Vec<f32>> = texts
            .par_iter()
            .map(|text| {
                let mut row = vec![0.0f32; v_dim];
                if v_dim == 0 || text.is_empty() {
                    return row;
                }
                if is_char {
                    let lower = text.to_lowercase();
                    let char_bytes: Vec<usize> = lower
                        .char_indices()
                        .map(|(idx, _)| idx)
                        .chain(std::iter::once(lower.len()))
                        .collect();
                    let n_ch = char_bytes.len().saturating_sub(1);
                    for n in ngram_min..=ngram_max {
                        if n == 0 || n_ch < n {
                            continue;
                        }
                        for i in 0..=(n_ch - n) {
                            let gram = &lower[char_bytes[i]..char_bytes[i + n]];
                            if let Some(&col) = vmap.get(gram) {
                                row[col] += 1.0;
                            }
                        }
                    }
                } else {
                    let lower = text.to_lowercase();
                    let tokens: Vec<&str> = lower.split_whitespace().collect();
                    let n_tok = tokens.len();
                    let mut buf = String::with_capacity(64);
                    for n in ngram_min..=ngram_max {
                        if n == 0 || n_tok < n {
                            continue;
                        }
                        for i in 0..=(n_tok - n) {
                            if n == 1 {
                                if let Some(&col) = vmap.get(tokens[i]) {
                                    row[col] += 1.0;
                                }
                            } else {
                                buf.clear();
                                for j in 0..n {
                                    if j > 0 {
                                        buf.push(' ');
                                    }
                                    buf.push_str(tokens[i + j]);
                                }
                                if let Some(&col) = vmap.get(buf.as_str()) {
                                    row[col] += 1.0;
                                }
                            }
                        }
                    }
                }
                row
            })
            .collect();

        let mut out = Vec::with_capacity(n_docs * v_dim);
        for r in rows {
            out.extend(r);
        }
        out
    });

    Ok(PyArray1::from_vec(py, flat)
        .reshape([n_docs, v_dim])
        .unwrap())
}

const MASK_TOKEN: &str = "<MASK>";

fn tokenize_paragraphs_fw(
    text: &str,
    fw_set: &AHashSet<String>,
    split_single_newline: bool,
) -> Vec<Vec<Option<String>>> {
    let mut paragraphs = Vec::new();
    let mut cur: Vec<Option<String>> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !cur.is_empty() {
                paragraphs.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let mut word = String::new();
        for ch in trimmed.chars() {
            if ch.is_alphabetic() {
                for lc in ch.to_lowercase() {
                    word.push(lc);
                }
            } else if !word.is_empty() {
                if fw_set.contains(word.as_str()) {
                    cur.push(Some(word.clone()));
                } else {
                    cur.push(None);
                }
                word.clear();
            }
        }
        if !word.is_empty() {
            if fw_set.contains(word.as_str()) {
                cur.push(Some(word));
            } else {
                cur.push(None);
            }
        }
        if split_single_newline && !cur.is_empty() {
            paragraphs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        paragraphs.push(cur);
    }
    paragraphs
}

fn collect_fw_masked_bigrams(
    text: &str,
    fw_set: &AHashSet<String>,
    split_single_newline: bool,
) -> Vec<String> {
    let paras = tokenize_paragraphs_fw(text, fw_set, split_single_newline);
    let mut out = Vec::new();
    for para in paras {
        if para.len() < 2 {
            continue;
        }
        for pair in para.windows(2) {
            if pair[0].is_none() && pair[1].is_none() {
                continue; // Drop <MASK> -> <MASK>
            }
            let a = pair[0].as_deref().unwrap_or(MASK_TOKEN);
            let b = pair[1].as_deref().unwrap_or(MASK_TOKEN);
            let mut bg = String::with_capacity(a.len() + 1 + b.len());
            bg.push_str(a);
            bg.push(' ');
            bg.push_str(b);
            out.push(bg);
        }
    }
    out
}

/// Fit function-word-anchored masked bigram vocabulary (`FW→FW`, `FW→<MASK>`, `<MASK>→FW`)
/// strictly on reference documents, dropping `<MASK>→<MASK>` transitions and resetting at
/// paragraph boundaries.
///
/// Returns `(vocab: list[str], idf: float32[V])`.
#[pyfunction]
#[pyo3(signature = (texts, fw_vocab, min_df=5, max_features=None, split_single_newline=false))]
pub fn fit_fw_masked_bigrams<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    fw_vocab: Vec<String>,
    min_df: usize,
    max_features: Option<usize>,
    split_single_newline: bool,
) -> PyResult<(Vec<String>, Bound<'py, PyArray1<f32>>)> {
    let n_docs = texts.len();
    let fw_set: AHashSet<String> = fw_vocab
        .into_iter()
        .map(|w| w.trim().to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();

    let per_doc_unique: Vec<AHashSet<String>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                collect_fw_masked_bigrams(t, &fw_set, split_single_newline)
                    .into_iter()
                    .collect()
            })
            .collect()
    });

    let mut df_map: AHashMap<String, usize> = AHashMap::new();
    for doc_set in per_doc_unique {
        for bg in doc_set {
            *df_map.entry(bg).or_insert(0) += 1;
        }
    }

    let mut kept: Vec<(String, usize)> = df_map
        .into_iter()
        .filter(|(_, df)| *df >= min_df)
        .collect();
    kept.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if let Some(limit) = max_features {
        kept.truncate(limit);
    }

    let mut vocab = Vec::with_capacity(kept.len());
    let mut idf = Vec::with_capacity(kept.len());
    let n_f = 1.0 + n_docs as f64;
    for (bg, df) in kept {
        vocab.push(bg);
        idf.push(((n_f / (1.0 + df as f64)).ln() + 1.0) as f32);
    }

    Ok((vocab, PyArray1::from_vec(py, idf)))
}

/// Transform documents into function-word-anchored masked bigram vectors (`float32[N, V]`).
///
/// Relative frequency is computed against all kept (non-`<MASK>→<MASK>`) bigrams in the document.
#[pyfunction]
#[pyo3(signature = (texts, fw_vocab, bigram_vocab, idf=None, sqrt_tf=true, l2_norm=true, split_single_newline=false))]
pub fn transform_fw_masked_bigrams_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    fw_vocab: Vec<String>,
    bigram_vocab: Vec<String>,
    idf: Option<PyReadonlyArray1<'py, f32>>,
    sqrt_tf: bool,
    l2_norm: bool,
    split_single_newline: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let v_dim = bigram_vocab.len();
    let idf_vec: Option<Vec<f32>> = match idf {
        Some(arr) => {
            let sl = arr.as_slice()?;
            if sl.len() != v_dim {
                return Err(PyValueError::new_err(format!(
                    "idf length ({}) must match bigram_vocab length ({v_dim})",
                    sl.len()
                )));
            }
            Some(sl.to_vec())
        }
        None => None,
    };

    let fw_set: AHashSet<String> = fw_vocab
        .into_iter()
        .map(|w| w.trim().to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    let bg_map: AHashMap<String, usize> = bigram_vocab
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let n_docs = texts.len();

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|text| {
                let mut row = vec![0.0f32; v_dim];
                if v_dim == 0 || text.is_empty() {
                    return row;
                }
                let bigrams = collect_fw_masked_bigrams(text, &fw_set, split_single_newline);
                let total_kept = bigrams.len();
                if total_kept == 0 {
                    return row;
                }
                for bg in bigrams {
                    if let Some(&col) = bg_map.get(bg.as_str()) {
                        row[col] += 1.0;
                    }
                }
                let inv_tot = 1.0f32 / (total_kept as f32);
                let mut norm_sq = 0.0f64;
                for j in 0..v_dim {
                    let mut val = row[j] * inv_tot;
                    if val > 0.0 {
                        if sqrt_tf {
                            val = val.sqrt();
                        }
                        if let Some(ref w) = idf_vec {
                            val *= w[j];
                        }
                    }
                    row[j] = val;
                    norm_sq += (val as f64) * (val as f64);
                }
                if l2_norm && norm_sq > 1e-24 {
                    let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
                    for val in &mut row {
                        *val *= inv_norm;
                    }
                }
                row
            })
            .collect()
    });

    let arr = PyArray2::zeros(py, [n_docs, v_dim], false);
    unsafe {
        let sl = arr.as_slice_mut()?;
        for (i, r) in rows.iter().enumerate() {
            sl[i * v_dim..(i + 1) * v_dim].copy_from_slice(r);
        }
    }
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fw_masked_bigrams_drops_mask_mask_and_resets_para() {
        let fw: AHashSet<String> = ["the", "of", "in"].into_iter().map(String::from).collect();
        let text = "Quick brown fox in the forest.\n\nOf mice and men.";
        let bgs = collect_fw_masked_bigrams(text, &fw, false);
        assert!(!bgs.iter().any(|b| b == "<MASK> <MASK>"));
        assert!(bgs.contains(&"<MASK> in".to_string()));
        assert!(bgs.contains(&"in the".to_string()));
        assert!(bgs.contains(&"the <MASK>".to_string()));
        assert!(bgs.contains(&"of <MASK>".to_string()));
        // Paragraph boundary should prevent "<MASK> of"
        assert!(!bgs.contains(&"<MASK> of".to_string()));
    }
}
