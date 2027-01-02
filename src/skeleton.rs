use ahash::AHashMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

pub const PAD_ID: i16 = 0;
pub const CLS_ID: i16 = 1;
pub const W_ID: i16 = 3;
pub const W_NUM_ID: i16 = 4;
pub const NL_ID: i16 = 5;

pub const LEN_NONE: u8 = 0;
pub const LEN_1_4: u8 = 1;
pub const LEN_5_6: u8 = 2;
pub const LEN_7_9: u8 = 3;
pub const LEN_10P: u8 = 4;

pub const MORPH_NONE: u8 = 0;

#[inline]
pub fn is_sl_alpha(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(
            c,
            'Č' | 'č' | 'Š' | 'š' | 'Ž' | 'ž' | 'Ć' | 'ć' | 'Đ' | 'đ'
        )
}

#[inline]
pub fn sl_to_lower(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        match c {
            'Č' => 'č',
            'Š' => 'š',
            'Ž' => 'ž',
            'Ć' => 'ć',
            'Đ' => 'đ',
            _ => c,
        }
    }
}

#[inline]
fn is_single_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '!' | '?' | ':' | ';' | '(' | ')' | '"' | '\'' | '-' | '–' | '—' | '/'
    )
}

#[inline]
fn len_bin(n: usize) -> u8 {
    if n <= 4 {
        LEN_1_4
    } else if n <= 6 {
        LEN_5_6
    } else if n <= 9 {
        LEN_7_9
    } else {
        LEN_10P
    }
}

use crate::text_norm::normalize_confusables_str;

/// Zero-NLP Slovenian morphological-skeleton tokenizer with confusable/ZWS normalization.
#[pyclass]
pub struct RustSkeletonTokenizer {
    tok_to_id: AHashMap<String, i16>,
    suf4: AHashMap<String, u8>,
    suf3: AHashMap<String, u8>,
    suf2: AHashMap<String, u8>,
    morph_other: u8,
    dot_id: i16,
    normalize_confusables: bool,
}

impl RustSkeletonTokenizer {
    #[inline]
    fn match_suffix(&self, word_low: &str) -> u8 {
        let mut char_starts = [0usize; 5];
        let mut count = 0usize;
        for (bidx, _) in word_low.char_indices() {
            if count < 4 {
                char_starts[count] = bidx;
            } else {
                char_starts[0] = char_starts[1];
                char_starts[1] = char_starts[2];
                char_starts[2] = char_starts[3];
                char_starts[3] = bidx;
            }
            count += 1;
        }
        if count < 4 {
            return MORPH_NONE;
        }
        if count >= 6 {
            if let Some(&sid) = self.suf4.get(&word_low[char_starts[0]..]) {
                return sid;
            }
        }
        if count >= 5 {
            if let Some(&sid) = self.suf3.get(&word_low[char_starts[1]..]) {
                return sid;
            }
        }
        if let Some(&sid) = self.suf2.get(&word_low[char_starts[2]..]) {
            return sid;
        }
        self.morph_other
    }

    pub fn encode_text_vecs(&self, text: &str) -> (Vec<i16>, Vec<u8>, Vec<u8>) {
        let norm = if self.normalize_confusables {
            normalize_confusables_str(text)
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        let text = norm.as_ref();
        let est = text.len() / 5 + 8;
        let mut t_out = Vec::with_capacity(est);
        let mut l_out = Vec::with_capacity(est);
        let mut m_out = Vec::with_capacity(est);
        let mut word_buf = String::with_capacity(64);

        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            let b = bytes[i];
            if b < 128 {
                if b.is_ascii_alphabetic() {
                    word_buf.clear();
                    while i < len {
                        let ch = text[i..].chars().next().unwrap();
                        if is_sl_alpha(ch) {
                            word_buf.push(sl_to_lower(ch));
                            i += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    if let Some(&tid) = self.tok_to_id.get(word_buf.as_str()) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    } else {
                        let clen = word_buf.chars().count();
                        t_out.push(W_ID);
                        l_out.push(len_bin(clen));
                        m_out.push(self.match_suffix(&word_buf));
                    }
                } else if b.is_ascii_digit() {
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    t_out.push(W_NUM_ID);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                } else if b == b'.' {
                    let start = i;
                    while i < len && bytes[i] == b'.' {
                        i += 1;
                    }
                    if i - start >= 2 {
                        t_out.push(self.dot_id);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    } else if let Some(&tid) = self.tok_to_id.get(".") {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    }
                } else if b == b'\n' {
                    while i < len && bytes[i] == b'\n' {
                        i += 1;
                    }
                    t_out.push(NL_ID);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                } else if matches!(
                    b,
                    b',' | b'!' | b'?' | b':' | b';' | b'(' | b')' | b'"' | b'\'' | b'-' | b'/'
                ) {
                    let s = &text[i..i + 1];
                    i += 1;
                    if let Some(&tid) = self.tok_to_id.get(s) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    }
                } else {
                    i += 1;
                }
            } else {
                let ch = text[i..].chars().next().unwrap();
                if is_sl_alpha(ch) {
                    word_buf.clear();
                    while i < len {
                        let c2 = text[i..].chars().next().unwrap();
                        if is_sl_alpha(c2) {
                            word_buf.push(sl_to_lower(c2));
                            i += c2.len_utf8();
                        } else {
                            break;
                        }
                    }
                    if let Some(&tid) = self.tok_to_id.get(word_buf.as_str()) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    } else {
                        let clen = word_buf.chars().count();
                        t_out.push(W_ID);
                        l_out.push(len_bin(clen));
                        m_out.push(self.match_suffix(&word_buf));
                    }
                } else if ch == '¤' {
                    while i < len {
                        let c2 = text[i..].chars().next().unwrap();
                        if c2 == '¤' {
                            i += c2.len_utf8();
                        } else {
                            break;
                        }
                    }
                    t_out.push(NL_ID);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                } else if is_single_punct(ch) {
                    i += ch.len_utf8();
                    let p = if ch == '–' || ch == '—' { "-" } else { "" };
                    let key = if !p.is_empty() {
                        p
                    } else {
                        // unreachable for non-ASCII except en/em dash
                        "-"
                    };
                    if let Some(&tid) = self.tok_to_id.get(key) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    }
                } else {
                    i += ch.len_utf8();
                }
            }
        }
        (t_out, l_out, m_out)
    }

    pub fn encode_chunks_vecs(
        &self,
        text: &str,
        seq_len: usize,
        stride: Option<usize>,
        max_chunks: usize,
        min_tokens: usize,
    ) -> Vec<(Vec<i16>, Vec<u8>, Vec<u8>)> {
        let (t, l, m) = self.encode_text_vecs(text);
        if t.len() < min_tokens {
            return Vec::new();
        }
        let body_len = seq_len - 1;
        let step = stride.unwrap_or(body_len).max(1);
        let n = t.len();
        let mut starts = Vec::new();
        if n <= body_len {
            starts.push(0usize);
        } else {
            let mut s = 0usize;
            while s + min_tokens <= n && starts.len() < max_chunks {
                starts.push(s);
                if s + body_len >= n {
                    break;
                }
                s += step;
            }
        }
        let mut chunks = Vec::with_capacity(starts.len());
        for s in starts {
            let e = (s + body_len).min(n);
            let k = e - s;
            let mut ct = vec![PAD_ID; seq_len];
            let mut cl = vec![LEN_NONE; seq_len];
            let mut cm = vec![MORPH_NONE; seq_len];
            ct[0] = CLS_ID;
            ct[1..1 + k].copy_from_slice(&t[s..e]);
            cl[1..1 + k].copy_from_slice(&l[s..e]);
            cm[1..1 + k].copy_from_slice(&m[s..e]);
            chunks.push((ct, cl, cm));
        }
        chunks
    }
}

#[pymethods]
impl RustSkeletonTokenizer {
    #[new]
    #[pyo3(signature = (tok_to_id, suf4, suf3, suf2, morph_other, normalize_confusables=true))]
    fn new(
        tok_to_id: std::collections::HashMap<String, i16>,
        suf4: std::collections::HashMap<String, u8>,
        suf3: std::collections::HashMap<String, u8>,
        suf2: std::collections::HashMap<String, u8>,
        morph_other: u8,
        normalize_confusables: bool,
    ) -> Self {
        let tmap: AHashMap<String, i16> = tok_to_id.into_iter().collect();
        let dot_id = *tmap.get(".").unwrap_or(&W_ID);
        Self {
            tok_to_id: tmap,
            suf4: suf4.into_iter().collect(),
            suf3: suf3.into_iter().collect(),
            suf2: suf2.into_iter().collect(),
            morph_other,
            dot_id,
            normalize_confusables,
        }
    }

    fn encode_text<'py>(
        &self,
        py: Python<'py>,
        text: &str,
    ) -> (
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
    ) {
        let (t, l, m) = py.allow_threads(|| self.encode_text_vecs(text));
        (
            t.into_pyarray(py),
            l.into_pyarray(py),
            m.into_pyarray(py),
        )
    }

    #[pyo3(signature = (text, seq_len=512, stride=None, max_chunks=16, min_tokens=64))]
    fn encode_chunks<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        seq_len: usize,
        stride: Option<usize>,
        max_chunks: usize,
        min_tokens: usize,
    ) -> Vec<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let chunks = py.allow_threads(|| {
            self.encode_chunks_vecs(text, seq_len, stride, max_chunks, min_tokens)
        });
        chunks
            .into_iter()
            .map(|(ct, cl, cm)| (ct.into_pyarray(py), cl.into_pyarray(py), cm.into_pyarray(py)))
            .collect()
    }

    #[pyo3(signature = (texts, seq_len=1024, max_chunks=8, min_tokens=64))]
    fn encode_batch_chunks<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        seq_len: usize,
        max_chunks: usize,
        min_tokens: usize,
    ) -> Vec<
        Option<(
            Bound<'py, PyArray2<i16>>,
            Bound<'py, PyArray2<u8>>,
            Bound<'py, PyArray2<u8>>,
        )>,
    > {
        let results: Vec<Option<(usize, Vec<i16>, Vec<u8>, Vec<u8>)>> = py.allow_threads(|| {
            texts
                .par_iter()
                .map(|txt| {
                    let mut chunks =
                        self.encode_chunks_vecs(txt, seq_len, None, max_chunks, min_tokens);
                    if chunks.is_empty() && min_tokens > 16 {
                        chunks = self.encode_chunks_vecs(txt, seq_len, None, max_chunks, 16);
                    }
                    if chunks.is_empty() && min_tokens > 1 {
                        chunks = self.encode_chunks_vecs(txt, seq_len, None, 1, 1);
                    }
                    if chunks.is_empty() {
                        return None;
                    }
                    let n = chunks.len();
                    let mut ft = Vec::with_capacity(n * seq_len);
                    let mut fl = Vec::with_capacity(n * seq_len);
                    let mut fm = Vec::with_capacity(n * seq_len);
                    for (ct, cl, cm) in chunks {
                        ft.extend(ct);
                        fl.extend(cl);
                        fm.extend(cm);
                    }
                    Some((n, ft, fl, fm))
                })
                .collect()
        });

        results
            .into_iter()
            .map(|opt| {
                opt.map(|(n, ft, fl, fm)| {
                    let at = PyArray1::from_vec(py, ft).reshape([n, seq_len]).unwrap();
                    let al = PyArray1::from_vec(py, fl).reshape([n, seq_len]).unwrap();
                    let am = PyArray1::from_vec(py, fm).reshape([n, seq_len]).unwrap();
                    (at, al, am)
                })
            })
            .collect()
    }

    #[pyo3(signature = (texts, seq_len=1024, max_chunks=20, min_tokens=256, sep_id=5))]
    fn pack_short_batch<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        seq_len: usize,
        max_chunks: usize,
        min_tokens: usize,
        sep_id: i16,
    ) -> Option<(
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray2<u8>>,
        Bound<'py, PyArray2<u8>>,
    )> {
        let (n_rows, flat_t, flat_l, flat_m) = py.allow_threads(|| {
            let body_len = seq_len - 1;
            let mut buf_t: Vec<i16> = Vec::with_capacity(seq_len);
            let mut buf_l: Vec<u8> = Vec::with_capacity(seq_len);
            let mut buf_m: Vec<u8> = Vec::with_capacity(seq_len);
            let mut out_t: Vec<u16> = Vec::new();
            let mut out_l: Vec<u8> = Vec::new();
            let mut out_m: Vec<u8> = Vec::new();
            let mut n_rows = 0usize;

            let emit = |buf_t: &mut Vec<i16>,
                        buf_l: &mut Vec<u8>,
                        buf_m: &mut Vec<u8>,
                        out_t: &mut Vec<u16>,
                        out_l: &mut Vec<u8>,
                        out_m: &mut Vec<u8>,
                        n_rows: &mut usize| {
                if buf_t.len() < min_tokens {
                    buf_t.clear();
                    buf_l.clear();
                    buf_m.clear();
                    return;
                }
                let k = buf_t.len().min(body_len);
                let base = out_t.len();
                out_t.resize(base + seq_len, PAD_ID as u16);
                out_l.resize(base + seq_len, LEN_NONE);
                out_m.resize(base + seq_len, MORPH_NONE);
                out_t[base] = CLS_ID as u16;
                for j in 0..k {
                    out_t[base + 1 + j] = buf_t[j] as u16;
                    out_l[base + 1 + j] = buf_l[j];
                    out_m[base + 1 + j] = buf_m[j];
                }
                *n_rows += 1;
                buf_t.clear();
                buf_l.clear();
                buf_m.clear();
            };

            for txt in &texts {
                let (t, l, m) = self.encode_text_vecs(txt);
                if t.len() < 12 {
                    continue;
                }
                if t.len() >= body_len {
                    emit(
                        &mut buf_t,
                        &mut buf_l,
                        &mut buf_m,
                        &mut out_t,
                        &mut out_l,
                        &mut out_m,
                        &mut n_rows,
                    );
                    for (ct, cl, cm) in
                        self.encode_chunks_vecs(txt, seq_len, None, max_chunks, min_tokens)
                    {
                        out_t.extend(ct.into_iter().map(|v| v as u16));
                        out_l.extend(cl);
                        out_m.extend(cm);
                        n_rows += 1;
                    }
                    continue;
                }
                if !buf_t.is_empty() && buf_t.len() + 1 + t.len() > body_len {
                    emit(
                        &mut buf_t,
                        &mut buf_l,
                        &mut buf_m,
                        &mut out_t,
                        &mut out_l,
                        &mut out_m,
                        &mut n_rows,
                    );
                }
                if !buf_t.is_empty() {
                    buf_t.push(sep_id);
                    buf_l.push(LEN_NONE);
                    buf_m.push(MORPH_NONE);
                }
                buf_t.extend(t);
                buf_l.extend(l);
                buf_m.extend(m);
            }
            emit(
                &mut buf_t,
                &mut buf_l,
                &mut buf_m,
                &mut out_t,
                &mut out_l,
                &mut out_m,
                &mut n_rows,
            );
            (n_rows, out_t, out_l, out_m)
        });

        if n_rows == 0 {
            return None;
        }
        let at = PyArray1::from_vec(py, flat_t).reshape([n_rows, seq_len]).unwrap();
        let al = PyArray1::from_vec(py, flat_l).reshape([n_rows, seq_len]).unwrap();
        let am = PyArray1::from_vec(py, flat_m).reshape([n_rows, seq_len]).unwrap();
        Some((at, al, am))
    }
}
