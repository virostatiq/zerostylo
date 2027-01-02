use ahash::AHashMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

pub const W_ID: i16 = 3;
pub const NL_ID: i16 = 5;
pub const W_CAPS_ID: i16 = 7;
pub const W_LC_START_ID: i16 = 8;
pub const I_LOWER_ID: i16 = 9;
pub const NUM_1_ID: i16 = 10;
pub const NUM_SM_ID: i16 = 11;
pub const NUM_TEEN_ID: i16 = 12;
pub const NUM_TENS_ID: i16 = 13;
pub const NUM_BIG_ID: i16 = 14;
pub const ORD_DIG_ID: i16 = 15;
pub const ELLIPSIS_ID: i16 = 16;
pub const DASH_LONG_ID: i16 = 17;

pub const LEN_NONE: u8 = 0;
pub const LEN_1_4: u8 = 1;
pub const LEN_5_6: u8 = 2;
pub const LEN_7_9: u8 = 3;
pub const LEN_10P: u8 = 4;

pub const MORPH_NONE: u8 = 0;

#[inline]
fn len_bin_en(n: usize) -> u8 {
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

#[inline]
fn bucket_number(s: &str) -> i16 {
    if s.contains('.') || s.contains(',') || s.ends_with('%') {
        return NUM_BIG_ID;
    }
    match s.parse::<u64>() {
        Ok(1) => NUM_1_ID,
        Ok(2..=10) => NUM_SM_ID,
        Ok(11..=19) => NUM_TEEN_ID,
        Ok(20..=99) => NUM_TENS_ID,
        _ => NUM_BIG_ID,
    }
}

#[inline]
fn is_single_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '!' | '?' | ':' | ';' | '(' | ')' | '"' | '\'' | '-' | '/'
    )
}

#[inline]
fn is_sent_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '\n')
}

#[inline]
fn char_hash_word_en(word_low: &str, n_buckets: usize) -> [i16; 4] {
    let base = match word_low.split_once('\'') {
        Some((h, _)) => h,
        None => word_low,
    };
    let bb = base.as_bytes();
    if bb.is_empty() || n_buckets <= 1 {
        return [0, 0, 0, 0];
    }
    let m = bb.len();
    let total_len = m + 2;
    let byte_at = |idx: usize| -> u8 {
        if idx == 0 {
            b'^'
        } else if idx == total_len - 1 {
            b'$'
        } else {
            bb[idx - 1]
        }
    };
    let idxs = [0usize, m / 3, (2 * m) / 3, m - 1];
    let mod_u = (n_buckets - 1) as u32;
    let mut out = [0i16; 4];
    for (j, &pos) in idxs.iter().enumerate() {
        let mut h: u32 = 2166136261;
        for b in [48u8 + (j as u8), byte_at(pos), byte_at(pos + 1), byte_at(pos + 2)] {
            h = (h ^ (b as u32)).wrapping_mul(16777619);
        }
        let bucket = (1u32 + (h % mod_u)) as i16;
        out[j] = if (h >> 31) == 0 { bucket } else { -bucket };
    }
    out
}

use crate::text_norm::normalize_confusables_str;

/// Zero-NLP English morphological-skeleton tokenizer with optional char-hash stream.
#[pyclass]
pub struct RustEnglishSkeletonTokenizer {
    tok_to_id: AHashMap<String, i16>,
    suf4: AHashMap<String, u8>,
    suf3: AHashMap<String, u8>,
    suf2: AHashMap<String, u8>,
    morph_other: u8,
    normalize_confusables: bool,
}

impl RustEnglishSkeletonTokenizer {
    #[inline]
    fn match_suffix(&self, word_low: &str) -> u8 {
        let base = match word_low.split_once('\'') {
            Some((h, _)) => h,
            None => word_low,
        };
        let n = base.len();
        if n < 4 {
            return MORPH_NONE;
        }
        if n >= 6 {
            if let Some(&sid) = self.suf4.get(&base[n - 4..]) {
                return sid;
            }
        }
        if n >= 5 {
            if let Some(&sid) = self.suf3.get(&base[n - 3..]) {
                return sid;
            }
        }
        if let Some(&sid) = self.suf2.get(&base[n - 2..]) {
            return sid;
        }
        self.morph_other
    }

    fn encode_vecs(&self, text: &str) -> (Vec<i16>, Vec<u8>, Vec<u8>) {
        let norm = if self.normalize_confusables {
            normalize_confusables_str(text)
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        let text = norm.as_ref();
        let est = text.len() / 4 + 8;
        let mut t_out = Vec::with_capacity(est);
        let mut l_out = Vec::with_capacity(est);
        let mut m_out = Vec::with_capacity(est);

        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0;
        let mut at_sent_start = true;

        while i < n {
            let bi = b[i];

            // 1. Digits: ordinal (1st, 2nd, 3rd, 4th) or number bucket
            if bi.is_ascii_digit() {
                let start = i;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
                // Check ordinal suffix (st/nd/rd/th) with word boundary
                if i + 2 <= n {
                    let sfx = &b[i..i + 2];
                    let is_ord = sfx.eq_ignore_ascii_case(b"st")
                        || sfx.eq_ignore_ascii_case(b"nd")
                        || sfx.eq_ignore_ascii_case(b"rd")
                        || sfx.eq_ignore_ascii_case(b"th");
                    if is_ord {
                        let after_ok = i + 2 == n
                            || !(b[i + 2].is_ascii_alphanumeric() || b[i + 2] == b'_');
                        if after_ok {
                            t_out.push(ORD_DIG_ID);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                            i += 2;
                            at_sent_start = false;
                            continue;
                        }
                    }
                }
                // Otherwise allow optional (.|,)digits* repeats and trailing %
                while i + 1 < n && (b[i] == b'.' || b[i] == b',') && b[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < n && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < n && b[i] == b'%' {
                    i += 1;
                }
                t_out.push(bucket_number(&text[start..i]));
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = false;
                continue;
            }

            // 2. ASCII word with optional single apostrophe segment
            if bi.is_ascii_alphabetic() {
                let start = i;
                while i < n && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if i + 1 < n && b[i] == b'\'' && b[i + 1].is_ascii_alphabetic() {
                    i += 1;
                    while i < n && b[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                }
                let word = &text[start..i];
                if word == "i" {
                    t_out.push(I_LOWER_ID);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                } else {
                    let wl = word.to_ascii_lowercase();
                    if let Some(&tid) = self.tok_to_id.get(&wl) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                    } else if let Some((head, tail)) = wl.split_once('\'') {
                        if let Some(&head_tid) = self.tok_to_id.get(head) {
                            t_out.push(head_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                        } else {
                            let orig_head = word.split_once('\'').unwrap().0;
                            let is_caps = orig_head.len() >= 2
                                && orig_head.bytes().all(|c| !c.is_ascii_lowercase());
                            let tid = if is_caps {
                                W_CAPS_ID
                            } else if at_sent_start && (b[start].is_ascii_lowercase()) {
                                W_LC_START_ID
                            } else {
                                W_ID
                            };
                            t_out.push(tid);
                            l_out.push(len_bin_en(head.len()));
                            m_out.push(self.match_suffix(head));
                        }
                        if let Some(&apos_tid) = self.tok_to_id.get("'") {
                            t_out.push(apos_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                        }
                        if let Some(&tail_tid) = self.tok_to_id.get(tail) {
                            t_out.push(tail_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                        }
                    } else {
                        let is_caps = word.len() >= 2
                            && word.bytes().all(|c| !c.is_ascii_lowercase());
                        let tid = if is_caps {
                            W_CAPS_ID
                        } else if at_sent_start && b[start].is_ascii_lowercase() {
                            W_LC_START_ID
                        } else {
                            W_ID
                        };
                        t_out.push(tid);
                        l_out.push(len_bin_en(wl.len()));
                        m_out.push(self.match_suffix(&wl));
                    }
                }
                at_sent_start = false;
                continue;
            }

            // 3. Ellipsis (..+)
            if bi == b'.' && i + 1 < n && b[i + 1] == b'.' {
                while i < n && b[i] == b'.' {
                    i += 1;
                }
                t_out.push(ELLIPSIS_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = true;
                continue;
            }

            // 4. Long ASCII dash (--+)
            if bi == b'-' && i + 1 < n && b[i + 1] == b'-' {
                while i < n && b[i] == b'-' {
                    i += 1;
                }
                t_out.push(DASH_LONG_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = false;
                continue;
            }

            // 5. Newlines
            if bi == b'\n' {
                while i < n && b[i] == b'\n' {
                    i += 1;
                }
                t_out.push(NL_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = true;
                continue;
            }

            // 6. Unicode chars (en-dash, em-dash, ¤) or single ASCII punctuation
            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '–' || ch == '—' {
                t_out.push(DASH_LONG_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = false;
                i += clen;
                continue;
            }
            if ch == '¤' {
                i += clen;
                while i < n && text[i..].starts_with('¤') {
                    i += '¤'.len_utf8();
                }
                t_out.push(NL_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                at_sent_start = true;
                continue;
            }
            if is_single_punct(ch) {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&tid) = self.tok_to_id.get(s) {
                    t_out.push(tid);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                }
                at_sent_start = is_sent_end(ch);
            }
            i += clen;
        }

        (t_out, l_out, m_out)
    }
    fn encode_vecs_with_char_hash(
        &self,
        text: &str,
        n_buckets: usize,
    ) -> (Vec<i16>, Vec<u8>, Vec<u8>, Vec<i16>) {
        let norm = if self.normalize_confusables {
            normalize_confusables_str(text)
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        let text = norm.as_ref();
        let est = text.len() / 4 + 8;
        let mut t_out = Vec::with_capacity(est);
        let mut l_out = Vec::with_capacity(est);
        let mut m_out = Vec::with_capacity(est);
        let mut c_out = Vec::with_capacity(est * 4);
        let zero_ch = [0i16; 4];

        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0;
        let mut at_sent_start = true;

        while i < n {
            let bi = b[i];

            if bi.is_ascii_digit() {
                let start = i;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 2 <= n {
                    let sfx = &b[i..i + 2];
                    let is_ord = sfx.eq_ignore_ascii_case(b"st")
                        || sfx.eq_ignore_ascii_case(b"nd")
                        || sfx.eq_ignore_ascii_case(b"rd")
                        || sfx.eq_ignore_ascii_case(b"th");
                    if is_ord {
                        let after_ok = i + 2 == n
                            || !(b[i + 2].is_ascii_alphanumeric() || b[i + 2] == b'_');
                        if after_ok {
                            t_out.push(ORD_DIG_ID);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                            c_out.extend_from_slice(&zero_ch);
                            i += 2;
                            at_sent_start = false;
                            continue;
                        }
                    }
                }
                while i + 1 < n && (b[i] == b'.' || b[i] == b',') && b[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < n && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < n && b[i] == b'%' {
                    i += 1;
                }
                t_out.push(bucket_number(&text[start..i]));
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = false;
                continue;
            }

            if bi.is_ascii_alphabetic() {
                let start = i;
                while i < n && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if i + 1 < n && b[i] == b'\'' && b[i + 1].is_ascii_alphabetic() {
                    i += 1;
                    while i < n && b[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                }
                let word = &text[start..i];
                if word == "i" {
                    t_out.push(I_LOWER_ID);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                    c_out.extend_from_slice(&zero_ch);
                } else {
                    let wl = word.to_ascii_lowercase();
                    if let Some(&tid) = self.tok_to_id.get(&wl) {
                        t_out.push(tid);
                        l_out.push(LEN_NONE);
                        m_out.push(MORPH_NONE);
                        c_out.extend_from_slice(&zero_ch);
                    } else if let Some((head, tail)) = wl.split_once('\'') {
                        if let Some(&head_tid) = self.tok_to_id.get(head) {
                            t_out.push(head_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                            c_out.extend_from_slice(&zero_ch);
                        } else {
                            let orig_head = word.split_once('\'').unwrap().0;
                            let is_caps = orig_head.len() >= 2
                                && orig_head.bytes().all(|c| !c.is_ascii_lowercase());
                            let tid = if is_caps {
                                W_CAPS_ID
                            } else if at_sent_start && (b[start].is_ascii_lowercase()) {
                                W_LC_START_ID
                            } else {
                                W_ID
                            };
                            t_out.push(tid);
                            l_out.push(len_bin_en(head.len()));
                            m_out.push(self.match_suffix(head));
                            let ch_h = char_hash_word_en(head, n_buckets);
                            c_out.extend_from_slice(&ch_h);
                        }
                        if let Some(&apos_tid) = self.tok_to_id.get("'") {
                            t_out.push(apos_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                            c_out.extend_from_slice(&zero_ch);
                        }
                        if let Some(&tail_tid) = self.tok_to_id.get(tail) {
                            t_out.push(tail_tid);
                            l_out.push(LEN_NONE);
                            m_out.push(MORPH_NONE);
                            c_out.extend_from_slice(&zero_ch);
                        }
                    } else {
                        let is_caps = word.len() >= 2
                            && word.bytes().all(|c| !c.is_ascii_lowercase());
                        let tid = if is_caps {
                            W_CAPS_ID
                        } else if at_sent_start && b[start].is_ascii_lowercase() {
                            W_LC_START_ID
                        } else {
                            W_ID
                        };
                        t_out.push(tid);
                        l_out.push(len_bin_en(wl.len()));
                        m_out.push(self.match_suffix(&wl));
                        let ch_h = char_hash_word_en(&wl, n_buckets);
                        c_out.extend_from_slice(&ch_h);
                    }
                }
                at_sent_start = false;
                continue;
            }

            if bi == b'.' && i + 1 < n && b[i + 1] == b'.' {
                while i < n && b[i] == b'.' {
                    i += 1;
                }
                t_out.push(ELLIPSIS_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = true;
                continue;
            }

            if bi == b'-' && i + 1 < n && b[i + 1] == b'-' {
                while i < n && b[i] == b'-' {
                    i += 1;
                }
                t_out.push(DASH_LONG_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = false;
                continue;
            }

            if bi == b'\n' {
                while i < n && b[i] == b'\n' {
                    i += 1;
                }
                t_out.push(NL_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = true;
                continue;
            }

            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '–' || ch == '—' {
                t_out.push(DASH_LONG_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = false;
                i += clen;
                continue;
            }
            if ch == '¤' {
                i += clen;
                while i < n && text[i..].starts_with('¤') {
                    i += '¤'.len_utf8();
                }
                t_out.push(NL_ID);
                l_out.push(LEN_NONE);
                m_out.push(MORPH_NONE);
                c_out.extend_from_slice(&zero_ch);
                at_sent_start = true;
                continue;
            }
            if is_single_punct(ch) {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&tid) = self.tok_to_id.get(s) {
                    t_out.push(tid);
                    l_out.push(LEN_NONE);
                    m_out.push(MORPH_NONE);
                    c_out.extend_from_slice(&zero_ch);
                }
                at_sent_start = is_sent_end(ch);
            }
            i += clen;
        }

        (t_out, l_out, m_out, c_out)
    }
}

#[pymethods]
impl RustEnglishSkeletonTokenizer {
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
        Self {
            tok_to_id: tok_to_id.into_iter().collect(),
            suf4: suf4.into_iter().collect(),
            suf3: suf3.into_iter().collect(),
            suf2: suf2.into_iter().collect(),
            morph_other,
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
        let (t, l, m) = self.encode_vecs(text);
        (t.into_pyarray(py), l.into_pyarray(py), m.into_pyarray(py))
    }

    fn encode_batch<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
    ) -> Vec<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let res: Vec<(Vec<i16>, Vec<u8>, Vec<u8>)> = py.allow_threads(|| {
            texts.par_iter().map(|t| self.encode_vecs(t)).collect()
        });
        res.into_iter()
            .map(|(t, l, m)| (t.into_pyarray(py), l.into_pyarray(py), m.into_pyarray(py)))
            .collect()
    }

    #[pyo3(signature = (text, n_buckets=2048))]
    fn encode_text_with_char_hash<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        n_buckets: usize,
    ) -> (
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray2<i16>>,
    ) {
        let (t, l, m, c) = self.encode_vecs_with_char_hash(text, n_buckets);
        let n = t.len();
        let ac = PyArray1::from_vec(py, c).reshape([n, 4]).unwrap();
        (t.into_pyarray(py), l.into_pyarray(py), m.into_pyarray(py), ac)
    }

    #[pyo3(signature = (texts, n_buckets=2048))]
    fn encode_batch_with_char_hash<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        n_buckets: usize,
    ) -> Vec<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray2<i16>>,
    )> {
        let res: Vec<(Vec<i16>, Vec<u8>, Vec<u8>, Vec<i16>)> = py.allow_threads(|| {
            texts
                .par_iter()
                .map(|t| self.encode_vecs_with_char_hash(t, n_buckets))
                .collect()
        });
        res.into_iter()
            .map(|(t, l, m, c)| {
                let n = t.len();
                let ac = PyArray1::from_vec(py, c).reshape([n, 4]).unwrap();
                (t.into_pyarray(py), l.into_pyarray(py), m.into_pyarray(py), ac)
            })
            .collect()
    }
}
