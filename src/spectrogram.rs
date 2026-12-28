use ahash::AHashMap;
use numpy::{PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::f64::consts::PI;

const FINE_BINS: usize = 16;
const PRIOR_SIN: f64 = 2.0 / PI;
const LOG_LEN_MID: f64 = 2.4849066497880004; // ln(12.0)

pub const POLAR_RIGIDITY_SCALAR_NAMES: [&str; 3] = [
    "r_weighted_mean",
    "r_unweighted_mean",
    "r_std",
];

// Indices into STRUCTURAL_FEATURES (0..23)
const I_PUNCT_DOT: usize = 0;
const I_PUNCT_ELLIPSIS: usize = 1;
const I_PUNCT_COMMA: usize = 2;
const I_PUNCT_EXCL: usize = 3;
const I_PUNCT_EXCL_MULTI: usize = 4;
const I_PUNCT_QUEST: usize = 5;
const I_PUNCT_QUEST_MULTI: usize = 6;
const I_PUNCT_INTERROBANG: usize = 7;
const I_PUNCT_COLON: usize = 8;
const I_PUNCT_SEMICOLON: usize = 9;
const I_PUNCT_DASH: usize = 10;
const I_PUNCT_LPAREN: usize = 11;
const I_PUNCT_RPAREN: usize = 12;
const I_PUNCT_QUOTE: usize = 13;
const I_TWEET_NL: usize = 14;
const I_TWEET_NL_MULTI: usize = 15;
const I_TOK_ALLCAPS: usize = 16;
const I_TOK_INITCAP: usize = 17;
const I_TOK_DIGIT: usize = 18;
const I_TOK_EMOJI: usize = 19;
const I_WLEN_SHORT: usize = 20;
const I_WLEN_MED: usize = 21;
const I_WLEN_LONG: usize = 22;
const N_STRUCT: usize = 23;
const N_PUNCT: usize = 20;

pub const STRUCTURAL_FEATURE_NAMES: [&str; N_STRUCT] = [
    "PUNCT_DOT",
    "PUNCT_ELLIPSIS",
    "PUNCT_COMMA",
    "PUNCT_EXCL",
    "PUNCT_EXCL_MULTI",
    "PUNCT_QUEST",
    "PUNCT_QUEST_MULTI",
    "PUNCT_INTERROBANG",
    "PUNCT_COLON",
    "PUNCT_SEMICOLON",
    "PUNCT_DASH",
    "PUNCT_LPAREN",
    "PUNCT_RPAREN",
    "PUNCT_QUOTE",
    "TWEET_NL",
    "TWEET_NL_MULTI",
    "TOK_ALLCAPS",
    "TOK_INITCAP",
    "TOK_DIGIT",
    "TOK_EMOJI",
    "WLEN_SHORT",
    "WLEN_MED",
    "WLEN_LONG",
];

/// Return the 23 ordered structural feature names leading every spectrogram matrix.
#[pyfunction]
pub fn spectrogram_structural_names() -> Vec<String> {
    STRUCTURAL_FEATURE_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn is_sl_en_alpha(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(c, 'Č' | 'č' | 'Š' | 'š' | 'Ž' | 'ž' | 'Ć' | 'ć' | 'Đ' | 'đ')
}

fn is_emoji_char(c: char) -> bool {
    let u = c as u32;
    (0x1F300..=0x1FAFF).contains(&u) || (0x2600..=0x27BF).contains(&u)
}

fn is_sent_next_char(c: char) -> bool {
    c.is_ascii_uppercase()
        || c.is_ascii_digit()
        || matches!(c, 'Č' | 'Š' | 'Ž' | 'Ć' | 'Đ' | '"' | '„' | '«' | '(')
}

fn split_sentences(chunk: &str, min_chars: usize) -> Vec<String> {
    let chars: Vec<char> = chunk.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], '.' | '!' | '?' | '…') && i + 1 < n && chars[i + 1].is_whitespace() {
            let mut j = i + 1;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            if j < n && is_sent_next_char(chars[j]) {
                let s: String = chars[start..=i].iter().collect();
                let trimmed = s.trim();
                if trimmed.chars().count() >= min_chars {
                    out.push(trimmed.to_string());
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if start < n {
        let s: String = chars[start..].iter().collect();
        let trimmed = s.trim();
        if trimmed.chars().count() >= min_chars {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn split_clauses(sent: &str, min_chars: usize) -> Vec<String> {
    let chars: Vec<char> = sent.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], ',' | ';' | ':') && i + 1 < n && chars[i + 1].is_whitespace() {
            let mut j = i + 1;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            let s: String = chars[start..=i].iter().collect();
            let trimmed = s.trim();
            if trimmed.chars().count() >= min_chars {
                out.push(trimmed.to_string());
            }
            start = j;
            i = j;
            continue;
        }
        if chars[i].is_whitespace() {
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            if j < n && matches!(chars[j], '–' | '—') && j + 1 < n && chars[j + 1].is_whitespace() {
                let mut k = j + 1;
                while k < n && chars[k].is_whitespace() {
                    k += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let trimmed = s.trim();
                if trimmed.chars().count() >= min_chars {
                    out.push(trimmed.to_string());
                }
                start = k;
                i = k;
                continue;
            }
        }
        i += 1;
    }
    if start < n {
        let s: String = chars[start..].iter().collect();
        let trimmed = s.trim();
        if trimmed.chars().count() >= min_chars {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn iter_text_units(text: &str, unit: &str, min_chars: usize) -> Vec<String> {
    if unit == "tweet" {
        return text
            .lines()
            .map(|l| l.trim())
            .filter(|l| l.chars().count() >= min_chars)
            .map(|l| l.to_string())
            .collect();
    }
    let mut out = Vec::new();
    for line in text.lines() {
        let ln = line.trim();
        if ln.is_empty() {
            continue;
        }
        for chunk in ln.split('¤') {
            let c = chunk.trim();
            if c.chars().count() < min_chars {
                continue;
            }
            for sent in split_sentences(c, min_chars) {
                if unit == "sentence" {
                    out.push(sent);
                } else {
                    out.extend(split_clauses(&sent, min_chars));
                }
            }
        }
    }
    out
}

struct SpecTables {
    n_features: usize,
    word_map: AHashMap<String, usize>,
    suf_map: AHashMap<String, usize>,
    pre_map: AHashMap<String, usize>,
    has_morph: bool,
    p_soft: Vec<f32>, // FINE_BINS * n_bins
    n_bins: usize,
}

impl SpecTables {
    fn new(
        words: Vec<String>,
        morph_suffixes: Vec<String>,
        morph_prefixes: Vec<String>,
        n_bins: usize,
    ) -> Self {
        let mut word_map = AHashMap::with_capacity(words.len());
        let mut idx = N_STRUCT;
        for w in words {
            word_map.insert(w, idx);
            idx += 1;
        }
        let has_morph = !morph_suffixes.is_empty() || !morph_prefixes.is_empty();
        let mut suf_map = AHashMap::with_capacity(morph_suffixes.len());
        for s in morph_suffixes {
            suf_map.insert(s, idx);
            idx += 1;
        }
        let mut pre_map = AHashMap::with_capacity(morph_prefixes.len());
        for p in morph_prefixes {
            pre_map.insert(p, idx);
            idx += 1;
        }
        let mut p_soft = vec![0.0f32; FINE_BINS * n_bins];
        if n_bins == 1 {
            for j in 0..FINE_BINS {
                p_soft[j] = 1.0;
            }
        } else {
            for j in 0..FINE_BINS {
                let p_c = (j as f64 + 0.5) / (FINE_BINS as f64);
                let scaled = p_c * ((n_bins - 1) as f64);
                let b0 = (scaled.floor() as usize).min(n_bins - 1);
                let frac = scaled - (b0 as f64);
                if b0 >= n_bins - 1 {
                    p_soft[j * n_bins + (n_bins - 1)] = 1.0;
                } else {
                    p_soft[j * n_bins + b0] = (1.0 - frac) as f32;
                    p_soft[j * n_bins + b0 + 1] = frac as f32;
                }
            }
        }
        Self {
            n_features: idx,
            word_map,
            suf_map,
            pre_map,
            has_morph,
            p_soft,
            n_bins,
        }
    }
}

fn scan_unit_into_hist(seg: &str, tables: &SpecTables, hist: &mut [u32]) {
    let chars: Vec<char> = seg.chars().collect();
    let len = chars.len();
    if len == 0 {
        return;
    }
    let inv_2l = 0.5 / (len as f64);
    let fine_scale = (FINE_BINS as f64) - 1e-6;
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];
        let start = i;

        // 1: ellipsis ..+
        if ch == '.' && i + 1 < len && chars[i + 1] == '.' {
            while i < len && chars[i] == '.' {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_PUNCT_ELLIPSIS * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 2/3: !+ or !?+
        if ch == '!' {
            if i + 1 < len && chars[i + 1] == '?' {
                i += 1;
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_INTERROBANG * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '!' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_EXCL_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_EXCL * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 2/4: ?+ or ?!
        if ch == '?' {
            if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                if i < len && chars[i] == '!' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_INTERROBANG * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else if i + 1 < len && chars[i + 1] == '?' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_QUEST_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_QUEST * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 5: ¤+
        if ch == '¤' {
            if i + 1 < len && chars[i + 1] == '¤' {
                while i < len && chars[i] == '¤' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_TWEET_NL_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_TWEET_NL * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 6: single punct
        let single_idx = match ch {
            '.' => Some(I_PUNCT_DOT),
            ',' => Some(I_PUNCT_COMMA),
            ':' => Some(I_PUNCT_COLON),
            ';' => Some(I_PUNCT_SEMICOLON),
            '-' | '–' | '—' => Some(I_PUNCT_DASH),
            '(' => Some(I_PUNCT_LPAREN),
            ')' => Some(I_PUNCT_RPAREN),
            '"' => Some(I_PUNCT_QUOTE),
            _ => None,
        };
        if let Some(p_idx) = single_idx {
            i += 1;
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[p_idx * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 7: word
        if is_sl_en_alpha(ch) {
            while i < len && is_sl_en_alpha(chars[i]) {
                i += 1;
            }
            let b = ((((start + i) as f64) * inv_2l * fine_scale) as usize).min(FINE_BINS - 1);
            let wlen = i - start;
            if wlen <= 3 {
                hist[I_WLEN_SHORT * FINE_BINS + b] += 1;
            } else if wlen <= 6 {
                hist[I_WLEN_MED * FINE_BINS + b] += 1;
            } else {
                hist[I_WLEN_LONG * FINE_BINS + b] += 1;
            }
            let slice = &chars[start..i];
            if wlen >= 2 && slice.iter().all(|c| !c.is_lowercase() && c.is_alphabetic()) {
                hist[I_TOK_ALLCAPS * FINE_BINS + b] += 1;
            } else if slice[0].is_uppercase()
                && (wlen == 1 || slice[1..].iter().all(|c| !c.is_uppercase()))
            {
                hist[I_TOK_INITCAP * FINE_BINS + b] += 1;
            }

            let tok_str: String = slice.iter().collect();
            let low = tok_str.to_lowercase();
            if let Some(&w_idx) = tables.word_map.get(low.as_str()) {
                hist[w_idx * FINE_BINS + b] += 1;
            } else if tables.has_morph && wlen >= 4 {
                let low_chars: Vec<char> = low.chars().collect();
                let lc_len = low_chars.len();
                let mut m_idx: Option<usize> = None;
                if lc_len >= 6 {
                    let s4: String = low_chars[lc_len - 4..].iter().collect();
                    m_idx = tables.suf_map.get(s4.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 5 {
                    let s3: String = low_chars[lc_len - 3..].iter().collect();
                    m_idx = tables.suf_map.get(s3.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 2 {
                    let s2: String = low_chars[lc_len - 2..].iter().collect();
                    m_idx = tables.suf_map.get(s2.as_str()).copied();
                }
                if let Some(mi) = m_idx {
                    hist[mi * FINE_BINS + b] += 1;
                }
                if lc_len >= 5 {
                    let p3: String = low_chars[..3].iter().collect();
                    let p_idx = tables.pre_map.get(p3.as_str()).copied().or_else(|| {
                        let p2: String = low_chars[..2].iter().collect();
                        tables.pre_map.get(p2.as_str()).copied()
                    });
                    if let Some(pi) = p_idx {
                        hist[pi * FINE_BINS + b] += 1;
                    }
                }
            }
            continue;
        }
        // 8: digits
        if ch.is_ascii_digit() {
            while i < len && chars[i].is_ascii_digit() {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_TOK_DIGIT * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 9: emoji
        if is_emoji_char(ch) {
            while i < len && is_emoji_char(chars[i]) {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_TOK_EMOJI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        i += 1;
    }
}

#[derive(Clone, Copy)]
struct UnitToken {
    u_char: f64,
    feats: [usize; 6],
    n_feats: usize,
}

impl UnitToken {
    #[inline]
    fn new(u_char: f64) -> Self {
        Self {
            u_char: u_char.clamp(0.0, 1.0),
            feats: [0; 6],
            n_feats: 0,
        }
    }

    #[inline]
    fn push(&mut self, feat: usize) {
        if self.n_feats < self.feats.len() {
            self.feats[self.n_feats] = feat;
            self.n_feats += 1;
        }
    }
}

fn emit_unit_tokens(seg: &str, tables: &SpecTables, out: &mut Vec<UnitToken>) {
    out.clear();
    let chars: Vec<char> = seg.chars().collect();
    let len = chars.len();
    if len == 0 {
        return;
    }
    let inv_2l = 0.5 / (len as f64);
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];
        let start = i;

        // 1: ellipsis ..+
        if ch == '.' && i + 1 < len && chars[i + 1] == '.' {
            while i < len && chars[i] == '.' {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(I_PUNCT_ELLIPSIS);
            out.push(tok);
            continue;
        }
        // 2/3: !+ or !?+
        if ch == '!' {
            let mut feat = I_PUNCT_EXCL;
            if i + 1 < len && chars[i + 1] == '?' {
                i += 1;
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                feat = I_PUNCT_INTERROBANG;
            } else if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '!' {
                    i += 1;
                }
                feat = I_PUNCT_EXCL_MULTI;
            } else {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(feat);
            out.push(tok);
            continue;
        }
        // 2/4: ?+ or ?!
        if ch == '?' {
            let mut feat = I_PUNCT_QUEST;
            if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                if i < len && chars[i] == '!' {
                    i += 1;
                }
                feat = I_PUNCT_INTERROBANG;
            } else if i + 1 < len && chars[i + 1] == '?' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                feat = I_PUNCT_QUEST_MULTI;
            } else {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(feat);
            out.push(tok);
            continue;
        }
        // 5: ¤+
        if ch == '¤' {
            let feat = if i + 1 < len && chars[i + 1] == '¤' {
                while i < len && chars[i] == '¤' {
                    i += 1;
                }
                I_TWEET_NL_MULTI
            } else {
                i += 1;
                I_TWEET_NL
            };
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(feat);
            out.push(tok);
            continue;
        }
        // 6: single punct
        let single_idx = match ch {
            '.' => Some(I_PUNCT_DOT),
            ',' => Some(I_PUNCT_COMMA),
            ':' => Some(I_PUNCT_COLON),
            ';' => Some(I_PUNCT_SEMICOLON),
            '-' | '–' | '—' => Some(I_PUNCT_DASH),
            '(' => Some(I_PUNCT_LPAREN),
            ')' => Some(I_PUNCT_RPAREN),
            '"' => Some(I_PUNCT_QUOTE),
            _ => None,
        };
        if let Some(p_idx) = single_idx {
            i += 1;
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(p_idx);
            out.push(tok);
            continue;
        }
        // 7: word
        if is_sl_en_alpha(ch) {
            while i < len && is_sl_en_alpha(chars[i]) {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            let wlen = i - start;
            if wlen <= 3 {
                tok.push(I_WLEN_SHORT);
            } else if wlen <= 6 {
                tok.push(I_WLEN_MED);
            } else {
                tok.push(I_WLEN_LONG);
            }
            let slice = &chars[start..i];
            if wlen >= 2 && slice.iter().all(|c| !c.is_lowercase() && c.is_alphabetic()) {
                tok.push(I_TOK_ALLCAPS);
            } else if slice[0].is_uppercase()
                && (wlen == 1 || slice[1..].iter().all(|c| !c.is_uppercase()))
            {
                tok.push(I_TOK_INITCAP);
            }

            let tok_str: String = slice.iter().collect();
            let low = tok_str.to_lowercase();
            if let Some(&w_idx) = tables.word_map.get(low.as_str()) {
                tok.push(w_idx);
            } else if tables.has_morph && wlen >= 4 {
                let low_chars: Vec<char> = low.chars().collect();
                let lc_len = low_chars.len();
                let mut m_idx: Option<usize> = None;
                if lc_len >= 6 {
                    let s4: String = low_chars[lc_len - 4..].iter().collect();
                    m_idx = tables.suf_map.get(s4.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 5 {
                    let s3: String = low_chars[lc_len - 3..].iter().collect();
                    m_idx = tables.suf_map.get(s3.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 2 {
                    let s2: String = low_chars[lc_len - 2..].iter().collect();
                    m_idx = tables.suf_map.get(s2.as_str()).copied();
                }
                if let Some(mi) = m_idx {
                    tok.push(mi);
                }
                if lc_len >= 5 {
                    let p3: String = low_chars[..3].iter().collect();
                    let p_idx = tables.pre_map.get(p3.as_str()).copied().or_else(|| {
                        let p2: String = low_chars[..2].iter().collect();
                        tables.pre_map.get(p2.as_str()).copied()
                    });
                    if let Some(pi) = p_idx {
                        tok.push(pi);
                    }
                }
            }
            out.push(tok);
            continue;
        }
        // 8: digits
        if ch.is_ascii_digit() {
            while i < len && chars[i].is_ascii_digit() {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(I_TOK_DIGIT);
            out.push(tok);
            continue;
        }
        // 9: emoji
        if is_emoji_char(ch) {
            while i < len && is_emoji_char(chars[i]) {
                i += 1;
            }
            let mut tok = UnitToken::new(((start + i) as f64) * inv_2l);
            tok.push(I_TOK_EMOJI);
            out.push(tok);
            continue;
        }
        i += 1;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum XScale {
    LinearChar,
    LinearTok,
    ChebyshevChar,
    DualEdgeLog,
    Polar2dFan,
}

fn parse_x_scale(x_scale: &str, n_bins: usize, d_max: f64) -> PyResult<XScale> {
    if !d_max.is_finite() || d_max <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "d_max must be finite and > 0, got {d_max}"
        )));
    }
    match x_scale {
        "linear_char" => Ok(XScale::LinearChar),
        "linear_tok" => Ok(XScale::LinearTok),
        "chebyshev_char" => Ok(XScale::ChebyshevChar),
        "dual_edge_log" => Ok(XScale::DualEdgeLog),
        "polar_2d_fan" => {
            if n_bins < 2 || n_bins % 2 != 0 {
                return Err(PyValueError::new_err(format!(
                    "polar_2d_fan requires even n_bins >= 2, got {n_bins}"
                )));
            }
            Ok(XScale::Polar2dFan)
        }
        _ => Err(PyValueError::new_err(format!(
            "Unknown x_scale '{x_scale}'; expected one of 'linear_char', 'linear_tok', 'chebyshev_char', 'dual_edge_log', 'polar_2d_fan'"
        ))),
    }
}

#[inline]
fn dual_edge_log_u(ti: usize, n_toks: usize, log1p_dmax: f64) -> f64 {
    if n_toks <= 1 {
        return 0.0;
    }
    let d_l = ti;
    let d_r = (n_toks - 1) - ti;
    if d_l <= d_r {
        0.5 * ((d_l as f64).ln_1p() / log1p_dmax).min(1.0)
    } else {
        1.0 - 0.5 * ((d_r as f64).ln_1p() / log1p_dmax).min(1.0)
    }
}

#[inline]
fn polar_fan_ring_weights(n_toks: usize) -> (f64, f64) {
    let z_len = ((n_toks as f64).ln() - LOG_LEN_MID) / 0.6;
    let w_long = 1.0 / (1.0 + (-z_len.clamp(-20.0, 20.0)).exp());
    (1.0 - w_long, w_long)
}

#[inline]
fn tent_add(
    acc: &mut [f64],
    row_stride: usize,
    feat: usize,
    u: f64,
    n_bins: usize,
    weight: f64,
    col_offset: usize,
) {
    let u = u.clamp(0.0, 1.0);
    let base = feat * row_stride + col_offset;
    if n_bins == 1 {
        acc[base] += weight;
        return;
    }
    let sc = u * ((n_bins - 1) as f64);
    let b0 = sc.floor() as usize;
    if b0 >= n_bins - 1 {
        acc[base + n_bins - 1] += weight;
    } else {
        let frac = sc - (b0 as f64);
        acc[base + b0] += weight * (1.0 - frac);
        acc[base + b0 + 1] += weight * frac;
    }
}

fn doc_soft_rate(text: &str, unit: &str, min_chars: usize, tables: &SpecTables) -> Vec<f32> {
    let units = iter_text_units(text, unit, min_chars);
    let n_units = units.len().max(1) as f32;
    let mut hist = vec![0u32; tables.n_features * FINE_BINS];
    for seg in &units {
        scan_unit_into_hist(seg, tables, &mut hist);
    }
    let scale = 100.0f32 / n_units;
    let mut out = vec![0.0f32; tables.n_features * tables.n_bins];
    for f in 0..tables.n_features {
        let h_off = f * FINE_BINS;
        let o_off = f * tables.n_bins;
        for b in 0..tables.n_bins {
            let mut acc = 0.0f32;
            for k in 0..FINE_BINS {
                let hv = hist[h_off + k] as f32;
                if hv > 0.0 {
                    acc += hv * tables.p_soft[k * tables.n_bins + b];
                }
            }
            out[o_off + b] = (acc * scale).ln_1p();
        }
    }
    out
}

fn doc_soft_rate_geometry(
    text: &str,
    unit: &str,
    min_chars: usize,
    tables: &SpecTables,
    x_scale: XScale,
    d_max: f64,
) -> Vec<f32> {
    if x_scale == XScale::LinearChar {
        return doc_soft_rate(text, unit, min_chars, tables);
    }
    let units = iter_text_units(text, unit, min_chars);
    let n_units = units.len().max(1) as f64;
    let n_bins = tables.n_bins;
    let n_ang = n_bins / 2;
    let log1p_dmax = d_max.ln_1p();
    let mut acc = vec![0.0f64; tables.n_features * n_bins];
    let mut tok_buf: Vec<UnitToken> = Vec::with_capacity(64);

    for seg in &units {
        emit_unit_tokens(seg, tables, &mut tok_buf);
        let n_toks = tok_buf.len();
        if n_toks == 0 {
            continue;
        }
        let inv_nm1 = if n_toks > 1 {
            1.0 / ((n_toks - 1) as f64)
        } else {
            0.0
        };
        let (w_short, w_long) = if x_scale == XScale::Polar2dFan {
            polar_fan_ring_weights(n_toks)
        } else {
            (0.0, 0.0)
        };
        for (ti, tok) in tok_buf.iter().enumerate() {
            match x_scale {
                XScale::LinearTok => {
                    let u = if n_toks > 1 {
                        (ti as f64) * inv_nm1
                    } else {
                        0.5
                    };
                    for k in 0..tok.n_feats {
                        tent_add(&mut acc, n_bins, tok.feats[k], u, n_bins, 1.0, 0);
                    }
                }
                XScale::ChebyshevChar => {
                    let x_cheb = (1.0 - 2.0 * tok.u_char).clamp(-1.0, 1.0);
                    let u = x_cheb.acos() / PI;
                    for k in 0..tok.n_feats {
                        tent_add(&mut acc, n_bins, tok.feats[k], u, n_bins, 1.0, 0);
                    }
                }
                XScale::DualEdgeLog => {
                    let u = dual_edge_log_u(ti, n_toks, log1p_dmax);
                    for k in 0..tok.n_feats {
                        tent_add(&mut acc, n_bins, tok.feats[k], u, n_bins, 1.0, 0);
                    }
                }
                XScale::Polar2dFan => {
                    for k in 0..tok.n_feats {
                        tent_add(&mut acc, n_bins, tok.feats[k], tok.u_char, n_ang, w_short, 0);
                        tent_add(
                            &mut acc,
                            n_bins,
                            tok.feats[k],
                            tok.u_char,
                            n_ang,
                            w_long,
                            n_ang,
                        );
                    }
                }
                XScale::LinearChar => unreachable!(),
            }
        }
    }

    let scale = 100.0f64 / n_units;
    acc.into_iter().map(|v| (v * scale).ln_1p() as f32).collect()
}

/// Return the 3 scalar summary names produced by `extract_polar_rigidity_batch`.
#[pyfunction]
pub fn polar_rigidity_scalar_names() -> Vec<String> {
    POLAR_RIGIDITY_SCALAR_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn doc_polar_rigidity(
    text: &str,
    unit: &str,
    min_chars: usize,
    tables: &SpecTables,
    eb_alpha: f64,
    min_active_count: usize,
) -> (Vec<f32>, [f32; 3]) {
    let units = iter_text_units(text, unit, min_chars);
    let nf = tables.n_features;
    let mut n_acc = vec![0.0f64; nf];
    let mut cos_acc = vec![0.0f64; nf];
    let mut sin_acc = vec![0.0f64; nf];
    let mut tok_buf: Vec<UnitToken> = Vec::with_capacity(64);

    for seg in &units {
        emit_unit_tokens(seg, tables, &mut tok_buf);
        for tok in &tok_buf {
            let theta = PI * tok.u_char;
            let cs = theta.cos();
            let sn = theta.sin();
            for k in 0..tok.n_feats {
                let f = tok.feats[k];
                n_acc[f] += 1.0;
                cos_acc[f] += cs;
                sin_acc[f] += sn;
            }
        }
    }

    let mut csr = vec![0.0f32; nf * 3];
    let min_cnt = min_active_count as f64;
    let mut w_sum = 0.0f64;
    let mut wr_sum = 0.0f64;
    let mut active_r: Vec<f64> = Vec::new();

    for f in 0..nf {
        let n_f = n_acc[f];
        let denom = n_f + eb_alpha;
        let c_f = cos_acc[f] / denom;
        let s_f = (sin_acc[f] + eb_alpha * PRIOR_SIN) / denom;
        let r_f = (c_f * c_f + s_f * s_f).sqrt();
        csr[f * 3] = c_f as f32;
        csr[f * 3 + 1] = s_f as f32;
        csr[f * 3 + 2] = r_f as f32;
        if n_f >= min_cnt {
            w_sum += n_f;
            wr_sum += n_f * r_f;
            active_r.push(r_f);
        }
    }

    let r_weighted_mean = if w_sum > 0.0 { wr_sum / w_sum } else { 0.0 };
    let r_unweighted_mean = if !active_r.is_empty() {
        active_r.iter().sum::<f64>() / (active_r.len() as f64)
    } else {
        0.0
    };
    let r_std = if active_r.len() >= 2 {
        let var = active_r
            .iter()
            .map(|r| {
                let d = r - r_unweighted_mean;
                d * d
            })
            .sum::<f64>()
            / (active_r.len() as f64);
        var.sqrt()
    } else {
        0.0
    };

    (
        csr,
        [
            r_weighted_mean as f32,
            r_unweighted_mean as f32,
            r_std as f32,
        ],
    )
}

/// Extract a single-scale positional soft-rate spectrogram (`float32[N, n_features * n_bins]`).
///
/// Leading 23 feature rows are returned by `spectrogram_structural_names()`, followed by
/// `words`, `morph_suffixes`, and `morph_prefixes`. `unit` must be `"sentence"`, `"clause"`, or `"tweet"`.
/// `x_scale` may be `"linear_char"` (default, bit-for-bit v0.1 parity), `"linear_tok"`,
/// `"chebyshev_char"`, `"dual_edge_log"`, or `"polar_2d_fan"`.
#[pyfunction]
#[pyo3(signature = (texts, words, morph_suffixes, morph_prefixes, unit="sentence", min_tweet_chars=12, n_bins=8, x_scale="linear_char", d_max=8.0))]
pub fn extract_spectrogram_soft_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    words: Vec<String>,
    morph_suffixes: Vec<String>,
    morph_prefixes: Vec<String>,
    unit: &str,
    min_tweet_chars: usize,
    n_bins: usize,
    x_scale: &str,
    d_max: f64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !matches!(unit, "tweet" | "sentence" | "clause") {
        return Err(PyValueError::new_err(format!("Unknown unit '{unit}'")));
    }
    let scale_mode = parse_x_scale(x_scale, n_bins, d_max)?;
    let tables = SpecTables::new(words, morph_suffixes, morph_prefixes, n_bins);
    let dim = tables.n_features * n_bins;
    let unit_str = unit.to_string();

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| doc_soft_rate_geometry(t, &unit_str, min_tweet_chars, &tables, scale_mode, d_max))
            .collect()
    });

    let arr = PyArray2::zeros(py, [rows.len(), dim], false);
    unsafe {
        let slice = arr.as_slice_mut()?;
        for (i, r) in rows.iter().enumerate() {
            slice[i * dim..(i + 1) * dim].copy_from_slice(r);
        }
    }
    Ok(arr)
}

/// Extract 3-scale (`sentence + clause + tweet`) positional spectrograms.
///
/// Returns `(punct_3scale: float32[N, 3 * 20 * n_bins], lex_morph_3scale: float32[N, 3 * (n_features - 20) * n_bins])`.
#[pyfunction]
#[pyo3(signature = (texts, words, morph_suffixes, morph_prefixes, min_tweet_chars=12, n_bins=8, x_scale="linear_char", d_max=8.0))]
pub fn extract_spectrogram_3scale_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    words: Vec<String>,
    morph_suffixes: Vec<String>,
    morph_prefixes: Vec<String>,
    min_tweet_chars: usize,
    n_bins: usize,
    x_scale: &str,
    d_max: f64,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let scale_mode = parse_x_scale(x_scale, n_bins, d_max)?;
    let tables = SpecTables::new(words, morph_suffixes, morph_prefixes, n_bins);
    let pu_per_scale = N_PUNCT * n_bins;
    let lm_per_scale = (tables.n_features - N_PUNCT) * n_bins;
    let pu_dim = 3 * pu_per_scale;
    let lm_dim = 3 * lm_per_scale;

    let rows: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let mut pu = Vec::with_capacity(pu_dim);
                let mut lm = Vec::with_capacity(lm_dim);
                for u in ["sentence", "clause", "tweet"] {
                    let soft = doc_soft_rate_geometry(t, u, min_tweet_chars, &tables, scale_mode, d_max);
                    pu.extend_from_slice(&soft[..pu_per_scale]);
                    lm.extend_from_slice(&soft[pu_per_scale..]);
                }
                (pu, lm)
            })
            .collect()
    });

    let n = rows.len();
    let pu_arr = PyArray2::zeros(py, [n, pu_dim], false);
    let lm_arr = PyArray2::zeros(py, [n, lm_dim], false);
    unsafe {
        let pu_sl = pu_arr.as_slice_mut()?;
        let lm_sl = lm_arr.as_slice_mut()?;
        for (i, (pu, lm)) in rows.iter().enumerate() {
            pu_sl[i * pu_dim..(i + 1) * pu_dim].copy_from_slice(pu);
            lm_sl[i * lm_dim..(i + 1) * lm_dim].copy_from_slice(lm);
        }
    }
    Ok((pu_arr, lm_arr))
}

/// Extract EB-shrunk semicircle polar coordinates `[C_f, S_f, R_f]` and zero-label rigidity scalars.
///
/// Returns `(csr: float32[N, F, 3], scalars: float32[N, 3])`, where `scalars` columns match
/// `polar_rigidity_scalar_names()`: `["r_weighted_mean", "r_unweighted_mean", "r_std"]`.
#[pyfunction]
#[pyo3(signature = (texts, words, morph_suffixes, morph_prefixes, unit="sentence", min_tweet_chars=12, eb_alpha=3.0, min_active_count=2))]
pub fn extract_polar_rigidity_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    words: Vec<String>,
    morph_suffixes: Vec<String>,
    morph_prefixes: Vec<String>,
    unit: &str,
    min_tweet_chars: usize,
    eb_alpha: f64,
    min_active_count: usize,
) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<f32>>)> {
    if !matches!(unit, "tweet" | "sentence" | "clause") {
        return Err(PyValueError::new_err(format!("Unknown unit '{unit}'")));
    }
    if !eb_alpha.is_finite() || eb_alpha <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "eb_alpha must be finite and > 0, got {eb_alpha}"
        )));
    }
    let tables = SpecTables::new(words, morph_suffixes, morph_prefixes, 8);
    let nf = tables.n_features;
    let unit_str = unit.to_string();

    let rows: Vec<(Vec<f32>, [f32; 3])> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| doc_polar_rigidity(t, &unit_str, min_tweet_chars, &tables, eb_alpha, min_active_count))
            .collect()
    });

    let n = rows.len();
    let csr_arr = PyArray3::zeros(py, [n, nf, 3], false);
    let sc_arr = PyArray2::zeros(py, [n, 3], false);
    let stride = nf * 3;
    unsafe {
        let csr_sl = csr_arr.as_slice_mut()?;
        let sc_sl = sc_arr.as_slice_mut()?;
        for (i, (csr, sc)) in rows.iter().enumerate() {
            csr_sl[i * stride..(i + 1) * stride].copy_from_slice(csr);
            sc_sl[i * 3..(i + 1) * 3].copy_from_slice(sc);
        }
    }
    Ok((csr_arr, sc_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectrogram_structural_names_len() {
        assert_eq!(spectrogram_structural_names().len(), N_STRUCT);
    }

    #[test]
    fn test_dual_edge_log_symmetry() {
        let log1p_dmax = 8.0_f64.ln_1p();
        assert_eq!(dual_edge_log_u(0, 1, log1p_dmax), 0.0);
        assert_eq!(dual_edge_log_u(0, 10, log1p_dmax), 0.0);
        assert_eq!(dual_edge_log_u(9, 10, log1p_dmax), 1.0);
        let u_left = dual_edge_log_u(2, 20, log1p_dmax);
        let u_right = dual_edge_log_u(17, 20, log1p_dmax);
        assert!((u_left + u_right - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_polar_fan_weights_sum_to_one() {
        for n in [1usize, 5, 12, 30, 100] {
            let (ws, wl) = polar_fan_ring_weights(n);
            assert!((ws + wl - 1.0).abs() < 1e-12);
            assert!((0.0..=1.0).contains(&ws));
            assert!((0.0..=1.0).contains(&wl));
        }
        let (ws12, wl12) = polar_fan_ring_weights(12);
        assert!((ws12 - 0.5).abs() < 1e-12);
        assert!((wl12 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_polar_rigidity_empty_eb_prior() {
        let tables = SpecTables::new(vec!["the".to_string()], vec![], vec![], 8);
        let (csr, scalars) = doc_polar_rigidity("", "sentence", 12, &tables, 3.0, 2);
        assert_eq!(csr.len(), tables.n_features * 3);
        let prior = (2.0 / PI) as f32;
        for f in 0..tables.n_features {
            assert_eq!(csr[f * 3], 0.0);
            assert!((csr[f * 3 + 1] - prior).abs() < 1e-6);
            assert!((csr[f * 3 + 2] - prior).abs() < 1e-6);
        }
        assert_eq!(scalars, [0.0, 0.0, 0.0]);
    }
}
