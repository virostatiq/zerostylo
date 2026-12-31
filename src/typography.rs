//! Zero-NLP typography, orthographic hygiene & Slovenian caron-drop proxies (`H100` Phase 1.5).
//!
//! Emits 8 pure-surface `float32` metrics per document in a single streaming Unicode pass:
//!   0. `missing_space_after_punct_rate`: `[,;:!?]` immediately followed by an alphabetic char
//!      (excluding decimals, URLs/emails, and short dot-abbreviations) per punctuation mark.
//!   1. `space_before_punct_rate`: whitespace immediately before `[,.;:!?]` per punctuation mark.
//!   2. `multi_punct_rate`: repeated `!!`/`??`/`!?`/`?!` runs per 100 words.
//!   3. `cap_sent_start_rate`: fraction of sentence starts beginning with an uppercase letter.
//!   4. `all_caps_word_rate`: fraction of `>=3`-letter alphabetic words in ALL CAPS.
//!   5. `diacritic_sibilant_ratio`: share of `[čšžČŠŽ]` over all `[cszčšžCSZČŠŽ]`.
//!   6. `sl_diacritic_drop_rate`: unambiguous ASCII-folded Slovenian caron-requiring stems/words
//!      divided by `(dropped + caroned)`.
//!   7. `double_space_rate`: occurrences of `2+` consecutive ASCII spaces per 100 words.

use numpy::{PyArray2, PyArrayMethods, ToPyArray};
use pyo3::prelude::*;
use rayon::prelude::*;

pub const N_TYPO_STATS: usize = 8;

pub const TYPO_STAT_NAMES: [&str; N_TYPO_STATS] = [
    "missing_space_after_punct_rate",
    "space_before_punct_rate",
    "multi_punct_rate",
    "cap_sent_start_rate",
    "all_caps_word_rate",
    "diacritic_sibilant_ratio",
    "sl_diacritic_drop_rate",
    "double_space_rate",
];

/// High-frequency unambiguous Slovenian caron-drop pairs `(ascii_folded, with_caron)`.
/// Excludes homographs like `se` (valid reflexive pronoun) or `cas` (rare abbrev).
/// Entries marked as prefix match any inflected continuation (`clovek*`, `drzav*`, etc.).
const SL_CARON_PREFIXES: &[(&str, &str)] = &[
    ("clovek", "človek"),
    ("drzav", "držav"),
    ("zivljenj", "življenj"),
    ("moznost", "možnost"),
    ("vecin", "večin"),
    ("vsec", "všeč"),
    ("zacel", "začel"),
    ("zacet", "začet"),
    ("cisto", "čisto"),
    ("clank", "člank"),
    ("stevil", "števil"),
    ("steje", "šteje"),
    ("solsk", "šolsk"),
    ("zensk", "žensk"),
    ("mosk", "mošk"),
    ("sluzb", "služb"),
    ("tezak", "težak"),
    ("tezav", "težav"),
    ("tezko", "težko"),
    ("kaksn", "kakšn"),
    ("kaksen", "kakšen"),
    ("cakam", "čakam"),
    ("pricak", "pričak"),
    ("odloc", "odloč"),
    ("koncn", "končn"),
    ("zacas", "začas"),
    ("resnic", "resnič"),
    ("srecn", "srečn"),
    ("prvic", "prvič"),
    ("drugic", "drugič"),
    ("veckrat", "večkrat"),
    ("druzina", "družina"),
    ("druzine", "družine"),
    ("druzini", "družini"),
    ("druzino", "družino"),
    ("druzins", "družins"),
    ("druzb", "družb"),
];

const SL_CARON_EXACT: &[(&str, &str)] = &[
    ("nic", "nič"),
    ("sola", "šola"),
    ("sole", "šole"),
    ("soli", "šoli"),
    ("solo", "šolo"),
    ("caka", "čaka"),
    ("tock", "točk"),
    ("tocka", "točka"),
    ("tocke", "točke"),
    ("tocki", "točki"),
    ("tocko", "točko"),
];

#[inline]
fn is_punct_target(c: char) -> bool {
    matches!(c, ',' | ';' | ':' | '!' | '?')
}

#[inline]
fn is_punct_before_target(c: char) -> bool {
    matches!(c, ',' | '.' | ';' | ':' | '!' | '?')
}

#[inline]
fn is_url_like_token(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    low.starts_with("http://")
        || low.starts_with("https://")
        || low.starts_with("www.")
        || tok.contains('@')
        || tok.contains("://")
}

#[inline]
fn match_sl_caron_pair(low: &str) -> (bool, bool) {
    for &(asc, dia) in SL_CARON_EXACT {
        if low == asc {
            return (true, false);
        }
        if low == dia {
            return (false, true);
        }
    }
    for &(asc, dia) in SL_CARON_PREFIXES {
        if low.starts_with(asc) {
            return (true, false);
        }
        if low.starts_with(dia) {
            return (false, true);
        }
    }
    (false, false)
}

pub fn extract_typography_stats_one(text: &str) -> [f32; N_TYPO_STATS] {
    if text.is_empty() {
        return [0.0; N_TYPO_STATS];
    }

    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();

    let mut missing_space_after = 0usize;
    let mut n_punct_after = 0usize;
    let mut space_before_punct = 0usize;
    let mut n_punct_before = 0usize;
    let mut multi_punct_runs = 0usize;
    let mut double_spaces = 0usize;

    let mut n_sib_dia = 0usize;
    let mut n_sib_all = 0usize;

    // 1. Character-level spacing & punctuation hygiene pass
    let mut i = 0usize;
    while i < n {
        let c = chars[i];

        // Track sibilants
        if matches!(c, 'č' | 'š' | 'ž' | 'Č' | 'Š' | 'Ž') {
            n_sib_dia += 1;
            n_sib_all += 1;
        } else if matches!(c, 'c' | 's' | 'z' | 'C' | 'S' | 'Z') {
            n_sib_all += 1;
        }

        // Consecutive ASCII spaces (skip leading indentation on newlines)
        if c == ' ' && i + 1 < n && chars[i + 1] == ' ' {
            if i > 0 && chars[i - 1] != '\n' && chars[i - 1] != '\r' {
                double_spaces += 1;
            }
            while i < n && chars[i] == ' ' {
                i += 1;
            }
            continue;
        }

        // Repeated !/? runs (excluding single marks and ellipses)
        if c == '!' || c == '?' {
            let mut j = i;
            while j < n && (chars[j] == '!' || chars[j] == '?') {
                j += 1;
            }
            if j - i >= 2 {
                multi_punct_runs += 1;
            }
            // Also check trailing punctuation mark of the run for space hygiene
            if i > 0 && (chars[i - 1] == ' ' || chars[i - 1] == '\t') {
                space_before_punct += 1;
            }
            n_punct_before += 1;
            n_punct_after += 1;
            if j < n && chars[j].is_alphabetic() {
                let mut tok_start = i;
                while tok_start > 0 && !chars[tok_start - 1].is_whitespace() {
                    tok_start -= 1;
                }
                let mut tok_end = j;
                while tok_end < n && !chars[tok_end].is_whitespace() {
                    tok_end += 1;
                }
                let surrounding: String = chars[tok_start..tok_end].iter().collect();
                if !is_url_like_token(&surrounding) {
                    missing_space_after += 1;
                }
            }
            i = j;
            continue;
        }

        if is_punct_before_target(c) {
            // Skip ellipses dots for space_before/missing_space
            let is_ellipsis = c == '.'
                && ((i > 0 && chars[i - 1] == '.') || (i + 1 < n && chars[i + 1] == '.'));
            if !is_ellipsis {
                let prev_ws = i > 0 && (chars[i - 1] == ' ' || chars[i - 1] == '\t');
                let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
                let next_digit = i + 1 < n && chars[i + 1].is_ascii_digit();
                // Exclude decimal/time separators like 3,5 or 12:30
                let is_num_sep = prev_digit && next_digit && matches!(c, ',' | '.' | ':');
                if !is_num_sep {
                    n_punct_before += 1;
                    if prev_ws {
                        space_before_punct += 1;
                    }
                }
            }
        }

        if is_punct_target(c) {
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_digit = i + 1 < n && chars[i + 1].is_ascii_digit();
            let is_num_sep = prev_digit && next_digit && matches!(c, ',' | ':');
            if !is_num_sep {
                // Skip URLs/emails (`https://...`, `foo:bar@baz`)
                let mut skip_url = false;
                if c == ':' && i + 2 < n && chars[i + 1] == '/' && chars[i + 2] == '/' {
                    skip_url = true;
                }
                if !skip_url {
                    n_punct_after += 1;
                    if i + 1 < n && chars[i + 1].is_alphabetic() {
                        // Exclude single-char colon labels? Keep them caught except URLs
                        let mut tok_start = i;
                        while tok_start > 0 && !chars[tok_start - 1].is_whitespace() {
                            tok_start -= 1;
                        }
                        let mut tok_end = i + 1;
                        while tok_end < n && !chars[tok_end].is_whitespace() {
                            tok_end += 1;
                        }
                        let surrounding: String = chars[tok_start..tok_end].iter().collect();
                        if !is_url_like_token(&surrounding) {
                            missing_space_after += 1;
                        }
                    }
                }
            }
        }

        i += 1;
    }

    // 2. Word-level stats (ALL CAPS, SL caron drops, word count)
    let mut n_words = 0usize;
    let mut n_alpha_ge3 = 0usize;
    let mut n_all_caps = 0usize;
    let mut sl_dropped = 0usize;
    let mut sl_caroned = 0usize;

    let mut cur_word = String::new();
    let flush_word = |w: &str,
                      n_words: &mut usize,
                      n_alpha_ge3: &mut usize,
                      n_all_caps: &mut usize,
                      sl_dropped: &mut usize,
                      sl_caroned: &mut usize| {
        if w.is_empty() {
            return;
        }
        *n_words += 1;
        let alpha_count = w.chars().filter(|ch| ch.is_alphabetic()).count();
        if alpha_count >= 3 && w.chars().all(|ch| ch.is_alphabetic()) {
            *n_alpha_ge3 += 1;
            if w.chars().all(|ch| ch.is_uppercase()) {
                *n_all_caps += 1;
            }
        }
        let low = w.to_lowercase();
        let (is_drop, is_dia) = match_sl_caron_pair(&low);
        if is_drop {
            *sl_dropped += 1;
        } else if is_dia {
            *sl_caroned += 1;
        }
    };

    for raw_tok in text.split_whitespace() {
        if is_url_like_token(raw_tok) {
            continue;
        }
        cur_word.clear();
        for ch in raw_tok.chars() {
            if ch.is_alphanumeric() {
                cur_word.push(ch);
            } else {
                flush_word(
                    &cur_word,
                    &mut n_words,
                    &mut n_alpha_ge3,
                    &mut n_all_caps,
                    &mut sl_dropped,
                    &mut sl_caroned,
                );
                cur_word.clear();
            }
        }
        flush_word(
            &cur_word,
            &mut n_words,
            &mut n_alpha_ge3,
            &mut n_all_caps,
            &mut sl_dropped,
            &mut sl_caroned,
        );
    }

    // 3. Sentence-start capitalization
    let mut n_sent = 0usize;
    let mut n_sent_cap = 0usize;
    for seg in text.split(|c| matches!(c, '.' | '!' | '?' | '\n')) {
        let trimmed = seg.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '"' | '\'' | '»' | '«' | '„' | '“' | '(' | '[' | '-' | '–' | '—')
        });
        if let Some(first) = trimmed.chars().next() {
            if first.is_alphabetic() {
                n_sent += 1;
                if first.is_uppercase() {
                    n_sent_cap += 1;
                }
            }
        }
    }

    let w_denom = n_words.max(1) as f32;
    let missing_rate = if n_punct_after > 0 {
        missing_space_after as f32 / n_punct_after as f32
    } else {
        0.0
    };
    let space_before_rate = if n_punct_before > 0 {
        space_before_punct as f32 / n_punct_before as f32
    } else {
        0.0
    };
    let multi_punct_rate = (multi_punct_runs as f32 * 100.0) / w_denom;
    let cap_sent_rate = if n_sent > 0 {
        n_sent_cap as f32 / n_sent as f32
    } else {
        0.0
    };
    let all_caps_rate = if n_alpha_ge3 > 0 {
        n_all_caps as f32 / n_alpha_ge3 as f32
    } else {
        0.0
    };
    let sib_ratio = if n_sib_all > 0 {
        n_sib_dia as f32 / n_sib_all as f32
    } else {
        0.0
    };
    let sl_drop_rate = if sl_dropped + sl_caroned > 0 {
        sl_dropped as f32 / (sl_dropped + sl_caroned) as f32
    } else {
        0.0
    };
    let double_space_rate = (double_spaces as f32 * 100.0) / w_denom;

    [
        missing_rate,
        space_before_rate,
        multi_punct_rate,
        cap_sent_rate,
        all_caps_rate,
        sib_ratio,
        sl_drop_rate,
        double_space_rate,
    ]
}

#[pyfunction]
pub fn typography_stat_names() -> Vec<&'static str> {
    TYPO_STAT_NAMES.to_vec()
}

#[pyfunction]
pub fn extract_typography_stats_batch(
    py: Python<'_>,
    texts: Vec<String>,
) -> PyResult<Py<PyArray2<f32>>> {
    let n = texts.len();
    let flat: Vec<f32> = py.allow_threads(|| {
        let rows: Vec<[f32; N_TYPO_STATS]> = texts
            .par_iter()
            .map(|t| extract_typography_stats_one(t))
            .collect();
        let mut out = Vec::with_capacity(n * N_TYPO_STATS);
        for r in rows {
            out.extend_from_slice(&r);
        }
        out
    });
    let arr = flat.to_pyarray(py).reshape([n, N_TYPO_STATS])?;
    Ok(arr.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_missing_and_before_punct_and_caron_drop() {
        let sloppy = "predlagal,da clovek v drzavi tezko caka ,ker je vse slabo!!";
        let f = extract_typography_stats_one(sloppy);
        assert!(f[0] > 0.3, "expected missing_space_after_punct_rate > 0.3, got {}", f[0]);
        assert!(f[1] > 0.1, "expected space_before_punct_rate > 0.1, got {}", f[1]);
        assert!(f[2] > 0.0, "expected multi_punct_rate > 0, got {}", f[2]);
        assert!(f[6] > 0.9, "expected sl_diacritic_drop_rate > 0.9, got {}", f[6]);

        let clean = "Predlagal je, da človek v državi težko čaka, ker je vse jasno.";
        let g = extract_typography_stats_one(clean);
        assert_eq!(g[0], 0.0);
        assert_eq!(g[1], 0.0);
        assert_eq!(g[2], 0.0);
        assert_eq!(g[3], 1.0);
        assert_eq!(g[6], 0.0);
    }

    #[test]
    fn test_decimal_and_url_ignored() {
        let txt = "Cena je 3,5 EUR ob 12:30. Vir: https://example.com/a,b?c=1.";
        let f = extract_typography_stats_one(txt);
        assert_eq!(f[0], 0.0);
        assert_eq!(f[1], 0.0);
    }
}
