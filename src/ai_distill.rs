//! Zero-parameter, model-free AI-detection & structural-rhythm primitives
//! (`track_a` 278d + `track_b_en` 173d + `shuffle_excess` 30d).
//!
//! Pure-Rust, zero-NLP, zero-dependency (beyond `ahash`, `numpy`, `pyo3`, `rayon`)
//! implementation of artifact-free, homoglyph-safe features:
//!
//! - **`track_a` (`[N, 278]` — strictly language-agnostic, ZERO words, ZERO folding tables):**
//!   - `0..134`   (`F1_pos_clean`): 14 within-sentence events × (4-bin hist + ent + mean + std)
//!     + 5 within-clause events × (4-bin hist + mean + std) + 6 comma/long/short symmetry scalars
//!   - `134..192` (`F2_surp_safe`): `wlen_stream` (25d) + `shape_stream` (25d) Markov-1/2,
//!     per-sentence Markov-1 std/MAD/IQR, inter-arrival gaps, and pure-Rust LZ78 compressibility
//!     (full + sliding-window 50/25 mean/std/IQR) + Unicode word distributional burstiness (8d)
//!   - `192..240` (`F3_style_clean`): sentence structural self-similarity (8d), higher-order
//!     prosodic moments + lag3/4 (24d), clause-length contour (9d), opener/closer uniformity (7d)
//!   - `240..278` (`F5a_struct_rhythm`): Unicode vowel-cluster syllable stream (11d) + 2×6 prosody
//!     (12d), PIAT inter-punctuation Markov-1 + dispersion (11d), per-sentence lexical diversity (4d)
//!
//! - **`track_b_en` (`[N, 173]` — static EN closed-class list + Cyrillic/Greek→Latin confusable fold):**
//!   - `0..141`   (`F4_en_fw_clean`): 17×6 per-sentence EN closed-class prosody+dynamics (102d),
//!     FW-only Markov-1/2 (9d), FW & DM 4-bin positional profiles + entropy (10d),
//!     20 static closed-class simplexes & positional anchors (20d)
//!   - `141..173` (`F5b_en_morph_0param`): 11-class EN morph-skeleton Markov-1/2 + gaps + LZ78 (18d)
//!     + 14 punctuation-anchored syntactic boundary ratios (14d)
//!
//! - **`shuffle_excess` (`[N, 30]` — seeded word-order/sentence-order shuffle null excess):**
//!   Sequential Markov/LZ78/adjacency excess over `n_shuffles` randomized permutations.

use crate::text_norm::{fold_confusable, is_zws};
use ahash::AHashMap;
use numpy::PyArray2;
use pyo3::prelude::*;
use rayon::prelude::*;

pub const N_TRACK_A: usize = 278;
pub const N_TRACK_B_EN: usize = 173;
pub const N_TRACK_B_SL: usize = 173;
pub const N_SHUFFLE_EXCESS: usize = 30;

#[inline]
fn is_sent_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

#[inline]
fn is_uni_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'à'
            | 'á'
            | 'â'
            | 'ã'
            | 'ä'
            | 'å'
            | 'è'
            | 'é'
            | 'ê'
            | 'ë'
            | 'ì'
            | 'í'
            | 'î'
            | 'ï'
            | 'ò'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ö'
            | 'ù'
            | 'ú'
            | 'û'
            | 'ü'
            | 'ý'
            | 'а'
            | 'е'
            | 'ё'
            | 'и'
            | 'о'
            | 'у'
            | 'ы'
            | 'э'
            | 'ю'
            | 'я'
            | 'і'
            | 'ї'
            | 'є'
            | 'α'
            | 'ε'
            | 'η'
            | 'ι'
            | 'ο'
            | 'υ'
            | 'ω'
    )
}

fn fold_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        for lc in fold_confusable(c).to_lowercase() {
            out.push(lc);
        }
    }
    out
}

#[inline]
fn is_en_article(w: &str) -> bool {
    matches!(w, "the" | "a" | "an")
}

#[inline]
fn is_en_pron1(w: &str) -> bool {
    matches!(w, "i" | "me" | "my" | "mine" | "myself" | "we" | "us" | "our" | "ours" | "ourselves")
}

#[inline]
fn is_en_pron2(w: &str) -> bool {
    matches!(w, "you" | "your" | "yours" | "yourself" | "yourselves")
}

#[inline]
fn is_en_pron3(w: &str) -> bool {
    matches!(
        w,
        "he" | "him" | "his" | "himself" | "she" | "her" | "hers" | "herself"
            | "it" | "its" | "itself" | "they" | "them" | "their" | "theirs" | "themselves"
    )
}

#[inline]
fn is_en_pron(w: &str) -> bool {
    is_en_pron1(w) || is_en_pron2(w) || is_en_pron3(w)
}

#[inline]
fn is_en_prep(w: &str) -> bool {
    matches!(
        w,
        "in" | "on" | "at" | "to" | "for" | "with" | "from" | "by" | "about" | "as"
            | "into" | "like" | "through" | "after" | "over" | "between" | "out" | "against"
            | "during" | "without" | "before" | "under" | "around" | "among" | "of" | "upon"
            | "within" | "across" | "behind" | "beyond" | "near" | "off" | "toward" | "towards"
            | "via" | "throughout" | "beneath" | "beside" | "besides" | "along" | "amid"
            | "despite" | "except" | "inside" | "outside"
    )
}

#[inline]
fn is_en_conj_coord(w: &str) -> bool {
    matches!(w, "and" | "but" | "or" | "nor" | "yet" | "so" | "for")
}

#[inline]
fn is_en_conj_sub(w: &str) -> bool {
    matches!(
        w,
        "because" | "although" | "though" | "while" | "whereas" | "since" | "unless"
            | "until" | "whether" | "if" | "when" | "whenever" | "where" | "wherever"
            | "once" | "than" | "that" | "which" | "who" | "whom" | "whose"
    )
}

#[inline]
fn is_en_conj_after_comma(w: &str) -> bool {
    matches!(
        w,
        "and" | "but" | "or" | "which" | "that" | "while" | "whereas" | "although"
            | "because" | "though" | "yet" | "so" | "who" | "where"
    )
}

#[inline]
fn is_en_be_aux(w: &str) -> bool {
    matches!(w, "is" | "am" | "are" | "was" | "were" | "be" | "been" | "being")
}

#[inline]
fn is_en_aux(w: &str) -> bool {
    is_en_be_aux(w)
        || matches!(
            w,
            "have" | "has" | "had" | "having" | "do" | "does" | "did"
                | "will" | "would" | "shall" | "should" | "can" | "could" | "may" | "might" | "must"
        )
}

#[inline]
fn is_en_neg(w: &str) -> bool {
    matches!(
        w,
        "not" | "no" | "never" | "neither" | "nor" | "none" | "nothing"
            | "nobody" | "nowhere" | "hardly" | "barely" | "scarcely"
    )
}

#[inline]
fn is_en_disc_formal(w: &str) -> bool {
    matches!(
        w,
        "however" | "therefore" | "moreover" | "furthermore" | "additionally" | "overall"
            | "ultimately" | "indeed" | "notably" | "specifically" | "consequently"
            | "nevertheless" | "nonetheless" | "thus" | "hence" | "accordingly"
            | "alternatively" | "subsequently" | "meanwhile" | "similarly" | "conversely"
            | "likewise" | "significantly" | "crucially" | "essentially" | "importantly"
            | "particularly"
    )
}

#[inline]
fn is_en_hedge(w: &str) -> bool {
    matches!(
        w,
        "maybe" | "perhaps" | "probably" | "possibly" | "somewhat" | "actually"
            | "basically" | "literally" | "honestly" | "really" | "just" | "pretty"
            | "kind" | "sort" | "quite" | "rather" | "apparently" | "seemingly"
            | "almost" | "nearly" | "anyway" | "anyhow" | "yeah" | "well" | "okay" | "ok" | "oh"
    )
}

#[inline]
fn is_en_fw(w: &str) -> bool {
    is_en_article(w)
        || is_en_pron(w)
        || is_en_prep(w)
        || is_en_conj_coord(w)
        || is_en_conj_sub(w)
        || is_en_aux(w)
        || is_en_neg(w)
        || is_en_disc_formal(w)
        || is_en_hedge(w)
        || matches!(
            w,
            "this" | "these" | "those" | "there" | "here" | "all" | "any" | "both" | "each"
                | "few" | "many" | "more" | "most" | "much" | "other" | "several" | "some"
                | "such" | "only" | "own" | "same" | "very" | "too" | "also" | "even" | "still"
                | "already" | "always" | "often" | "sometimes" | "ever" | "again" | "then"
                | "now" | "how" | "why" | "what"
        )
}

#[inline]
fn is_en_report_verb(w: &str) -> bool {
    matches!(
        w,
        "said" | "says" | "asked" | "told" | "replied" | "added" | "wrote" | "noted"
            | "explained" | "stated" | "whispered" | "shouted" | "laughed" | "murmured"
            | "called" | "answered"
    )
}

#[inline]
fn morph_class_id(low_fold: &str) -> u8 {
    if is_en_fw(low_fold) {
        return 0; // FW
    }
    let len = low_fold.chars().count();
    if len >= 4 {
        if low_fold.ends_with("ing") { return 1; }
        if low_fold.ends_with("ed") { return 2; }
        if low_fold.ends_with("ly") { return 3; }
        if low_fold.ends_with("tion") || low_fold.ends_with("sion") { return 4; }
        if low_fold.ends_with("ment") || low_fold.ends_with("ness") || low_fold.ends_with("ity") { return 5; }
        if low_fold.ends_with("ive") || low_fold.ends_with("ous") || low_fold.ends_with("al")
            || low_fold.ends_with("ic") || low_fold.ends_with("able") || low_fold.ends_with("ful")
        {
            return 6;
        }
        if low_fold.ends_with('s') && !low_fold.ends_with("ss") { return 7; }
    }
    if len <= 5 { 8 } else { 9 }
}

#[inline]
fn count_vowel_clusters(w: &str) -> usize {
    let mut cnt = 0usize;
    let mut prev_v = false;
    for ch in w.chars() {
        let mut is_v = false;
        for lc in ch.to_lowercase() {
            if is_uni_vowel(lc) {
                is_v = true;
                break;
            }
        }
        if is_v && !prev_v {
            cnt += 1;
        }
        prev_v = is_v;
    }
    cnt.max(1)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Word,
    Digit,
    Punct,
}

struct Tok<'a> {
    raw: &'a str,
    kind: TokKind,
    char_len: usize,
    is_upper: bool,
    is_initcap: bool,
}

fn tokenize_sentence(s: &str) -> Vec<Tok<'_>> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        let ch = s[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch.is_whitespace() {
            i += clen;
            continue;
        }
        if ch.is_alphabetic() {
            let start = i;
            i += clen;
            let mut n_alpha = 1usize;
            let mut n_upper = if ch.is_uppercase() { 1usize } else { 0usize };
            let mut n_lower = if ch.is_lowercase() { 1usize } else { 0usize };
            let first_upper = ch.is_uppercase();
            let mut cl = 1usize;
            while i < n {
                let c2 = s[i..].chars().next().unwrap();
                let l2 = c2.len_utf8();
                if c2.is_alphabetic() {
                    n_alpha += 1;
                    if c2.is_uppercase() { n_upper += 1; }
                    if c2.is_lowercase() { n_lower += 1; }
                    cl += 1;
                    i += l2;
                } else if (c2 == '\'' || c2 == '’') && i + l2 < n {
                    let c3 = s[i + l2..].chars().next().unwrap();
                    if c3.is_alphabetic() {
                        cl += 1;
                        i += l2;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let is_upper = n_alpha >= 2 && n_upper == n_alpha;
            let is_initcap = first_upper && n_lower > 0;
            out.push(Tok { raw: &s[start..i], kind: TokKind::Word, char_len: cl, is_upper, is_initcap });
        } else if ch.is_numeric() {
            let start = i;
            i += clen;
            let mut cl = 1usize;
            while i < n {
                let c2 = s[i..].chars().next().unwrap();
                if c2.is_numeric() {
                    cl += 1;
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(Tok { raw: &s[start..i], kind: TokKind::Digit, char_len: cl, is_upper: false, is_initcap: false });
        } else {
            out.push(Tok { raw: &s[i..i + clen], kind: TokKind::Punct, char_len: 1, is_upper: false, is_initcap: false });
            i += clen;
        }
    }
    out
}

fn split_sentences(text: &str, max_sents: usize) -> Vec<&str> {
    let mut sents = Vec::new();
    let mut start = 0usize;
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if ch == '\n' {
            let seg = text[start..idx].trim();
            if !seg.is_empty() {
                sents.push(seg);
                if sents.len() >= max_sents {
                    return sents;
                }
            }
            start = idx + ch.len_utf8();
        } else if is_sent_end(ch) {
            if let Some(&(_, next_ch)) = iter.peek() {
                if next_ch.is_whitespace() {
                    let end = idx + ch.len_utf8();
                    let seg = text[start..end].trim();
                    if !seg.is_empty() {
                        sents.push(seg);
                        if sents.len() >= max_sents {
                            return sents;
                        }
                    }
                    start = end;
                }
            }
        }
    }
    let seg = text[start..].trim();
    if !seg.is_empty() && sents.len() < max_sents {
        sents.push(seg);
    }
    sents
}

#[inline]
fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = xs.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (m, 0.0);
    }
    let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n as f64;
    (m, v.sqrt())
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn stats_iqr_p9010_mad(xs: &[f64]) -> (f64, f64, f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let (m, sd) = mean_std(xs);
    if xs.len() < 2 {
        return (m, sd, 0.0, 0.0, 0.0);
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let iqr = quantile_sorted(&s, 0.75) - quantile_sorted(&s, 0.25);
    let p9010 = quantile_sorted(&s, 0.90) - quantile_sorted(&s, 0.10);
    let med = quantile_sorted(&s, 0.50);
    let mad = xs.iter().map(|x| (x - med).abs()).sum::<f64>() / xs.len() as f64;
    (m, sd, iqr, p9010, mad)
}

fn skew_kurt(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let (m, sd) = mean_std(xs);
    if sd < 1e-12 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / sd;
    let m3 = xs.iter().map(|x| ((x - m) * inv).powi(3)).sum::<f64>() / n as f64;
    let m4 = if n >= 4 {
        xs.iter().map(|x| ((x - m) * inv).powi(4)).sum::<f64>() / n as f64 - 3.0
    } else {
        0.0
    };
    (m3, m4)
}

fn lag_ac(xs: &[f64], lag: usize) -> f64 {
    let n = xs.len();
    if n <= lag + 1 {
        return 0.0;
    }
    let (m, sd) = mean_std(xs);
    let var = sd * sd;
    if var < 1e-12 {
        return 0.0;
    }
    let cnt = n - lag;
    let cov = (0..cnt).map(|i| (xs[i] - m) * (xs[i + lag] - m)).sum::<f64>() / cnt as f64;
    (cov / var).clamp(-5.0, 5.0)
}

fn norm_jump(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let (_, sd) = mean_std(xs);
    if sd < 1e-12 {
        return 0.0;
    }
    let j = (1..n).map(|i| (xs[i] - xs[i - 1]).abs()).sum::<f64>() / (n - 1) as f64;
    (j / sd).clamp(-5.0, 5.0)
}

fn hist_ent(counts: &[f64]) -> f64 {
    let s: f64 = counts.iter().sum();
    if s <= 0.0 {
        return 0.0;
    }
    counts
        .iter()
        .filter(|&&c| c > 0.0)
        .map(|&c| {
            let p = c / s;
            -p * p.ln()
        })
        .sum()
}

/// Pure-Rust LZ78 compressibility: `n_phrases / n_tokens` (lower = more repetitive/predictable).
fn lz78_ratio(seq: &[u8]) -> f64 {
    let n = seq.len();
    if n == 0 {
        return 0.0;
    }
    let mut dict: AHashMap<(u32, u8), u32> = AHashMap::with_capacity(n / 2 + 4);
    let mut next_id: u32 = 1;
    let mut node: u32 = 0;
    let mut phrases: usize = 0;
    for &sym in seq {
        if let Some(&id) = dict.get(&(node, sym)) {
            node = id;
        } else {
            dict.insert((node, sym), next_id);
            next_id = next_id.saturating_add(1);
            node = 0;
            phrases += 1;
        }
    }
    if node != 0 {
        phrases += 1;
    }
    phrases as f64 / n as f64
}

fn window_lz78_stats(seq: &[u8], win: usize, stride: usize) -> (f64, f64, f64) {
    let n = seq.len();
    if n < win {
        return (lz78_ratio(seq), 0.0, 0.0);
    }
    let mut rs = Vec::new();
    let mut i = 0;
    while i + win <= n {
        rs.push(lz78_ratio(&seq[i..i + win]));
        i += stride;
    }
    let (m, sd, iqr, _, _) = stats_iqr_p9010_mad(&rs);
    (m, sd, iqr)
}

fn stream_stats_25(seq: &[u8], sids: &[usize], out: &mut Vec<f64>) {
    let n = seq.len();
    if n < 3 {
        out.extend(std::iter::repeat(0.0).take(25));
        return;
    }
    let mut cnt: AHashMap<u8, usize> = AHashMap::new();
    for &x in seq {
        *cnt.entry(x).or_insert(0) += 1;
    }
    let v = cnt.len();
    let h1: f64 = cnt
        .values()
        .map(|&c| {
            let p = c as f64 / n as f64;
            -p * p.ln()
        })
        .sum();
    let h1_norm = h1 / (v as f64 + 1.0).ln();
    let u: Vec<f64> = seq.iter().map(|x| -((cnt[x] as f64) / n as f64).ln()).collect();
    let (um, us, ui, up, _) = stats_iqr_p9010_mad(&u);

    let mut bg: AHashMap<(u8, u8), usize> = AHashMap::new();
    for i in 0..(n - 1) {
        *bg.entry((seq[i], seq[i + 1])).or_insert(0) += 1;
    }
    let mut m1 = Vec::with_capacity(n - 1);
    let mut sm_map: AHashMap<usize, (f64, usize)> = AHashMap::new();
    for i in 0..(n - 1) {
        let val = -((bg[&(seq[i], seq[i + 1])] as f64) / (cnt[&seq[i]] as f64)).ln();
        m1.push(val);
        let e = sm_map.entry(sids[i + 1]).or_insert((0.0, 0));
        e.0 += val;
        e.1 += 1;
    }
    let (m1m, m1s, m1i, m1p, _) = stats_iqr_p9010_mad(&m1);
    let sm: Vec<f64> = sm_map.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
    let (_, sms, smi, _, smmad) = if sm.len() > 1 {
        stats_iqr_p9010_mad(&sm)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let mut tg: AHashMap<(u8, u8, u8), usize> = AHashMap::new();
    for i in 0..(n - 2) {
        *tg.entry((seq[i], seq[i + 1], seq[i + 2])).or_insert(0) += 1;
    }
    let m2: Vec<f64> = (0..(n - 2))
        .map(|i| -((tg[&(seq[i], seq[i + 1], seq[i + 2])] as f64) / (bg[&(seq[i], seq[i + 1])] as f64)).ln())
        .collect();
    let (m2m, m2s, m2i, m2p, _) = stats_iqr_p9010_mad(&m2);

    let mut last_pos: AHashMap<u8, usize> = AHashMap::new();
    let mut gaps: Vec<f64> = Vec::new();
    for (i, &x) in seq.iter().enumerate() {
        if let Some(&lp) = last_pos.get(&x) {
            gaps.push((i - lp) as f64);
        }
        last_pos.insert(x, i);
    }
    let (gm, gs, gi, _, _) = stats_iqr_p9010_mad(&gaps);
    let gcv = if !gaps.is_empty() { gs / (gm + 1e-6) } else { 0.0 };

    let zf = lz78_ratio(seq);
    let (zm, zs, zi) = window_lz78_stats(seq, 50, 25);

    out.extend_from_slice(&[
        h1, h1_norm, um, us, ui, up,
        m1m, m1s, m1i, m1p, sms, smmad, smi,
        m2m, m2s, m2i, m2p,
        gm, gs, gcv, gi,
        zf, zm, zs, zi,
    ]);
}

#[inline]
fn push_finite(out: &mut [f32], src: &[f64]) {
    for (dst, &v) in out.iter_mut().zip(src.iter()) {
        *dst = if v.is_finite() { v as f32 } else { 0.0 };
    }
}

fn extract_one(text: &str, max_sents: usize) -> ([f32; N_TRACK_A], [f32; N_TRACK_B_EN]) {
    let mut ta = [0.0f32; N_TRACK_A];
    let mut tb = [0.0f32; N_TRACK_B_EN];
    if text.is_empty() {
        return (ta, tb);
    }
    let cleaned: String = text.chars().filter(|&c| !is_zws(c)).collect();
    let raw_sents = split_sentences(&cleaned, max_sents);

    let mut parsed_sents: Vec<Vec<Tok<'_>>> = Vec::with_capacity(raw_sents.len());
    for s in raw_sents {
        let toks = tokenize_sentence(s);
        let nw = toks.iter().filter(|t| t.kind == TokKind::Word).count();
        if nw >= 3 {
            parsed_sents.push(toks);
        }
    }
    let n_s = parsed_sents.len();
    if n_s == 0 {
        return (ta, tb);
    }

    // F1 accumulators
    let mut f1_s_hists = [[0.0f64; 4]; 14];
    let mut f1_s_pos: [Vec<f64>; 14] = Default::default();
    let mut f1_c_hists = [[0.0f64; 4]; 5];
    let mut f1_c_pos: [Vec<f64>; 5] = Default::default();

    // F2 streams
    let mut wlen_stream: Vec<u8> = Vec::new();
    let mut shape_stream: Vec<u8> = Vec::new();
    let mut sids_all: Vec<usize> = Vec::new();
    let mut word_stream: Vec<String> = Vec::new();

    // F3 accumulators
    let mut sent_vecs: Vec<[f64; 14]> = Vec::with_capacity(n_s);
    let mut s_len = Vec::with_capacity(n_s);
    let mut s_cl = Vec::with_capacity(n_s);
    let mut s_mwlen = Vec::with_capacity(n_s);
    let mut s_comma = Vec::with_capacity(n_s);
    let mut clause_lens: Vec<f64> = Vec::new();
    let mut open_wb: Vec<u8> = Vec::with_capacity(n_s);
    let mut close_wb: Vec<u8> = Vec::with_capacity(n_s);
    let mut open_ic: Vec<f64> = Vec::with_capacity(n_s);
    let mut open_sh: Vec<f64> = Vec::with_capacity(n_s);
    let mut open_lg: Vec<f64> = Vec::with_capacity(n_s);
    let mut close_sh: Vec<f64> = Vec::with_capacity(n_s);
    let mut close_lg: Vec<f64> = Vec::with_capacity(n_s);

    // F5a accumulators
    let mut syl_stream: Vec<u8> = Vec::new();
    let mut syl_sids: Vec<usize> = Vec::new();
    let mut syl_mw = Vec::with_capacity(n_s);
    let mut syl_poly = Vec::with_capacity(n_s);
    let mut sdiv = Vec::with_capacity(n_s);
    let mut piat_dists: Vec<f64> = Vec::new();
    let mut piat_buckets: Vec<u8> = Vec::new();
    let mut dist_since_punct: usize = 0;

    // F4 + F5b accumulators (Track B EN)
    let mut f4_mat: Vec<[f64; 17]> = Vec::with_capacity(n_s);
    let mut f4_fw_stream: Vec<String> = Vec::new();
    let mut f4_fw_sids: Vec<usize> = Vec::new();
    let mut f4_fw_pos = [0.0f64; 4];
    let mut f4_dm_pos = [0.0f64; 4];
    let mut f4_openers: AHashMap<String, usize> = AHashMap::new();
    let mut f4_total_w = 0usize;
    let mut n_p1 = 0usize;
    let mut n_p2 = 0usize;
    let mut n_p3 = 0usize;
    let mut n_dm = 0usize;
    let mut n_hg = 0usize;
    let mut n_contr = 0usize;
    let mut n_passive = 0usize;
    let mut n_and = 0usize;
    let mut n_but = 0usize;
    let mut n_or = 0usize;
    let mut n_that = 0usize;
    let mut n_which = 0usize;
    let mut n_the = 0usize;
    let mut n_aan = 0usize;
    let mut n_of = 0usize;
    let mut n_to = 0usize;
    let mut n_in = 0usize;
    let mut s_open_the = 0usize;
    let mut s_open_and_but = 0usize;
    let mut c_open_to_of = 0usize;
    let mut c_late_is_are = 0usize;
    let mut n_clauses_tot = 0usize;

    let mut m_stream: Vec<u8> = Vec::new();
    let mut m_sids: Vec<usize> = Vec::new();
    let mut n_commas = 0usize;
    let mut n_periods = 0usize;
    let mut n_colons = 0usize;
    let mut n_semis = 0usize;
    let mut n_quotes = 0usize;
    let mut b_cc = 0usize;
    let mut b_ci = 0usize;
    let mut b_cp = 0usize;
    let mut b_od = 0usize;
    let mut b_oie = 0usize;
    let mut b_op = 0usize;
    let mut b_opr = 0usize;
    let mut b_precl = 0usize;
    let mut b_postcfw = 0usize;
    let mut b_prepl = 0usize;
    let mut b_preps = 0usize;
    let mut b_coln = 0usize;
    let mut b_semd = 0usize;
    let mut b_qv = 0usize;

    for (si, toks) in parsed_sents.iter().enumerate() {
        let nt = toks.len();
        let word_indices: Vec<usize> = toks
            .iter()
            .enumerate()
            .filter_map(|(ti, t)| if t.kind == TokKind::Word { Some(ti) } else { None })
            .collect();
        let nw = word_indices.len();
        let first_w_tok = &toks[word_indices[0]];
        let last_w_tok = &toks[word_indices[nw - 1]];

        s_len.push(nw as f64);
        let sum_wl: usize = word_indices.iter().map(|&i| toks[i].char_len).sum();
        s_mwlen.push(sum_wl as f64 / nw as f64);

        open_wb.push(first_w_tok.char_len.min(8) as u8);
        close_wb.push(last_w_tok.char_len.min(8) as u8);
        open_ic.push(if first_w_tok.is_initcap { 1.0 } else { 0.0 });
        open_sh.push(if first_w_tok.char_len <= 3 { 1.0 } else { 0.0 });
        open_lg.push(if first_w_tok.char_len >= 8 { 1.0 } else { 0.0 });
        close_sh.push(if last_w_tok.char_len <= 3 { 1.0 } else { 0.0 });
        close_lg.push(if last_w_tok.char_len >= 8 { 1.0 } else { 0.0 });

        let mut uniq_w: ahash::AHashSet<String> = ahash::AHashSet::with_capacity(nw);
        let mut syl_sum = 0usize;
        let mut syl_poly_c = 0usize;

        // Precompute folded lowercase for words in this sentence (used only by Track B)
        let mut folded_tok: Vec<String> = Vec::with_capacity(nt);
        for t in toks {
            if t.kind == TokKind::Word {
                folded_tok.push(fold_lower(t.raw));
            } else {
                folded_tok.push(String::new());
            }
        }

        // Clause split for F1 clause histograms & F3 clause_lens & F4 clause anchors
        let mut cstart = 0usize;
        for ti in 0..nt {
            let is_split = toks[ti].kind == TokKind::Punct
                && matches!(toks[ti].raw, "," | ";" | ":" | "—" | "–");
            if is_split || ti + 1 == nt {
                let cend = ti + 1;
                let cn = cend - cstart;
                let mut cw_pos: Vec<usize> = Vec::new();
                for j in cstart..cend {
                    if toks[j].kind == TokKind::Word {
                        cw_pos.push(j);
                    }
                }
                if !cw_pos.is_empty() {
                    clause_lens.push(cw_pos.len() as f64);
                    n_clauses_tot += 1;
                    let cf0 = folded_tok[cw_pos[0]].as_str();
                    if cf0 == "to" || cf0 == "of" {
                        c_open_to_of += 1;
                    }
                    if cw_pos.len() >= 2 {
                        let cfl = folded_tok[cw_pos[cw_pos.len() - 1]].as_str();
                        let cfl2 = folded_tok[cw_pos[cw_pos.len() - 2]].as_str();
                        if cfl == "is" || cfl == "are" || cfl2 == "is" || cfl2 == "are" {
                            c_late_is_are += 1;
                        }
                    }
                }
                let denom = if cn > 1 { (cn - 1) as f64 } else { 1.0 };
                for (off, j) in (cstart..cend).enumerate() {
                    let crp = off as f64 / denom;
                    let cb = ((crp * 4.0) as usize).min(3);
                    let t = &toks[j];
                    if t.kind == TokKind::Word {
                        if t.char_len <= 3 {
                            f1_c_hists[0][cb] += 1.0;
                            f1_c_pos[0].push(crp);
                        } else if t.char_len >= 8 {
                            f1_c_hists[1][cb] += 1.0;
                            f1_c_pos[1].push(crp);
                        }
                        if off > 0 && t.is_initcap {
                            f1_c_hists[4][cb] += 1.0;
                            f1_c_pos[4].push(crp);
                        }
                    } else if t.kind == TokKind::Punct {
                        if t.raw == "," {
                            f1_c_hists[2][cb] += 1.0;
                            f1_c_pos[2].push(crp);
                        } else if matches!(t.raw, "-" | "–" | "—") {
                            f1_c_hists[3][cb] += 1.0;
                            f1_c_pos[3].push(crp);
                        }
                    }
                }
                cstart = cend;
            }
        }

        // Main per-token pass
        let mut svec = [0.0f64; 14];
        let mut n_comma = 0usize;
        let mut n_cl = 1usize;
        let mut c_fw = 0usize;
        let mut c_pron = 0usize;
        let mut c_prep = 0usize;
        let mut c_aux = 0usize;
        let mut c_disc = 0usize;
        let mut c_hedge = 0usize;
        let mut c_sub = 0usize;
        let mut fw_rel_sum = 0.0f64;
        let mut fw_opener = 0.0f64;
        let mut suf_c = [0usize; 6];
        let mut prev_was_be = false;
        let mut w_idx = 0usize;

        let fw0 = folded_tok[word_indices[0]].as_str();
        if is_en_disc_formal(fw0) { b_od += 1; }
        if fw0.chars().count() >= 4 && (fw0.ends_with("ing") || fw0.ends_with("ed")) { b_oie += 1; }
        if is_en_pron(fw0) { b_op += 1; }
        if is_en_prep(fw0) { b_opr += 1; }

        let denom = if nt > 1 { (nt - 1) as f64 } else { 1.0 };
        for ti in 0..nt {
            let t = &toks[ti];
            let rp = ti as f64 / denom;
            let b = ((rp * 4.0) as usize).min(3);
            match t.kind {
                TokKind::Word => {
                    let wl = t.char_len;
                    wlen_stream.push(wl.min(8) as u8);
                    sids_all.push(si);

                    // Track A unicode lowercase (no confusable folding!)
                    let low_uni = t.raw.to_lowercase();
                    uniq_w.insert(low_uni.clone());
                    word_stream.push(low_uni);

                    let sc = count_vowel_clusters(t.raw);
                    syl_sum += sc;
                    if sc >= 3 { syl_poly_c += 1; }
                    syl_stream.push(sc.min(4) as u8);
                    syl_sids.push(si);
                    dist_since_punct += 1;

                    if t.is_upper {
                        shape_stream.push(4); // A
                        f1_s_hists[9][b] += 1.0;
                        f1_s_pos[9].push(rp);
                    } else if t.is_initcap {
                        shape_stream.push(3); // C
                        if ti > 0 {
                            f1_s_hists[8][b] += 1.0;
                            f1_s_pos[8].push(rp);
                            svec[11] += 1.0;
                        }
                    } else if wl <= 3 {
                        shape_stream.push(0); // S
                        f1_s_hists[11][b] += 1.0;
                        f1_s_pos[11].push(rp);
                    } else if wl <= 7 {
                        shape_stream.push(1); // M
                        f1_s_hists[12][b] += 1.0;
                        f1_s_pos[12].push(rp);
                    } else {
                        shape_stream.push(2); // L
                        f1_s_hists[13][b] += 1.0;
                        f1_s_pos[13].push(rp);
                    }
                    svec[wl.min(8) - 1] += 1.0;

                    // Track B EN closed-class & morph skeleton
                    let lf = folded_tok[ti].as_str();
                    m_stream.push(morph_class_id(lf));
                    m_sids.push(si);

                    f4_total_w += 1;
                    if t.raw.contains('\'') || t.raw.contains('’') { n_contr += 1; }
                    if prev_was_be && lf.ends_with("ed") && wl >= 4 { n_passive += 1; }
                    prev_was_be = is_en_be_aux(lf);
                    if is_en_pron1(lf) { n_p1 += 1; }
                    else if is_en_pron2(lf) { n_p2 += 1; }
                    else if is_en_pron3(lf) { n_p3 += 1; }
                    match lf {
                        "and" => n_and += 1,
                        "but" => n_but += 1,
                        "or" => n_or += 1,
                        "that" => n_that += 1,
                        "which" => n_which += 1,
                        "the" => n_the += 1,
                        "a" | "an" => n_aan += 1,
                        "of" => n_of += 1,
                        "to" => n_to += 1,
                        "in" => n_in += 1,
                        _ => {}
                    }
                    if w_idx == 0 {
                        if lf == "the" { s_open_the += 1; }
                        else if lf == "and" || lf == "but" { s_open_and_but += 1; }
                        let key = if is_en_fw(lf) { lf.to_string() } else { "<C>".to_string() };
                        *f4_openers.entry(key).or_insert(0) += 1;
                    }
                    if is_en_fw(lf) {
                        c_fw += 1;
                        fw_rel_sum += rp;
                        if w_idx == 0 { fw_opener = 1.0; }
                        f4_fw_stream.push(lf.to_string());
                        f4_fw_sids.push(si);
                        f4_fw_pos[b] += 1.0;
                    }
                    if is_en_pron(lf) { c_pron += 1; }
                    if is_en_prep(lf) { c_prep += 1; }
                    if is_en_aux(lf) { c_aux += 1; }
                    if is_en_disc_formal(lf) { c_disc += 1; n_dm += 1; f4_dm_pos[b] += 1.0; }
                    if is_en_hedge(lf) { c_hedge += 1; n_hg += 1; }
                    if is_en_conj_sub(lf) { c_sub += 1; }
                    if wl >= 4 {
                        if lf.ends_with("ing") { suf_c[0] += 1; }
                        else if lf.ends_with("ed") { suf_c[1] += 1; }
                        else if lf.ends_with("ly") { suf_c[2] += 1; }
                        else if lf.ends_with("tion") || lf.ends_with("sion") { suf_c[3] += 1; }
                        else if lf.ends_with("ment") || lf.ends_with("ness") || lf.ends_with("ity") { suf_c[4] += 1; }
                        else if lf.ends_with("ive") || lf.ends_with("ous") || lf.ends_with("al")
                            || lf.ends_with("ic") || lf.ends_with("able") || lf.ends_with("ful")
                        {
                            suf_c[5] += 1;
                        }
                    }
                    w_idx += 1;
                }
                TokKind::Digit => {
                    wlen_stream.push(9);
                    shape_stream.push(5); // D
                    sids_all.push(si);
                    f1_s_hists[10][b] += 1.0;
                    f1_s_pos[10].push(rp);
                    svec[12] += 1.0;
                    dist_since_punct += 1;
                    m_stream.push(10); // P
                    m_sids.push(si);
                    prev_was_be = false;
                }
                TokKind::Punct => {
                    prev_was_be = false;
                    if dist_since_punct > 0 {
                        piat_dists.push(dist_since_punct as f64);
                        piat_buckets.push(if dist_since_punct <= 4 {
                            0
                        } else if dist_since_punct <= 10 {
                            1
                        } else if dist_since_punct <= 20 {
                            2
                        } else {
                            3
                        });
                        dist_since_punct = 0;
                    }
                    m_stream.push(10); // P
                    m_sids.push(si);
                    if t.raw == "," {
                        wlen_stream.push(10);
                        shape_stream.push(6);
                        syl_stream.push(5);
                        f1_s_hists[0][b] += 1.0;
                        f1_s_pos[0].push(rp);
                        svec[8] += 1.0;
                        n_comma += 1;
                        n_cl += 1;
                        n_commas += 1;
                        if ti > 0 && toks[ti - 1].kind == TokKind::Word && toks[ti - 1].char_len >= 7 {
                            b_precl += 1;
                        }
                        if ti + 1 < nt && toks[ti + 1].kind == TokKind::Word {
                            let nf = folded_tok[ti + 1].as_str();
                            if is_en_conj_after_comma(nf) { b_cc += 1; }
                            if toks[ti + 1].char_len >= 4 && nf.ends_with("ing") { b_ci += 1; }
                            if is_en_prep(nf) { b_cp += 1; }
                            if is_en_fw(nf) { b_postcfw += 1; }
                        }
                    } else if matches!(t.raw, "." | "!" | "?" | "…") {
                        wlen_stream.push(11);
                        shape_stream.push(7);
                        syl_stream.push(6);
                        let ei = if t.raw == "." { 1 } else { 7 };
                        f1_s_hists[ei][b] += 1.0;
                        f1_s_pos[ei].push(rp);
                        svec[9] += 1.0;
                        n_periods += 1;
                        if ti > 0 && toks[ti - 1].kind == TokKind::Word {
                            let pl = toks[ti - 1].char_len;
                            if pl >= 7 { b_prepl += 1; } else if pl <= 4 { b_preps += 1; }
                        }
                    } else {
                        wlen_stream.push(12);
                        shape_stream.push(8);
                        syl_stream.push(7);
                        svec[10] += 1.0;
                        match t.raw {
                            ":" => {
                                f1_s_hists[2][b] += 1.0;
                                f1_s_pos[2].push(rp);
                                n_colons += 1;
                                if ti > 0 && toks[ti - 1].kind == TokKind::Word {
                                    let pf = folded_tok[ti - 1].as_str();
                                    if !is_en_fw(pf) && toks[ti - 1].char_len >= 4 { b_coln += 1; }
                                }
                            }
                            ";" => {
                                f1_s_hists[3][b] += 1.0;
                                f1_s_pos[3].push(rp);
                                n_cl += 1;
                                n_semis += 1;
                                if ti + 1 < nt && toks[ti + 1].kind == TokKind::Word && is_en_disc_formal(&folded_tok[ti + 1]) {
                                    b_semd += 1;
                                }
                            }
                            "-" | "–" | "—" => { f1_s_hists[4][b] += 1.0; f1_s_pos[4].push(rp); }
                            "(" | ")" | "[" | "]" => { f1_s_hists[5][b] += 1.0; f1_s_pos[5].push(rp); }
                            "\"" | "'" | "“" | "”" | "‘" | "’" => {
                                f1_s_hists[6][b] += 1.0;
                                f1_s_pos[6].push(rp);
                                svec[13] += 1.0;
                                if matches!(t.raw, "\"" | "“" | "”") {
                                    n_quotes += 1;
                                    if ti + 1 < nt && toks[ti + 1].kind == TokKind::Word && is_en_report_verb(&folded_tok[ti + 1]) {
                                        b_qv += 1;
                                    } else if ti + 2 < nt && toks[ti + 2].kind == TokKind::Word && is_en_report_verb(&folded_tok[ti + 2]) {
                                        b_qv += 1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    sids_all.push(si);
                    syl_sids.push(si);
                }
            }
        }

        sent_vecs.push(svec);
        s_cl.push(n_cl as f64);
        s_comma.push(n_comma as f64 / nw as f64);
        syl_mw.push(syl_sum as f64 / nw as f64);
        syl_poly.push(syl_poly_c as f64 / nw as f64);
        sdiv.push(uniq_w.len() as f64 / nw as f64);

        let inv_nw = 1.0 / nw as f64;
        f4_mat.push([
            if is_en_conj_coord(fw0) || is_en_conj_sub(fw0) || is_en_disc_formal(fw0) { 1.0 } else { 0.0 },
            if is_en_neg(fw0) { 1.0 } else { 0.0 },
            c_fw as f64 * inv_nw,
            c_pron as f64 * inv_nw,
            c_prep as f64 * inv_nw,
            c_aux as f64 * inv_nw,
            c_disc as f64 * inv_nw,
            c_hedge as f64 * inv_nw,
            if c_fw > 0 { fw_rel_sum / c_fw as f64 } else { 0.5 },
            fw_opener,
            c_sub as f64 * inv_nw,
            suf_c[0] as f64 * inv_nw,
            suf_c[1] as f64 * inv_nw,
            suf_c[2] as f64 * inv_nw,
            suf_c[3] as f64 * inv_nw,
            suf_c[4] as f64 * inv_nw,
            suf_c[5] as f64 * inv_nw,
        ]);
    }

    // ---------- Assemble Track A (278d) ----------
    let mut a = Vec::with_capacity(N_TRACK_A);

    // F1 (134d)
    for ei in 0..14 {
        let hs: f64 = f1_s_hists[ei].iter().sum();
        if hs > 0.0 {
            for b in 0..4 { a.push(f1_s_hists[ei][b] / hs); }
            a.push(hist_ent(&f1_s_hists[ei]));
        } else {
            a.extend_from_slice(&[0.0; 5]);
        }
        if !f1_s_pos[ei].is_empty() {
            let (m, s) = mean_std(&f1_s_pos[ei]);
            a.push(m); a.push(s);
        } else {
            a.push(0.5); a.push(0.0);
        }
    }
    for ei in 0..5 {
        let hs: f64 = f1_c_hists[ei].iter().sum();
        if hs > 0.0 {
            for b in 0..4 { a.push(f1_c_hists[ei][b] / hs); }
        } else {
            a.extend_from_slice(&[0.0; 4]);
        }
        if !f1_c_pos[ei].is_empty() {
            let (m, s) = mean_std(&f1_c_pos[ei]);
            a.push(m); a.push(s);
        } else {
            a.push(0.5); a.push(0.0);
        }
    }
    let cp = &f1_s_pos[0];
    let lp = &f1_s_pos[13];
    let sp = &f1_c_pos[0];
    let c_abs_mid = if !cp.is_empty() { cp.iter().map(|p| (p - 0.5).abs()).sum::<f64>() / cp.len() as f64 } else { 0.5 };
    let c_frac_mid = if !cp.is_empty() { cp.iter().filter(|&&p| (0.30..=0.65).contains(&p)).count() as f64 / cp.len() as f64 } else { 0.0 };
    let c_frac_late = if !cp.is_empty() { cp.iter().filter(|&&p| p > 0.75).count() as f64 / cp.len() as f64 } else { 0.0 };
    let l_frac_mid = if !lp.is_empty() { lp.iter().filter(|&&p| (0.25..=0.75).contains(&p)).count() as f64 / lp.len() as f64 } else { 0.0 };
    let l_mid_edge = if !lp.is_empty() { l_frac_mid - (1.0 - l_frac_mid) } else { 0.0 };
    let sh_frac_late = if !sp.is_empty() { sp.iter().filter(|&&p| p > 0.75).count() as f64 / sp.len() as f64 } else { 0.0 };
    a.extend_from_slice(&[c_abs_mid, c_frac_mid, c_frac_late, l_mid_edge, l_frac_mid, sh_frac_late]);

    // F2 (58d)
    stream_stats_25(&wlen_stream, &sids_all, &mut a);
    stream_stats_25(&shape_stream, &sids_all, &mut a);
    let nw_tot = word_stream.len();
    if nw_tot >= 2 {
        let mut wc: AHashMap<&str, usize> = AHashMap::new();
        for w in &word_stream { *wc.entry(w.as_str()).or_insert(0) += 1; }
        let v = wc.len();
        let h1: f64 = wc.values().map(|&c| { let p = c as f64 / nw_tot as f64; -p * p.ln() }).sum();
        let h1_n = h1 / (v as f64 + 1.0).ln();
        let ttr = v as f64 / nw_tot as f64;
        let hapax = wc.values().filter(|&&c| c == 1).count() as f64 / v.max(1) as f64;
        let m2: f64 = wc.values().map(|&c| (c * c) as f64).sum();
        let yk = 1e4 * (m2 - nw_tot as f64) / ((nw_tot * nw_tot).max(1) as f64);
        let wu: Vec<f64> = word_stream.iter().map(|w| -((wc[w.as_str()] as f64) / nw_tot as f64).ln()).collect();
        let (_, wus, wui, _, _) = stats_iqr_p9010_mad(&wu);
        let mut last_w: AHashMap<&str, usize> = AHashMap::new();
        let mut wg: Vec<f64> = Vec::new();
        for (i, w) in word_stream.iter().enumerate() {
            if let Some(&lp) = last_w.get(w.as_str()) { wg.push((i - lp) as f64); }
            last_w.insert(w.as_str(), i);
        }
        let (gm, gs, gi, _, _) = stats_iqr_p9010_mad(&wg);
        let gcv = if !wg.is_empty() { gs / (gm + 1e-6) } else { 0.0 };
        a.extend_from_slice(&[h1_n, ttr, hapax, yk, wus, wui, gcv, gi]);
    } else {
        a.extend_from_slice(&[0.0; 8]);
    }

    // F3 (48d)
    if n_s >= 2 {
        let normed: Vec<[f64; 14]> = sent_vecs
            .iter()
            .map(|sv| {
                let nrm = sv.iter().map(|x| x * x).sum::<f64>().sqrt();
                let inv = if nrm > 1e-12 { 1.0 / nrm } else { 0.0 };
                let mut o = [0.0; 14];
                for j in 0..14 { o[j] = sv[j] * inv; }
                o
            })
            .collect();
        let mut adj = Vec::with_capacity(n_s - 1);
        let mut tri = Vec::with_capacity(n_s * (n_s - 1) / 2);
        for i in 0..n_s {
            for j in (i + 1)..n_s {
                let mut dot = 0.0;
                for k in 0..14 { dot += normed[i][k] * normed[j][k]; }
                tri.push(dot);
                if j == i + 1 { adj.push(dot); }
            }
        }
        let (am, asd, aiq, _, _) = stats_iqr_p9010_mad(&adj);
        let mut adj_s = adj.clone();
        adj_s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let ap90 = quantile_sorted(&adj_s, 0.90);
        let (tm, tsd, _, _, _) = stats_iqr_p9010_mad(&tri);
        let mut tri_s = tri.clone();
        tri_s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let tp90 = quantile_sorted(&tri_s, 0.90);
        let gt85 = tri.iter().filter(|&&x| x > 0.85).count() as f64 / tri.len().max(1) as f64;
        a.extend_from_slice(&[am, asd, aiq, ap90, tm, tsd, tp90, gt85]);
    } else {
        a.extend_from_slice(&[0.0; 8]);
    }
    for arr in [&s_len, &s_cl, &s_mwlen, &s_comma] {
        if arr.len() >= 2 {
            let (sk, ku) = skew_kurt(arr);
            let (m, sd, iqr, p9010, _) = stats_iqr_p9010_mad(arr);
            a.extend_from_slice(&[sk, ku, iqr, p9010, sd / (m.abs() + 1e-6)]);
        } else {
            a.extend_from_slice(&[0.0; 5]);
        }
    }
    a.extend_from_slice(&[lag_ac(&s_len, 3), lag_ac(&s_len, 4), lag_ac(&s_mwlen, 3), lag_ac(&s_mwlen, 4)]);
    if clause_lens.len() >= 2 {
        let (m, sd, iqr, _, mad) = stats_iqr_p9010_mad(&clause_lens);
        let (sk, _) = skew_kurt(&clause_lens);
        a.extend_from_slice(&[m, sd, mad, iqr, sk, sd / (m + 1e-6), lag_ac(&clause_lens, 1), lag_ac(&clause_lens, 2), norm_jump(&clause_lens)]);
    } else {
        a.extend_from_slice(&[0.0; 9]);
    }
    let bin_ent = |vals: &[u8]| -> f64 {
        let mut c = [0.0f64; 9];
        for &v in vals { if (v as usize) < 9 { c[v as usize] += 1.0; } }
        hist_ent(&c)
    };
    a.extend_from_slice(&[
        bin_ent(&open_wb), bin_ent(&close_wb),
        if open_ic.len() >= 2 { mean_std(&open_ic).1 } else { 0.0 },
        if open_sh.len() >= 2 { mean_std(&open_sh).1 } else { 0.0 },
        if open_lg.len() >= 2 { mean_std(&open_lg).1 } else { 0.0 },
        if close_sh.len() >= 2 { mean_std(&close_sh).1 } else { 0.0 },
        if close_lg.len() >= 2 { mean_std(&close_lg).1 } else { 0.0 },
    ]);

    // F5a (38d)
    let nsy = syl_stream.len();
    if nsy >= 3 {
        let mut scnt: AHashMap<u8, usize> = AHashMap::new();
        for &x in &syl_stream { *scnt.entry(x).or_insert(0) += 1; }
        let v = scnt.len();
        let h1: f64 = scnt.values().map(|&c| { let p = c as f64 / nsy as f64; -p * p.ln() }).sum();
        let h1n = h1 / (v as f64 + 1.0).ln();
        let mut bg: AHashMap<(u8, u8), usize> = AHashMap::new();
        for i in 0..(nsy - 1) { *bg.entry((syl_stream[i], syl_stream[i + 1])).or_insert(0) += 1; }
        let mut m1 = Vec::with_capacity(nsy - 1);
        let mut sm_map: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for i in 0..(nsy - 1) {
            let val = -((bg[&(syl_stream[i], syl_stream[i + 1])] as f64) / (scnt[&syl_stream[i]] as f64)).ln();
            m1.push(val);
            let e = sm_map.entry(syl_sids[i + 1]).or_insert((0.0, 0));
            e.0 += val; e.1 += 1;
        }
        let (m1m, m1s, m1i, _, _) = stats_iqr_p9010_mad(&m1);
        let sm: Vec<f64> = sm_map.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
        let (_, sms, _, _, smmad) = if sm.len() > 1 { stats_iqr_p9010_mad(&sm) } else { (0.0, 0.0, 0.0, 0.0, 0.0) };
        let mut tg: AHashMap<(u8, u8, u8), usize> = AHashMap::new();
        for i in 0..(nsy - 2) { *tg.entry((syl_stream[i], syl_stream[i + 1], syl_stream[i + 2])).or_insert(0) += 1; }
        let m2: Vec<f64> = (0..(nsy - 2))
            .map(|i| -((tg[&(syl_stream[i], syl_stream[i + 1], syl_stream[i + 2])] as f64) / (bg[&(syl_stream[i], syl_stream[i + 1])] as f64)).ln())
            .collect();
        let (m2m, m2s, m2i, _, _) = stats_iqr_p9010_mad(&m2);
        a.extend_from_slice(&[h1, h1n, m1m, m1s, m1i, sms, smmad, m2m, m2s, m2i, lz78_ratio(&syl_stream)]);
    } else {
        a.extend_from_slice(&[0.0; 11]);
    }
    for arr in [&syl_mw, &syl_poly] {
        if n_s >= 5 {
            let (m, sd, _, _, mad) = stats_iqr_p9010_mad(arr);
            a.extend_from_slice(&[m, sd, mad, lag_ac(arr, 1), lag_ac(arr, 2), norm_jump(arr)]);
        } else {
            a.extend_from_slice(&[0.0; 6]);
        }
    }
    if piat_dists.len() >= 2 {
        let mut pc = [0.0f64; 4];
        for &b in &piat_buckets { pc[b as usize] += 1.0; }
        let ph1 = hist_ent(&pc);
        let mut pbg: AHashMap<(u8, u8), usize> = AHashMap::new();
        for i in 0..(piat_buckets.len() - 1) {
            *pbg.entry((piat_buckets[i], piat_buckets[i + 1])).or_insert(0) += 1;
        }
        let pm1: Vec<f64> = (0..(piat_buckets.len() - 1))
            .map(|i| -((pbg[&(piat_buckets[i], piat_buckets[i + 1])] as f64) / pc[piat_buckets[i] as usize]).ln())
            .collect();
        let (pm1m, pm1s, pm1i, _, _) = stats_iqr_p9010_mad(&pm1);
        let (pm, psd, piqr, _, pmad) = stats_iqr_p9010_mad(&piat_dists);
        a.extend_from_slice(&[ph1, pm1m, pm1s, pm1i, pm, psd, pmad, piqr, psd / (pm + 1e-6), lag_ac(&piat_dists, 1), norm_jump(&piat_dists)]);
    } else {
        a.extend_from_slice(&[0.0; 11]);
    }
    if n_s >= 5 {
        let (m, sd, _, _, mad) = stats_iqr_p9010_mad(&sdiv);
        a.extend_from_slice(&[m, sd, mad, norm_jump(&sdiv)]);
    } else {
        a.extend_from_slice(&[0.0; 4]);
    }

    // ---------- Assemble Track B EN (173d) ----------
    let mut b = Vec::with_capacity(N_TRACK_B_EN);

    // F4 (102d prosody)
    if n_s >= 5 {
        let mut cols = vec![Vec::with_capacity(n_s); 17];
        for row in &f4_mat {
            for j in 0..17 { cols[j].push(row[j]); }
        }
        let mut means = [0.0; 17];
        let mut stds = [0.0; 17];
        let mut mads = [0.0; 17];
        let mut l1s = [0.0; 17];
        let mut l2s = [0.0; 17];
        let mut jmps = [0.0; 17];
        for j in 0..17 {
            let (m, sd, _, _, mad) = stats_iqr_p9010_mad(&cols[j]);
            means[j] = m; stds[j] = sd; mads[j] = mad;
            l1s[j] = lag_ac(&cols[j], 1);
            l2s[j] = lag_ac(&cols[j], 2);
            jmps[j] = norm_jump(&cols[j]);
        }
        b.extend_from_slice(&means);
        b.extend_from_slice(&stds);
        b.extend_from_slice(&mads);
        b.extend_from_slice(&l1s);
        b.extend_from_slice(&l2s);
        b.extend_from_slice(&jmps);
    } else {
        b.extend_from_slice(&[0.0; 102]);
    }

    // F4 FW-only Markov-1/2 (9d)
    let nf = f4_fw_stream.len();
    if nf >= 3 {
        let mut fc: AHashMap<&str, usize> = AHashMap::new();
        for w in &f4_fw_stream { *fc.entry(w.as_str()).or_insert(0) += 1; }
        let mut fbg: AHashMap<(&str, &str), usize> = AHashMap::new();
        for i in 0..(nf - 1) { *fbg.entry((f4_fw_stream[i].as_str(), f4_fw_stream[i + 1].as_str())).or_insert(0) += 1; }
        let mut fm1 = Vec::with_capacity(nf - 1);
        let mut fsm: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for i in 0..(nf - 1) {
            let w0 = f4_fw_stream[i].as_str();
            let w1 = f4_fw_stream[i + 1].as_str();
            let val = -((fbg[&(w0, w1)] as f64) / (fc[w0] as f64)).ln();
            fm1.push(val);
            let e = fsm.entry(f4_fw_sids[i + 1]).or_insert((0.0, 0));
            e.0 += val; e.1 += 1;
        }
        let (fm1m, fm1s, fm1i, fm1p, _) = stats_iqr_p9010_mad(&fm1);
        let fsma: Vec<f64> = fsm.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
        let (_, fsms, _, _, fsmmad) = if fsma.len() > 1 { stats_iqr_p9010_mad(&fsma) } else { (0.0, 0.0, 0.0, 0.0, 0.0) };
        let mut ftg: AHashMap<(&str, &str, &str), usize> = AHashMap::new();
        for i in 0..(nf - 2) {
            *ftg.entry((f4_fw_stream[i].as_str(), f4_fw_stream[i + 1].as_str(), f4_fw_stream[i + 2].as_str())).or_insert(0) += 1;
        }
        let fm2: Vec<f64> = (0..(nf - 2))
            .map(|i| {
                let (w0, w1, w2) = (f4_fw_stream[i].as_str(), f4_fw_stream[i + 1].as_str(), f4_fw_stream[i + 2].as_str());
                -((ftg[&(w0, w1, w2)] as f64) / (fbg[&(w0, w1)] as f64)).ln()
            })
            .collect();
        let (fm2m, fm2s, fm2i, _, _) = stats_iqr_p9010_mad(&fm2);
        b.extend_from_slice(&[fm1m, fm1s, fm1i, fm1p, fsms, fsmmad, fm2m, fm2s, fm2i]);
    } else {
        b.extend_from_slice(&[0.0; 9]);
    }

    // F4 positional profiles (10d)
    for hh in [&f4_fw_pos, &f4_dm_pos] {
        let hs: f64 = hh.iter().sum();
        if hs > 0.0 {
            for k in 0..4 { b.push(hh[k] / hs); }
            b.push(hist_ent(hh));
        } else {
            b.extend_from_slice(&[0.0; 5]);
        }
    }

    // F4 simplexes & anchors (20d)
    let den = f4_total_w.max(1) as f64;
    let op_vals: Vec<f64> = f4_openers.values().map(|&c| c as f64).collect();
    let op_ent = if !op_vals.is_empty() { hist_ent(&op_vals) } else { 0.0 };
    b.extend_from_slice(&[
        s_open_the as f64 / n_s.max(1) as f64,
        s_open_and_but as f64 / n_s.max(1) as f64,
        c_open_to_of as f64 / n_clauses_tot.max(1) as f64,
        c_late_is_are as f64 / n_clauses_tot.max(1) as f64,
        op_ent,
        n_p1 as f64 / (n_p1 + n_p3).max(1) as f64,
        n_p1 as f64 / den, n_p2 as f64 / den, n_p3 as f64 / den,
        n_dm as f64 / (n_dm + n_hg).max(1) as f64,
        n_contr as f64 / den,
        n_passive as f64 / den,
        n_that as f64 / (n_that + n_which).max(1) as f64,
        n_and as f64 / (n_and + n_but + n_or).max(1) as f64,
        n_but as f64 / (n_and + n_but + n_or).max(1) as f64,
        n_or as f64 / (n_and + n_but + n_or).max(1) as f64,
        n_the as f64 / (n_the + n_aan).max(1) as f64,
        n_of as f64 / den, n_to as f64 / den, n_in as f64 / den,
    ]);

    // F5b (18d morph skeleton + 14d boundary ratios)
    let nm = m_stream.len();
    if nm >= 3 {
        let mut mc: AHashMap<u8, usize> = AHashMap::new();
        for &x in &m_stream { *mc.entry(x).or_insert(0) += 1; }
        let mv = mc.len();
        let mh1: f64 = mc.values().map(|&c| { let p = c as f64 / nm as f64; -p * p.ln() }).sum();
        let mh1n = mh1 / (mv as f64 + 1.0).ln();
        let mut mbg: AHashMap<(u8, u8), usize> = AHashMap::new();
        for i in 0..(nm - 1) { *mbg.entry((m_stream[i], m_stream[i + 1])).or_insert(0) += 1; }
        let mut mm1 = Vec::with_capacity(nm - 1);
        let mut msm: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for i in 0..(nm - 1) {
            let val = -((mbg[&(m_stream[i], m_stream[i + 1])] as f64) / (mc[&m_stream[i]] as f64)).ln();
            mm1.push(val);
            let e = msm.entry(m_sids[i + 1]).or_insert((0.0, 0));
            e.0 += val; e.1 += 1;
        }
        let (mm1m, mm1s, mm1i, mm1p, _) = stats_iqr_p9010_mad(&mm1);
        let msma: Vec<f64> = msm.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
        let (_, msms, _, _, msmmad) = if msma.len() > 1 { stats_iqr_p9010_mad(&msma) } else { (0.0, 0.0, 0.0, 0.0, 0.0) };
        let mut mtg: AHashMap<(u8, u8, u8), usize> = AHashMap::new();
        for i in 0..(nm - 2) { *mtg.entry((m_stream[i], m_stream[i + 1], m_stream[i + 2])).or_insert(0) += 1; }
        let mm2: Vec<f64> = (0..(nm - 2))
            .map(|i| -((mtg[&(m_stream[i], m_stream[i + 1], m_stream[i + 2])] as f64) / (mbg[&(m_stream[i], m_stream[i + 1])] as f64)).ln())
            .collect();
        let (mm2m, mm2s, mm2i, mm2p, _) = stats_iqr_p9010_mad(&mm2);
        let mut lp: AHashMap<u8, usize> = AHashMap::new();
        let mut gaps: Vec<f64> = Vec::new();
        for (i, &x) in m_stream.iter().enumerate() {
            if let Some(&prev) = lp.get(&x) { gaps.push((i - prev) as f64); }
            lp.insert(x, i);
        }
        let (gm, gs, _, _, _) = stats_iqr_p9010_mad(&gaps);
        let gcv = if !gaps.is_empty() { gs / (gm + 1e-6) } else { 0.0 };
        let zf = lz78_ratio(&m_stream);
        let (zm, zs, zi) = window_lz78_stats(&m_stream, 50, 25);
        b.extend_from_slice(&[mh1, mh1n, mm1m, mm1s, mm1i, mm1p, msms, msmmad, mm2m, mm2s, mm2i, mm2p, gm, gcv, zf, zm, zs, zi]);
    } else {
        b.extend_from_slice(&[0.0; 18]);
    }
    let dc = n_commas.max(1) as f64;
    let ds = n_s.max(1) as f64;
    let dp = n_periods.max(1) as f64;
    b.extend_from_slice(&[
        b_cc as f64 / dc, b_ci as f64 / dc, b_cp as f64 / dc,
        b_od as f64 / ds, b_oie as f64 / ds, b_op as f64 / ds, b_opr as f64 / ds,
        b_precl as f64 / dc, b_postcfw as f64 / dc,
        b_prepl as f64 / dp, b_preps as f64 / dp,
        b_coln as f64 / n_colons.max(1) as f64,
        b_semd as f64 / n_semis.max(1) as f64,
        b_qv as f64 / n_quotes.max(1) as f64,
    ]);

    debug_assert_eq!(a.len(), N_TRACK_A);
    debug_assert_eq!(b.len(), N_TRACK_B_EN);
    push_finite(&mut ta, &a);
    push_finite(&mut tb, &b);
    (ta, tb)
}

/// Extract zero-parameter AI-detection & structural-rhythm features.
///
/// Returns `(track_a: float32[N, 278], track_b_en: float32[N, 173])`.
/// `track_a` is strictly language-agnostic (zero words); `track_b_en` uses static
/// English closed-class lists with Cyrillic/Greek->Latin confusable folding.
/// Use `ai_distill_feature_names()` for exact column names.
#[pyfunction]
#[pyo3(signature = (texts, max_sents = 200))]
pub fn extract_ai_distill_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    max_sents: usize,
) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>) {
    let n = texts.len();
    let results: Vec<([f32; N_TRACK_A], [f32; N_TRACK_B_EN])> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_one(t.as_str(), max_sents))
            .collect()
    });
    let mut flat_a = Vec::with_capacity(n * N_TRACK_A);
    let mut flat_b = Vec::with_capacity(n * N_TRACK_B_EN);
    for (ta, tb) in results {
        flat_a.extend_from_slice(&ta);
        flat_b.extend_from_slice(&tb);
    }
    let arr_a = PyArray2::from_vec2(
        py,
        &flat_a.chunks_exact(N_TRACK_A).map(|c| c.to_vec()).collect::<Vec<_>>(),
    )
    .expect("track_a PyArray2");
    let arr_b = PyArray2::from_vec2(
        py,
        &flat_b.chunks_exact(N_TRACK_B_EN).map(|c| c.to_vec()).collect::<Vec<_>>(),
    )
    .expect("track_b PyArray2");
    (arr_a, arr_b)
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn shuffle_u8(seq: &mut [u8], state: &mut u64) {
    let n = seq.len();
    for i in (1..n).rev() {
        let j = (xorshift64(state) as usize) % (i + 1);
        seq.swap(i, j);
    }
}

#[inline]
fn shuffle_usize(seq: &mut [usize], state: &mut u64) {
    let n = seq.len();
    for i in (1..n).rev() {
        let j = (xorshift64(state) as usize) % (i + 1);
        seq.swap(i, j);
    }
}

fn m1_m2_gap_u8(seq: &[u8]) -> (f64, f64, f64, f64) {
    let n = seq.len();
    if n < 3 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut cnt: AHashMap<u8, usize> = AHashMap::new();
    for &x in seq {
        *cnt.entry(x).or_insert(0) += 1;
    }
    let mut bg: AHashMap<(u8, u8), usize> = AHashMap::new();
    for i in 0..(n - 1) {
        *bg.entry((seq[i], seq[i + 1])).or_insert(0) += 1;
    }
    let m1: Vec<f64> = (0..(n - 1))
        .map(|i| -((bg[&(seq[i], seq[i + 1])] as f64) / (cnt[&seq[i]] as f64)).ln())
        .collect();
    let (m1_mean, m1_std) = mean_std(&m1);
    let mut tg: AHashMap<(u8, u8, u8), usize> = AHashMap::new();
    for i in 0..(n - 2) {
        *tg.entry((seq[i], seq[i + 1], seq[i + 2])).or_insert(0) += 1;
    }
    let m2_mean = (0..(n - 2))
        .map(|i| -((tg[&(seq[i], seq[i + 1], seq[i + 2])] as f64) / (bg[&(seq[i], seq[i + 1])] as f64)).ln())
        .sum::<f64>()
        / (n - 2) as f64;
    let mut last_pos: AHashMap<u8, usize> = AHashMap::new();
    let mut gaps: Vec<f64> = Vec::new();
    for (i, &x) in seq.iter().enumerate() {
        if let Some(&lp) = last_pos.get(&x) {
            gaps.push((i - lp) as f64);
        }
        last_pos.insert(x, i);
    }
    let gcv = if !gaps.is_empty() {
        let (gm, gs) = mean_std(&gaps);
        gs / (gm + 1e-6)
    } else {
        0.0
    };
    (m1_mean, m1_std, m2_mean, gcv)
}

fn stream_excess(seq: &[u8], full5: bool, n_shuffles: usize, rng: &mut u64, out: &mut Vec<f64>) {
    let k_dim = if full5 { 5 } else { 3 };
    if seq.len() < 6 || n_shuffles == 0 {
        out.extend(std::iter::repeat(0.0).take(k_dim * 2));
        return;
    }
    let (rm1, rm1s, rm2, rgcv) = m1_m2_gap_u8(seq);
    let rlz = lz78_ratio(seq);
    let real = if full5 {
        vec![rm1, rm1s, rm2, rlz, rgcv]
    } else {
        vec![rm1, rm2, rlz]
    };
    let mut buf = seq.to_vec();
    let mut sums = vec![0.0f64; k_dim];
    let mut sqs = vec![0.0f64; k_dim];
    for _ in 0..n_shuffles {
        shuffle_u8(&mut buf, rng);
        let (sm1, sm1s, sm2, sgcv) = m1_m2_gap_u8(&buf);
        let slz = lz78_ratio(&buf);
        let sv = if full5 {
            [sm1, sm1s, sm2, slz, sgcv]
        } else {
            [sm1, sm2, slz, 0.0, 0.0]
        };
        for j in 0..k_dim {
            sums[j] += sv[j];
            sqs[j] += sv[j] * sv[j];
        }
    }
    let inv = 1.0 / n_shuffles as f64;
    for j in 0..k_dim {
        let mu = sums[j] * inv;
        let var = (sqs[j] * inv - mu * mu).max(0.0);
        let sd = var.sqrt() + 1e-4;
        let diff = real[j] - mu;
        out.push(diff);
        out.push((diff / sd).clamp(-8.0, 8.0));
    }
}

fn extract_shuffle_one(text: &str, max_sents: usize, n_shuffles: usize) -> [f32; N_SHUFFLE_EXCESS] {
    let mut out32 = [0.0f32; N_SHUFFLE_EXCESS];
    if text.is_empty() || n_shuffles == 0 {
        return out32;
    }
    let cleaned: String = text.chars().filter(|&c| !is_zws(c)).collect();
    let raw_sents = split_sentences(&cleaned, max_sents);

    let mut wlen_s: Vec<u8> = Vec::new();
    let mut shape_s: Vec<u8> = Vec::new();
    let mut syl_s: Vec<u8> = Vec::new();
    let mut sent_vecs: Vec<[f64; 14]> = Vec::new();
    let mut slen_arr: Vec<f64> = Vec::new();

    for s in raw_sents {
        let toks = tokenize_sentence(s);
        let nw = toks.iter().filter(|t| t.kind == TokKind::Word).count();
        if nw < 3 {
            continue;
        }
        let mut svec = [0.0f64; 14];
        for (ti, t) in toks.iter().enumerate() {
            match t.kind {
                TokKind::Word => {
                    let wl = t.char_len;
                    wlen_s.push(wl.min(8) as u8);
                    syl_s.push(count_vowel_clusters(t.raw).min(4) as u8);
                    if t.is_upper {
                        shape_s.push(4);
                    } else if t.is_initcap {
                        shape_s.push(3);
                        if ti > 0 { svec[11] += 1.0; }
                    } else if wl <= 3 {
                        shape_s.push(0);
                    } else if wl <= 7 {
                        shape_s.push(1);
                    } else {
                        shape_s.push(2);
                    }
                    svec[wl.min(8) - 1] += 1.0;
                }
                TokKind::Digit => {
                    wlen_s.push(9);
                    shape_s.push(5);
                    svec[12] += 1.0;
                }
                TokKind::Punct => {
                    if t.raw == "," {
                        wlen_s.push(10); shape_s.push(6); syl_s.push(5); svec[8] += 1.0;
                    } else if matches!(t.raw, "." | "!" | "?" | "…") {
                        wlen_s.push(11); shape_s.push(7); syl_s.push(6); svec[9] += 1.0;
                    } else {
                        wlen_s.push(12); shape_s.push(8); syl_s.push(7); svec[10] += 1.0;
                        if matches!(t.raw, "\"" | "“" | "”") { svec[13] += 1.0; }
                    }
                }
            }
        }
        sent_vecs.push(svec);
        slen_arr.push(nw as f64);
    }

    let mut out = Vec::with_capacity(N_SHUFFLE_EXCESS);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ 42u64;
    stream_excess(&wlen_s, true, n_shuffles, &mut rng, &mut out);
    stream_excess(&shape_s, true, n_shuffles, &mut rng, &mut out);
    stream_excess(&syl_s, false, n_shuffles, &mut rng, &mut out);

    let n_s = sent_vecs.len();
    if n_s >= 4 {
        let normed: Vec<[f64; 14]> = sent_vecs
            .iter()
            .map(|sv| {
                let nrm = sv.iter().map(|x| x * x).sum::<f64>().sqrt();
                let inv = if nrm > 1e-12 { 1.0 / nrm } else { 0.0 };
                let mut o = [0.0; 14];
                for j in 0..14 { o[j] = sv[j] * inv; }
                o
            })
            .collect();
        let dot = |i: usize, j: usize| -> f64 {
            let mut d = 0.0;
            for k in 0..14 { d += normed[i][k] * normed[j][k]; }
            d
        };
        let r_adj = (0..(n_s - 1)).map(|i| dot(i, i + 1)).sum::<f64>() / (n_s - 1) as f64;
        let (sl_m, sl_sd) = mean_std(&slen_arr);
        let var = sl_sd * sl_sd;
        let xc: Vec<f64> = slen_arr.iter().map(|&x| x - sl_m).collect();
        let r_l1 = if var > 1e-12 {
            (0..(n_s - 1)).map(|i| xc[i] * xc[i + 1]).sum::<f64>() / ((n_s - 1) as f64 * var)
        } else {
            0.0
        };
        let mut idx: Vec<usize> = (0..n_s).collect();
        let mut sa_s = 0.0; let mut sa_q = 0.0;
        let mut sl_s = 0.0; let mut sl_q = 0.0;
        for _ in 0..n_shuffles {
            shuffle_usize(&mut idx, &mut rng);
            let a = (0..(n_s - 1)).map(|i| dot(idx[i], idx[i + 1])).sum::<f64>() / (n_s - 1) as f64;
            let l = if var > 1e-12 {
                (0..(n_s - 1)).map(|i| xc[idx[i]] * xc[idx[i + 1]]).sum::<f64>() / ((n_s - 1) as f64 * var)
            } else {
                0.0
            };
            sa_s += a; sa_q += a * a;
            sl_s += l; sl_q += l * l;
        }
        let inv = 1.0 / n_shuffles as f64;
        let amu = sa_s * inv;
        let asd = (sa_q * inv - amu * amu).max(0.0).sqrt() + 1e-4;
        let lmu = sl_s * inv;
        let lsd = (sl_q * inv - lmu * lmu).max(0.0).sqrt() + 1e-4;
        out.extend_from_slice(&[
            r_adj - amu, ((r_adj - amu) / asd).clamp(-8.0, 8.0),
            r_l1 - lmu, ((r_l1 - lmu) / lsd).clamp(-8.0, 8.0),
        ]);
    } else {
        out.extend_from_slice(&[0.0; 4]);
    }
    debug_assert_eq!(out.len(), N_SHUFFLE_EXCESS);
    push_finite(&mut out32, &out);
    out32
}

/// Extract 30 seeded shuffle-null sequential excess features (`float32[N, 30]`).
///
/// Use `shuffle_excess_feature_names()` for exact column names.
#[pyfunction]
#[pyo3(signature = (texts, max_sents = 200, n_shuffles = 5))]
pub fn extract_shuffle_excess_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    max_sents: usize,
    n_shuffles: usize,
) -> Bound<'py, PyArray2<f32>> {
    let results: Vec<[f32; N_SHUFFLE_EXCESS]> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_shuffle_one(t.as_str(), max_sents, n_shuffles))
            .collect()
    });
    let rows: Vec<Vec<f32>> = results.iter().map(|r| r.to_vec()).collect();
    PyArray2::from_vec2(py, &rows).expect("shuffle_excess PyArray2")
}

/// Return `(track_a_names [278], track_b_en_names [173])` matching the exact
/// column layout of `extract_ai_distill_batch`.
#[pyfunction]
pub fn ai_distill_feature_names() -> (Vec<String>, Vec<String>) {
    let mut a = Vec::with_capacity(N_TRACK_A);
    // F1 sentence events (14 * 7 = 98d)
    for ei in 0..14 {
        for stat in ["bin0", "bin1", "bin2", "bin3", "ent", "mean", "std"] {
            a.push(format!("f1_pos_sent_e{ei}_{stat}"));
        }
    }
    // F1 clause events (5 * 6 = 30d)
    for ei in 0..5 {
        for stat in ["bin0", "bin1", "bin2", "bin3", "mean", "std"] {
            a.push(format!("f1_pos_clause_e{ei}_{stat}"));
        }
    }
    // F1 symmetry scalars (6d)
    for s in [
        "f1_comma_abs_mid",
        "f1_comma_frac_mid",
        "f1_comma_frac_late",
        "f1_long_mid_minus_edge",
        "f1_long_frac_mid",
        "f1_short_frac_late",
    ] {
        a.push(s.to_string());
    }
    // F2 stream stats (25d * 2 = 50d) + word burstiness (8d)
    let stream_cols = [
        "h1", "h1_norm", "uni_mean", "uni_std", "uni_iqr", "uni_p9010",
        "m1_mean", "m1_std", "m1_iqr", "m1_p9010", "sm1_std", "sm1_mad", "sm1_iqr",
        "m2_mean", "m2_std", "m2_iqr", "m2_p9010",
        "gap_mean", "gap_std", "gap_cv", "gap_iqr",
        "lz78_full", "lz78_win_mean", "lz78_win_std", "lz78_win_iqr",
    ];
    for pref in ["f2_wlen", "f2_shape"] {
        for c in stream_cols {
            a.push(format!("{pref}_{c}"));
        }
    }
    for s in [
        "f2_word_h1_norm", "f2_word_ttr", "f2_word_hapax", "f2_word_yules_k",
        "f2_word_uniq_std", "f2_word_uniq_iqr", "f2_word_gap_cv", "f2_word_gap_iqr",
    ] {
        a.push(s.to_string());
    }
    // F3 style clean (8 + 20 + 4 + 9 + 7 = 48d)
    for s in [
        "f3_ss_adj_mean", "f3_ss_adj_std", "f3_ss_adj_iqr", "f3_ss_adj_p9010",
        "f3_ss_tok_mean", "f3_ss_tok_std", "f3_ss_tok_p9010", "f3_ss_gt85",
    ] {
        a.push(s.to_string());
    }
    for ch in ["slen", "sclause", "smwlen", "scomma"] {
        for st in ["skew", "kurt", "iqr", "p9010", "cv"] {
            a.push(format!("f3_{ch}_{st}"));
        }
    }
    for s in [
        "f3_slen_lag3", "f3_slen_lag4", "f3_smwlen_lag3", "f3_smwlen_lag4",
    ] {
        a.push(s.to_string());
    }
    for st in ["mean", "std", "mad", "iqr", "skew", "cv", "lag1", "lag2", "jump"] {
        a.push(format!("f3_clause_len_{st}"));
    }
    for s in [
        "f3_open_wb_ent", "f3_close_wb_ent", "f3_open_initcap", "f3_open_short",
        "f3_open_long", "f3_close_short", "f3_close_long",
    ] {
        a.push(s.to_string());
    }
    // F5a struct rhythm (11 + 12 + 11 + 4 = 38d)
    for s in [
        "f5a_syl_h1", "f5a_syl_h1_norm", "f5a_syl_m1_mean", "f5a_syl_m1_std",
        "f5a_syl_m1_iqr", "f5a_syl_sm1_std", "f5a_syl_sm1_mad", "f5a_syl_m2_mean",
        "f5a_syl_m2_std", "f5a_syl_m2_iqr", "f5a_syl_lz78",
    ] {
        a.push(s.to_string());
    }
    for ch in ["syl_mean", "syl_poly"] {
        for st in ["mean", "std", "mad", "lag1", "lag2", "jump"] {
            a.push(format!("f5a_{ch}_{st}"));
        }
    }
    for s in [
        "f5a_piat_h1", "f5a_piat_m1_mean", "f5a_piat_m1_std", "f5a_piat_m1_iqr",
        "f5a_piat_dist_mean", "f5a_piat_dist_std", "f5a_piat_dist_mad",
        "f5a_piat_dist_iqr", "f5a_piat_dist_cv", "f5a_piat_dist_lag1",
        "f5a_piat_dist_jump",
    ] {
        a.push(s.to_string());
    }
    for st in ["mean", "std", "mad", "jump"] {
        a.push(format!("f5a_sent_div_{st}"));
    }

    let mut b = Vec::with_capacity(N_TRACK_B_EN);
    // F4 17x6 prosody+dynamics (102d)
    let f4_chans = [
        "article", "pron1", "pron2", "pron3", "prep", "conj_coord", "conj_sub",
        "be_aux", "aux", "neg", "disc_formal", "hedge", "fw_all",
        "passive", "contraction", "fw_opener", "sub_clause_rate",
    ];
    for st in ["mean", "std", "mad", "lag1", "lag2", "jump"] {
        for ch in f4_chans {
            b.push(format!("f4_en_{ch}_{st}"));
        }
    }
    // F4 FW-only Markov-1/2 (9d)
    for s in [
        "f4_en_fw_m1_mean", "f4_en_fw_m1_std", "f4_en_fw_m1_iqr", "f4_en_fw_m1_p9010",
        "f4_en_fw_sm1_std", "f4_en_fw_sm1_mad",
        "f4_en_fw_m2_mean", "f4_en_fw_m2_std", "f4_en_fw_m2_iqr",
    ] {
        b.push(s.to_string());
    }
    // F4 FW & DM positional profiles (10d)
    for pref in ["f4_en_fw_pos", "f4_en_dm_pos"] {
        for st in ["bin0", "bin1", "bin2", "bin3", "ent"] {
            b.push(format!("{pref}_{st}"));
        }
    }
    // F4 simplexes & anchors (20d)
    for s in [
        "f4_en_open_the", "f4_en_open_and_but", "f4_en_clause_open_to_of",
        "f4_en_clause_late_is_are", "f4_en_opener_ent",
        "f4_en_p1_vs_p3", "f4_en_p1_rate", "f4_en_p2_rate", "f4_en_p3_rate",
        "f4_en_dm_vs_hedge", "f4_en_contraction_rate", "f4_en_passive_rate",
        "f4_en_that_vs_which", "f4_en_and_simplex", "f4_en_but_simplex",
        "f4_en_or_simplex", "f4_en_the_vs_aan", "f4_en_of_rate",
        "f4_en_to_rate", "f4_en_in_rate",
    ] {
        b.push(s.to_string());
    }
    // F5b EN morph skeleton (18d) + boundary ratios (14d)
    for s in [
        "f5b_en_morph_h1", "f5b_en_morph_h1_norm", "f5b_en_morph_m1_mean",
        "f5b_en_morph_m1_std", "f5b_en_morph_m1_iqr", "f5b_en_morph_m1_p9010",
        "f5b_en_morph_sm1_std", "f5b_en_morph_sm1_mad", "f5b_en_morph_m2_mean",
        "f5b_en_morph_m2_std", "f5b_en_morph_m2_iqr", "f5b_en_morph_m2_p9010",
        "f5b_en_morph_gap_mean", "f5b_en_morph_gap_cv", "f5b_en_morph_lz78_full",
        "f5b_en_morph_lz78_win_mean", "f5b_en_morph_lz78_win_std",
        "f5b_en_morph_lz78_win_iqr",
    ] {
        b.push(s.to_string());
    }
    for s in [
        "f5b_en_bnd_comma_conj", "f5b_en_bnd_comma_ing", "f5b_en_bnd_comma_prep",
        "f5b_en_bnd_open_disc", "f5b_en_bnd_open_ing_ed", "f5b_en_bnd_open_prep",
        "f5b_en_bnd_open_pron", "f5b_en_bnd_pre_comma_long", "f5b_en_bnd_post_comma_fw",
        "f5b_en_bnd_pre_period_long", "f5b_en_bnd_pre_period_short",
        "f5b_en_bnd_colon_next", "f5b_en_bnd_semi_disc", "f5b_en_bnd_quote_verb",
    ] {
        b.push(s.to_string());
    }

    debug_assert_eq!(a.len(), N_TRACK_A);
    debug_assert_eq!(b.len(), N_TRACK_B_EN);
    (a, b)
}

/// Return the 30 feature names matching `extract_shuffle_excess_batch`.
#[pyfunction]
pub fn shuffle_excess_feature_names() -> Vec<String> {
    let mut out = Vec::with_capacity(N_SHUFFLE_EXCESS);
    for (stream, full5) in [("wlen", true), ("shape", true), ("syl", false)] {
        let metrics: &[&str] = if full5 {
            &["m1", "m1_std", "m2", "lz78", "gap_cv"]
        } else {
            &["m1", "m2", "lz78"]
        };
        for m in metrics {
            out.push(format!("shuf_{stream}_{m}_diff"));
            out.push(format!("shuf_{stream}_{m}_z"));
        }
    }
    for s in [
        "shuf_sent_adj_diff",
        "shuf_sent_adj_z",
        "shuf_sent_len_lag1_diff",
        "shuf_sent_len_lag1_z",
    ] {
        out.push(s.to_string());
    }
    debug_assert_eq!(out.len(), N_SHUFFLE_EXCESS);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ai_distill_name_lengths() {
        let (a, b) = ai_distill_feature_names();
        assert_eq!(a.len(), N_TRACK_A);
        assert_eq!(b.len(), N_TRACK_B_EN);
        let sh = shuffle_excess_feature_names();
        assert_eq!(sh.len(), N_SHUFFLE_EXCESS);
    }

    #[test]
    fn test_shuffle_excess_output_dim() {
        let sample = "First sentence has several clear words. Second sentence continues smoothly. Third sentence adds rhythm, variety, and pacing. Fourth sentence concludes the short test paragraph.";
        let out = extract_shuffle_one(sample, 50, 5);
        assert_eq!(out.len(), N_SHUFFLE_EXCESS);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_track_b_sl_output_and_names() {
        let names = ai_distill_sl_feature_names();
        assert_eq!(names.len(), N_TRACK_B_SL);
        let sample = "To je kratek slovenski testni stavek, ki vsebuje tipične veznike. Drugi stavek pač nadaljuje misel in dodaja ritem; vendar pa ostaja naraven. Tretji stavek sprašuje, ali je takšen slog mogoče prepoznati zgolj iz besednih oblik? Četrti stavek poudarja, da so členki, predlogi in pripone pomembni za zanesljivo oceno. Peti stavek seveda sklene kratko besedilo.";
        let out = extract_track_b_sl_one(sample, 50);
        assert_eq!(out.len(), N_TRACK_B_SL);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(out.iter().any(|&x| x != 0.0));
    }
}

// ============================================================================
// TrackB_SL (173d) — Zero-NLP Slovenian closed-class & morph-skeleton features
// ============================================================================

#[inline]
fn is_sl_clitic(w: &str) -> bool {
    matches!(
        w,
        "se" | "si" | "je" | "so" | "sem" | "smo" | "ste" | "sva" | "sta"
            | "bo" | "bodo" | "bomo" | "boste" | "bova" | "bosta" | "bi"
            | "ga" | "jo" | "ji" | "mu" | "ju" | "jih" | "jim"
            | "me" | "mi" | "te" | "ti" | "nas" | "nam" | "vas" | "vam"
            | "naj" | "pa" | "že" | "še"
    )
}

#[inline]
fn is_sl_pron1(w: &str) -> bool {
    matches!(
        w,
        "jaz" | "mene" | "meni" | "me" | "mi" | "mano" | "nas" | "nam" | "nami"
            | "moj" | "moja" | "moje" | "moji" | "mojih" | "mojega" | "mojem" | "mojo"
            | "naš" | "naša" | "naše" | "naši" | "naših" | "našega" | "našem" | "našo"
            | "midva" | "naju" | "nama"
    )
}

#[inline]
fn is_sl_pron2(w: &str) -> bool {
    matches!(
        w,
        "ti" | "tebe" | "tebi" | "te" | "tabo" | "vi" | "vas" | "vam" | "vami"
            | "tvoj" | "tvoja" | "tvoje" | "tvoji" | "vaš" | "vaša" | "vaše" | "vaši"
            | "vidva" | "vaju" | "vama"
    )
}

#[inline]
fn is_sl_pron3(w: &str) -> bool {
    matches!(
        w,
        "on" | "ona" | "ono" | "oni" | "one" | "njega" | "njemu" | "njim" | "njo" | "njej"
            | "njih" | "njimi" | "ga" | "jo" | "ji" | "mu" | "ju" | "jih" | "jim"
            | "njegov" | "njegova" | "njegovo" | "njegovi"
            | "njen" | "njena" | "njeno" | "njeni"
            | "njihov" | "njihova" | "njihovo" | "njihovi"
            | "svoj" | "svoja" | "svoje" | "svoji" | "svojem" | "svojega" | "svojo"
    )
}

#[inline]
fn is_sl_pron(w: &str) -> bool {
    is_sl_pron1(w)
        || is_sl_pron2(w)
        || is_sl_pron3(w)
        || matches!(
            w,
            "ta" | "to" | "te" | "ti" | "tega" | "tem" | "temu" | "temi" | "teh"
                | "tisti" | "tista" | "tisto" | "tistega" | "tistem" | "tistih"
                | "tak" | "taka" | "tako" | "takšen" | "takšna" | "takšno"
                | "vsak" | "vsaka" | "vsako" | "vsi" | "vse" | "vseh" | "vsem"
                | "nek" | "neka" | "neko" | "neki" | "nekaj" | "nekdo"
                | "kdo" | "kaj" | "kateri" | "katera" | "katero" | "katerih"
                | "kakšen" | "kakšna" | "kakšno"
        )
}

#[inline]
fn is_sl_prep(w: &str) -> bool {
    matches!(
        w,
        "v" | "na" | "za" | "z" | "s" | "od" | "do" | "po" | "pri" | "iz"
            | "med" | "pod" | "nad" | "ob" | "o" | "k" | "h" | "pred" | "brez"
            | "zaradi" | "proti" | "okoli" | "okrog" | "skozi" | "čez" | "poleg"
            | "kljub" | "glede" | "namesto" | "zoper" | "mimo" | "prek" | "preko"
            | "znotraj" | "zunaj" | "vzdolž" | "nasproti"
    )
}

#[inline]
fn is_sl_conj_coord(w: &str) -> bool {
    matches!(
        w,
        "in" | "ter" | "pa" | "ali" | "a" | "ampak" | "toda" | "vendar"
            | "temveč" | "marveč" | "niti" | "bodisi" | "oziroma"
    )
}

#[inline]
fn is_sl_conj_sub(w: &str) -> bool {
    matches!(
        w,
        "da" | "ki" | "ko" | "če" | "ker" | "saj" | "kot" | "kjer" | "čeprav"
            | "medtem" | "dokler" | "preden" | "kadar" | "kamor" | "čim"
            | "kakor" | "četudi" | "dasiravno" | "češ" | "naj" | "kajti"
    )
}

#[inline]
fn is_sl_neg(w: &str) -> bool {
    matches!(
        w,
        "ne" | "ni" | "nisem" | "nisi" | "nismo" | "niste" | "niso" | "nisva" | "nista"
            | "nebom" | "noben" | "nobena" | "nobeno" | "nobenega"
            | "nikoli" | "nikdar" | "nič" | "ničesar" | "nikjer" | "nihče" | "nikogar" | "niti"
    )
}

#[inline]
fn is_sl_disc_formal(w: &str) -> bool {
    matches!(
        w,
        "vendar" | "toda" | "zato" | "torej" | "namreč" | "hkrati" | "obenem"
            | "poleg" | "kljub" | "predvsem" | "zlasti" | "posebej" | "praviloma"
            | "bistveno" | "ključnega" | "ključni" | "ključno" | "pomembno"
            | "dejansko" | "navsezadnje" | "skratka" | "posledično" | "nadalje"
            | "dodatno" | "nasprotno" | "podobno" | "drugače" | "vsekakor"
            | "oziroma" | "sicer"
    )
}

#[inline]
fn is_sl_human_particle(w: &str) -> bool {
    matches!(
        w,
        "pač" | "češ" | "bržkone" | "bojda" | "zmeraj" | "sploh" | "pravzaprav"
            | "morda" | "seveda" | "kar" | "le" | "zgolj" | "morebiti" | "skorajda"
            | "recimo" | "mimogrede" | "očitno" | "kajpada" | "nemara" | "menda"
            | "nekako" | "malce" | "precej" | "zelo" | "res" | "celo" | "itak"
            | "bržčas" | "vendarle" | "vseeno"
    )
}

#[inline]
fn is_sl_archaic(w: &str) -> bool {
    matches!(
        w,
        "zavoljo" | "vselej" | "nikdar" | "tedaj" | "vnovič" | "zmerom"
            | "marveč" | "bodisi" | "dasiravno" | "četudi" | "kajti"
            | "temveč" | "bržčas" | "nemara" | "vendarle"
    )
}

#[inline]
fn is_sl_report_verb(w: &str) -> bool {
    matches!(
        w,
        "pravi" | "reče" | "dodaja" | "poudarja" | "meni" | "trdi" | "pojasnjuje"
            | "opozarja" | "zapiše" | "navaja" | "odgovarja" | "vpraša"
            | "dejal" | "dejala" | "rekel" | "rekla" | "dodal" | "dodala"
            | "poudaril" | "poudarila" | "menil" | "menila" | "zapisal" | "zapisala"
            | "pojasnil" | "pojasnila"
    )
}

#[inline]
fn is_sl_fw(w: &str) -> bool {
    is_sl_clitic(w)
        || is_sl_pron(w)
        || is_sl_prep(w)
        || is_sl_conj_coord(w)
        || is_sl_conj_sub(w)
        || is_sl_neg(w)
        || is_sl_disc_formal(w)
        || is_sl_human_particle(w)
        || is_sl_archaic(w)
        || matches!(
            w,
            "biti" | "bil" | "bila" | "bilo" | "bili" | "bile" | "tudi" | "samo"
                | "bolj" | "najbolj" | "manj" | "več" | "zelo" | "vedno" | "nikoli"
                | "tukaj" | "tu" | "tam" | "zdaj" | "sedaj" | "potem" | "nato"
                | "prej" | "potemtakem" | "kako" | "zakaj" | "kdaj" | "kje"
                | "kam" | "kod" | "kolikor" | "toliko" | "tako" | "kot" | "še"
                | "že" | "spet" | "znova" | "prav" | "ravno" | "skoraj" | "komaj" | "vsaj"
        )
}

#[inline]
fn sl_is_nom_abstr(w: &str, clen: usize) -> bool {
    clen >= 5
        && (w.ends_with("ost")
            || w.ends_with("osti")
            || w.ends_with("ostjo")
            || w.ends_with("stvo")
            || w.ends_with("stva")
            || w.ends_with("stvu")
            || w.ends_with("cija")
            || w.ends_with("cije")
            || w.ends_with("cijo")
            || w.ends_with("ciji")
            || w.ends_with("nje")
            || w.ends_with("nja")
            || w.ends_with("nju")
            || w.ends_with("njem"))
}

#[inline]
fn sl_is_adj_ski(w: &str, clen: usize) -> bool {
    clen >= 5
        && (w.ends_with("ski")
            || w.ends_with("ska")
            || w.ends_with("sko")
            || w.ends_with("ske")
            || w.ends_with("skih")
            || w.ends_with("skim")
            || w.ends_with("skega")
            || w.ends_with("skemu")
            || w.ends_with("čni")
            || w.ends_with("čna")
            || w.ends_with("čno")
            || w.ends_with("čne")
            || w.ends_with("čnih")
            || w.ends_with("čnega"))
}

#[inline]
fn sl_is_verb_inf(w: &str, clen: usize) -> bool {
    clen >= 4 && (w.ends_with("ti") || w.ends_with("či"))
}

#[inline]
fn sl_is_part_l(w: &str, clen: usize) -> bool {
    clen >= 4
        && (w.ends_with("al")
            || w.ends_with("el")
            || w.ends_with("il")
            || w.ends_with("ol")
            || w.ends_with("ul")
            || w.ends_with("la")
            || w.ends_with("lo")
            || w.ends_with("li")
            || w.ends_with("le"))
}

#[inline]
fn sl_is_case_obl(w: &str, clen: usize) -> bool {
    clen >= 4
        && (w.ends_with("ega")
            || w.ends_with("emu")
            || w.ends_with("ima")
            || w.ends_with("imi")
            || w.ends_with("oma")
            || w.ends_with("ih")
            || w.ends_with("im")
            || w.ends_with("em")
            || w.ends_with("om")
            || w.ends_with("ov")
            || w.ends_with("ev"))
}

#[inline]
fn sl_morph_class_id(low_fold: &str) -> u8 {
    if is_sl_fw(low_fold) {
        return 0;
    }
    let clen = low_fold.chars().count();
    if sl_is_nom_abstr(low_fold, clen) {
        return 1;
    }
    if sl_is_adj_ski(low_fold, clen) {
        return 2;
    }
    if sl_is_verb_inf(low_fold, clen) {
        return 3;
    }
    if sl_is_part_l(low_fold, clen) {
        return 4;
    }
    if sl_is_case_obl(low_fold, clen) {
        return 5;
    }
    if clen >= 4
        && (low_fold.ends_with("no")
            || low_fold.ends_with("ko")
            || low_fold.ends_with("je")
            || low_fold.ends_with("če"))
    {
        return 6;
    }
    if clen >= 4
        && (low_fold.ends_with('a')
            || low_fold.ends_with('e')
            || low_fold.ends_with('i')
            || low_fold.ends_with('o')
            || low_fold.ends_with('u'))
    {
        return 7;
    }
    if clen <= 5 { 8 } else { 9 }
}

pub(crate) fn extract_track_b_sl_one(text: &str, max_sents: usize) -> [f32; N_TRACK_B_SL] {
    let mut out32 = [0.0f32; N_TRACK_B_SL];
    if text.is_empty() {
        return out32;
    }
    let cleaned: String = text.chars().filter(|&c| !is_zws(c)).collect();
    let raw_sents = split_sentences(&cleaned, max_sents);

    let mut parsed_sents: Vec<Vec<Tok<'_>>> = Vec::with_capacity(raw_sents.len());
    for s in raw_sents {
        let toks = tokenize_sentence(s);
        let nw = toks.iter().filter(|t| t.kind == TokKind::Word).count();
        if nw >= 3 {
            parsed_sents.push(toks);
        }
    }
    let n_s = parsed_sents.len();
    if n_s == 0 {
        return out32;
    }

    let mut f4_mat: Vec<[f64; 17]> = Vec::with_capacity(n_s);
    let mut fw_stream: Vec<String> = Vec::new();
    let mut fw_sids: Vec<usize> = Vec::new();
    let mut fw_pos = [0.0f64; 4];
    let mut dm_pos = [0.0f64; 4];
    let mut openers: AHashMap<String, usize> = AHashMap::new();

    let mut total_w = 0usize;
    let mut n_p1 = 0usize;
    let mut n_p2 = 0usize;
    let mut n_p3 = 0usize;
    let mut n_dm = 0usize;
    let mut n_part = 0usize;
    let mut n_neg = 0usize;
    let mut n_se = 0usize;
    let mut n_je_so = 0usize;
    let mut n_pa = 0usize;
    let mut n_in = 0usize;
    let mut n_ter = 0usize;
    let mut n_vendar = 0usize;
    let mut n_ampak = 0usize;
    let mut n_toda = 0usize;
    let mut n_ker = 0usize;
    let mut n_saj = 0usize;
    let mut n_zgolj_le = 0usize;
    let mut n_samo = 0usize;

    let mut s_open_in_pa_a = 0usize;
    let mut s_open_da_ko_ce = 0usize;
    let mut c_open_ki_da = 0usize;
    let mut c_clitic_pos2 = 0usize;
    let mut n_clauses_tot = 0usize;

    let mut m_stream: Vec<u8> = Vec::new();
    let mut m_sids: Vec<usize> = Vec::new();
    let mut n_commas = 0usize;
    let mut n_periods = 0usize;
    let mut n_colons = 0usize;
    let mut n_semis = 0usize;
    let mut n_quotes = 0usize;

    let mut b_comma_ki_da = 0usize;
    let mut b_comma_coord = 0usize;
    let mut b_comma_prep = 0usize;
    let mut b_open_disc = 0usize;
    let mut b_open_part = 0usize;
    let mut b_open_pron = 0usize;
    let mut b_open_prep = 0usize;
    let mut b_pre_comma_long = 0usize;
    let mut b_post_comma_fw = 0usize;
    let mut b_pre_period_long = 0usize;
    let mut b_pre_period_short = 0usize;
    let mut b_colon_content = 0usize;
    let mut b_semi_disc = 0usize;
    let mut b_quote_report = 0usize;

    for (si, toks) in parsed_sents.iter().enumerate() {
        let nt = toks.len();
        let word_indices: Vec<usize> = toks
            .iter()
            .enumerate()
            .filter_map(|(ti, t)| if t.kind == TokKind::Word { Some(ti) } else { None })
            .collect();
        let nw = word_indices.len();
        let mut folded_tok: Vec<String> = Vec::with_capacity(nt);
        for t in toks {
            if t.kind == TokKind::Word {
                folded_tok.push(fold_lower(t.raw));
            } else {
                folded_tok.push(String::new());
            }
        }

        // Clause-level anchors
        let mut cstart = 0usize;
        for ti in 0..nt {
            let is_split = toks[ti].kind == TokKind::Punct
                && matches!(toks[ti].raw, "," | ";" | ":" | "—" | "–");
            if is_split || ti + 1 == nt {
                let cend = ti + 1;
                let mut cw_pos: Vec<usize> = Vec::new();
                for j in cstart..cend {
                    if toks[j].kind == TokKind::Word {
                        cw_pos.push(j);
                    }
                }
                if !cw_pos.is_empty() {
                    n_clauses_tot += 1;
                    let cf0 = folded_tok[cw_pos[0]].as_str();
                    if cf0 == "ki" || cf0 == "da" {
                        c_open_ki_da += 1;
                    }
                    if cw_pos.len() >= 2 && is_sl_clitic(folded_tok[cw_pos[1]].as_str()) {
                        c_clitic_pos2 += 1;
                    }
                }
                cstart = cend;
            }
        }

        let fw0 = folded_tok[word_indices[0]].as_str();
        if matches!(fw0, "in" | "pa" | "a") { s_open_in_pa_a += 1; }
        if matches!(fw0, "da" | "ko" | "če") { s_open_da_ko_ce += 1; }
        if is_sl_disc_formal(fw0) { b_open_disc += 1; }
        if is_sl_human_particle(fw0) { b_open_part += 1; }
        if is_sl_pron(fw0) { b_open_pron += 1; }
        if is_sl_prep(fw0) { b_open_prep += 1; }
        let op_key = if is_sl_fw(fw0) { fw0.to_string() } else { "<C>".to_string() };
        *openers.entry(op_key).or_insert(0) += 1;

        let mut c_fw = 0usize;
        let mut c_clitic = 0usize;
        let mut c_pron = 0usize;
        let mut c_prep = 0usize;
        let mut c_sub = 0usize;
        let mut c_disc = 0usize;
        let mut c_part = 0usize;
        let mut c_arch = 0usize;
        let mut fw_rel_sum = 0.0f64;
        let fw_opener = if is_sl_fw(fw0) { 1.0 } else { 0.0 };
        let mut suf_inf = 0usize;
        let mut suf_nom = 0usize;
        let mut suf_adj = 0usize;
        let mut suf_part_l = 0usize;
        let mut suf_obl = 0usize;

        let denom = if nt > 1 { (nt - 1) as f64 } else { 1.0 };
        for ti in 0..nt {
            let t = &toks[ti];
            let rp = ti as f64 / denom;
            let b = ((rp * 4.0) as usize).min(3);
            match t.kind {
                TokKind::Word => {
                    let lf = folded_tok[ti].as_str();
                    let wl = t.char_len;
                    m_stream.push(sl_morph_class_id(lf));
                    m_sids.push(si);

                    total_w += 1;
                    if is_sl_pron1(lf) { n_p1 += 1; }
                    else if is_sl_pron2(lf) { n_p2 += 1; }
                    else if is_sl_pron3(lf) { n_p3 += 1; }
                    if is_sl_neg(lf) { n_neg += 1; }
                    match lf {
                        "se" => n_se += 1,
                        "je" | "so" => n_je_so += 1,
                        "pa" => n_pa += 1,
                        "in" => n_in += 1,
                        "ter" => n_ter += 1,
                        "vendar" => n_vendar += 1,
                        "ampak" => n_ampak += 1,
                        "toda" => n_toda += 1,
                        "ker" => n_ker += 1,
                        "saj" => n_saj += 1,
                        "zgolj" | "le" => n_zgolj_le += 1,
                        "samo" => n_samo += 1,
                        _ => {}
                    }
                    if is_sl_fw(lf) {
                        c_fw += 1;
                        fw_rel_sum += rp;
                        fw_stream.push(lf.to_string());
                        fw_sids.push(si);
                        fw_pos[b] += 1.0;
                    }
                    if is_sl_clitic(lf) { c_clitic += 1; }
                    if is_sl_pron(lf) { c_pron += 1; }
                    if is_sl_prep(lf) { c_prep += 1; }
                    if is_sl_conj_sub(lf) { c_sub += 1; }
                    if is_sl_disc_formal(lf) {
                        c_disc += 1;
                        n_dm += 1;
                        dm_pos[b] += 1.0;
                    }
                    if is_sl_human_particle(lf) {
                        c_part += 1;
                        n_part += 1;
                    }
                    if is_sl_archaic(lf) { c_arch += 1; }

                    if !is_sl_fw(lf) {
                        if sl_is_nom_abstr(lf, wl) { suf_nom += 1; }
                        else if sl_is_adj_ski(lf, wl) { suf_adj += 1; }
                        else if sl_is_verb_inf(lf, wl) { suf_inf += 1; }
                        else if sl_is_part_l(lf, wl) { suf_part_l += 1; }
                        else if sl_is_case_obl(lf, wl) { suf_obl += 1; }
                    }
                }
                TokKind::Digit => {
                    m_stream.push(10);
                    m_sids.push(si);
                }
                TokKind::Punct => {
                    m_stream.push(10);
                    m_sids.push(si);
                    if t.raw == "," {
                        n_commas += 1;
                        if ti > 0 && toks[ti - 1].kind == TokKind::Word && toks[ti - 1].char_len >= 7 {
                            b_pre_comma_long += 1;
                        }
                        if ti + 1 < nt && toks[ti + 1].kind == TokKind::Word {
                            let nf = folded_tok[ti + 1].as_str();
                            if matches!(nf, "ki" | "da" | "ker" | "saj" | "ko" | "če" | "kjer" | "čeprav") {
                                b_comma_ki_da += 1;
                            }
                            if matches!(nf, "in" | "ter" | "pa" | "a" | "ali" | "ampak" | "toda" | "vendar" | "temveč") {
                                b_comma_coord += 1;
                            }
                            if is_sl_prep(nf) { b_comma_prep += 1; }
                            if is_sl_fw(nf) { b_post_comma_fw += 1; }
                        }
                    } else if matches!(t.raw, "." | "!" | "?" | "…") {
                        n_periods += 1;
                        if ti > 0 && toks[ti - 1].kind == TokKind::Word {
                            let pl = toks[ti - 1].char_len;
                            if pl >= 7 { b_pre_period_long += 1; }
                            else if pl <= 4 { b_pre_period_short += 1; }
                        }
                    } else if t.raw == ":" {
                        n_colons += 1;
                        if ti > 0 && toks[ti - 1].kind == TokKind::Word {
                            let pf = folded_tok[ti - 1].as_str();
                            if !is_sl_fw(pf) && toks[ti - 1].char_len >= 4 {
                                b_colon_content += 1;
                            }
                        }
                    } else if t.raw == ";" {
                        n_semis += 1;
                        if ti + 1 < nt
                            && toks[ti + 1].kind == TokKind::Word
                            && is_sl_disc_formal(folded_tok[ti + 1].as_str())
                        {
                            b_semi_disc += 1;
                        }
                    } else if matches!(t.raw, "\"" | "“" | "”" | "„" | "»" | "«") {
                        n_quotes += 1;
                        if ti + 1 < nt
                            && toks[ti + 1].kind == TokKind::Word
                            && is_sl_report_verb(folded_tok[ti + 1].as_str())
                        {
                            b_quote_report += 1;
                        } else if ti + 2 < nt
                            && toks[ti + 2].kind == TokKind::Word
                            && is_sl_report_verb(folded_tok[ti + 2].as_str())
                        {
                            b_quote_report += 1;
                        }
                    }
                }
            }
        }

        let inv_nw = 1.0 / nw as f64;
        f4_mat.push([
            if is_sl_conj_coord(fw0) || is_sl_conj_sub(fw0) || is_sl_disc_formal(fw0) { 1.0 } else { 0.0 },
            if is_sl_neg(fw0) { 1.0 } else { 0.0 },
            c_fw as f64 * inv_nw,
            c_clitic as f64 * inv_nw,
            c_pron as f64 * inv_nw,
            c_prep as f64 * inv_nw,
            c_sub as f64 * inv_nw,
            c_disc as f64 * inv_nw,
            c_part as f64 * inv_nw,
            c_arch as f64 * inv_nw,
            if c_fw > 0 { fw_rel_sum / c_fw as f64 } else { 0.5 },
            fw_opener,
            suf_inf as f64 * inv_nw,
            suf_nom as f64 * inv_nw,
            suf_adj as f64 * inv_nw,
            suf_part_l as f64 * inv_nw,
            suf_obl as f64 * inv_nw,
        ]);
    }

    let mut b = Vec::with_capacity(N_TRACK_B_SL);

    // 0..102: 17x6 prosody + dynamics
    if n_s >= 5 {
        let mut cols = vec![Vec::with_capacity(n_s); 17];
        for row in &f4_mat {
            for j in 0..17 { cols[j].push(row[j]); }
        }
        let mut means = [0.0; 17];
        let mut stds = [0.0; 17];
        let mut mads = [0.0; 17];
        let mut l1s = [0.0; 17];
        let mut l2s = [0.0; 17];
        let mut jmps = [0.0; 17];
        for j in 0..17 {
            let (m, sd, _, _, mad) = stats_iqr_p9010_mad(&cols[j]);
            means[j] = m; stds[j] = sd; mads[j] = mad;
            l1s[j] = lag_ac(&cols[j], 1);
            l2s[j] = lag_ac(&cols[j], 2);
            jmps[j] = norm_jump(&cols[j]);
        }
        b.extend_from_slice(&means);
        b.extend_from_slice(&stds);
        b.extend_from_slice(&mads);
        b.extend_from_slice(&l1s);
        b.extend_from_slice(&l2s);
        b.extend_from_slice(&jmps);
    } else {
        b.extend_from_slice(&[0.0; 102]);
    }

    // 102..111: SL FW-only Markov-1/2 (9d)
    let nf = fw_stream.len();
    if nf >= 3 {
        let mut fc: AHashMap<&str, usize> = AHashMap::new();
        for w in &fw_stream { *fc.entry(w.as_str()).or_insert(0) += 1; }
        let mut fbg: AHashMap<(&str, &str), usize> = AHashMap::new();
        for i in 0..(nf - 1) { *fbg.entry((fw_stream[i].as_str(), fw_stream[i + 1].as_str())).or_insert(0) += 1; }
        let mut fm1 = Vec::with_capacity(nf - 1);
        let mut fsm: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for i in 0..(nf - 1) {
            let w0 = fw_stream[i].as_str();
            let w1 = fw_stream[i + 1].as_str();
            let val = -((fbg[&(w0, w1)] as f64) / (fc[w0] as f64)).ln();
            fm1.push(val);
            let e = fsm.entry(fw_sids[i + 1]).or_insert((0.0, 0));
            e.0 += val; e.1 += 1;
        }
        let (fm1m, fm1s, fm1i, fm1p, _) = stats_iqr_p9010_mad(&fm1);
        let fsma: Vec<f64> = fsm.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
        let (_, fsms, _, _, fsmmad) = if fsma.len() > 1 { stats_iqr_p9010_mad(&fsma) } else { (0.0, 0.0, 0.0, 0.0, 0.0) };
        let mut ftg: AHashMap<(&str, &str, &str), usize> = AHashMap::new();
        for i in 0..(nf - 2) {
            *ftg.entry((fw_stream[i].as_str(), fw_stream[i + 1].as_str(), fw_stream[i + 2].as_str())).or_insert(0) += 1;
        }
        let fm2: Vec<f64> = (0..(nf - 2))
            .map(|i| {
                let (w0, w1, w2) = (fw_stream[i].as_str(), fw_stream[i + 1].as_str(), fw_stream[i + 2].as_str());
                -((ftg[&(w0, w1, w2)] as f64) / (fbg[&(w0, w1)] as f64)).ln()
            })
            .collect();
        let (fm2m, fm2s, fm2i, _, _) = stats_iqr_p9010_mad(&fm2);
        b.extend_from_slice(&[fm1m, fm1s, fm1i, fm1p, fsms, fsmmad, fm2m, fm2s, fm2i]);
    } else {
        b.extend_from_slice(&[0.0; 9]);
    }

    // 111..121: FW & DM positional profiles (10d)
    for hh in [&fw_pos, &dm_pos] {
        let hs: f64 = hh.iter().sum();
        if hs > 0.0 {
            for k in 0..4 { b.push(hh[k] / hs); }
            b.push(hist_ent(hh));
        } else {
            b.extend_from_slice(&[0.0; 5]);
        }
    }

    // 121..141: 20 SL closed-class simplexes & anchors
    let den = total_w.max(1) as f64;
    let op_vals: Vec<f64> = openers.values().map(|&c| c as f64).collect();
    let op_ent = if !op_vals.is_empty() { hist_ent(&op_vals) } else { 0.0 };
    let v_sum = (n_vendar + n_ampak + n_toda).max(1) as f64;
    b.extend_from_slice(&[
        s_open_in_pa_a as f64 / n_s.max(1) as f64,
        s_open_da_ko_ce as f64 / n_s.max(1) as f64,
        c_open_ki_da as f64 / n_clauses_tot.max(1) as f64,
        c_clitic_pos2 as f64 / n_clauses_tot.max(1) as f64,
        op_ent,
        n_p1 as f64 / (n_p1 + n_p3).max(1) as f64,
        n_p1 as f64 / den,
        n_p2 as f64 / den,
        n_p3 as f64 / den,
        n_dm as f64 / (n_dm + n_part).max(1) as f64,
        n_se as f64 / den,
        n_je_so as f64 / den,
        n_pa as f64 / den,
        n_ter as f64 / (n_ter + n_in).max(1) as f64,
        n_vendar as f64 / v_sum,
        n_ampak as f64 / v_sum,
        n_toda as f64 / v_sum,
        n_saj as f64 / (n_saj + n_ker).max(1) as f64,
        n_zgolj_le as f64 / (n_zgolj_le + n_samo).max(1) as f64,
        n_neg as f64 / den,
    ]);

    // 141..159: 11-class SL morph skeleton (18d)
    let nm = m_stream.len();
    if nm >= 3 {
        let mut mc: AHashMap<u8, usize> = AHashMap::new();
        for &x in &m_stream { *mc.entry(x).or_insert(0) += 1; }
        let mv = mc.len();
        let mh1: f64 = mc.values().map(|&c| { let p = c as f64 / nm as f64; -p * p.ln() }).sum();
        let mh1n = mh1 / (mv as f64 + 1.0).ln();
        let mut mbg: AHashMap<(u8, u8), usize> = AHashMap::new();
        for i in 0..(nm - 1) { *mbg.entry((m_stream[i], m_stream[i + 1])).or_insert(0) += 1; }
        let mut mm1 = Vec::with_capacity(nm - 1);
        let mut msm: AHashMap<usize, (f64, usize)> = AHashMap::new();
        for i in 0..(nm - 1) {
            let val = -((mbg[&(m_stream[i], m_stream[i + 1])] as f64) / (mc[&m_stream[i]] as f64)).ln();
            mm1.push(val);
            let e = msm.entry(m_sids[i + 1]).or_insert((0.0, 0));
            e.0 += val; e.1 += 1;
        }
        let (mm1m, mm1s, mm1i, mm1p, _) = stats_iqr_p9010_mad(&mm1);
        let msma: Vec<f64> = msm.values().filter(|v| v.1 > 0).map(|v| v.0 / v.1 as f64).collect();
        let (_, msms, _, _, msmmad) = if msma.len() > 1 { stats_iqr_p9010_mad(&msma) } else { (0.0, 0.0, 0.0, 0.0, 0.0) };
        let mut mtg: AHashMap<(u8, u8, u8), usize> = AHashMap::new();
        for i in 0..(nm - 2) { *mtg.entry((m_stream[i], m_stream[i + 1], m_stream[i + 2])).or_insert(0) += 1; }
        let mm2: Vec<f64> = (0..(nm - 2))
            .map(|i| -((mtg[&(m_stream[i], m_stream[i + 1], m_stream[i + 2])] as f64) / (mbg[&(m_stream[i], m_stream[i + 1])] as f64)).ln())
            .collect();
        let (mm2m, mm2s, mm2i, mm2p, _) = stats_iqr_p9010_mad(&mm2);
        let mut lp: AHashMap<u8, usize> = AHashMap::new();
        let mut gaps: Vec<f64> = Vec::new();
        for (i, &x) in m_stream.iter().enumerate() {
            if let Some(&prev) = lp.get(&x) { gaps.push((i - prev) as f64); }
            lp.insert(x, i);
        }
        let (gm, gs, _, _, _) = stats_iqr_p9010_mad(&gaps);
        let gcv = if !gaps.is_empty() { gs / (gm + 1e-6) } else { 0.0 };
        let zf = lz78_ratio(&m_stream);
        let (zm, zs, zi) = window_lz78_stats(&m_stream, 50, 25);
        b.extend_from_slice(&[mh1, mh1n, mm1m, mm1s, mm1i, mm1p, msms, msmmad, mm2m, mm2s, mm2i, mm2p, gm, gcv, zf, zm, zs, zi]);
    } else {
        b.extend_from_slice(&[0.0; 18]);
    }

    // 159..173: 14 SL punctuation-anchored syntactic boundary ratios
    let dc = n_commas.max(1) as f64;
    let ds = n_s.max(1) as f64;
    let dp = n_periods.max(1) as f64;
    b.extend_from_slice(&[
        b_comma_ki_da as f64 / dc,
        b_comma_coord as f64 / dc,
        b_comma_prep as f64 / dc,
        b_open_disc as f64 / ds,
        b_open_part as f64 / ds,
        b_open_pron as f64 / ds,
        b_open_prep as f64 / ds,
        b_pre_comma_long as f64 / dc,
        b_post_comma_fw as f64 / dc,
        b_pre_period_long as f64 / dp,
        b_pre_period_short as f64 / dp,
        b_colon_content as f64 / n_colons.max(1) as f64,
        b_semi_disc as f64 / n_semis.max(1) as f64,
        b_quote_report as f64 / n_quotes.max(1) as f64,
    ]);

    debug_assert_eq!(b.len(), N_TRACK_B_SL);
    push_finite(&mut out32, &b);
    out32
}

/// Extract zero-parameter Slovenian AI-detection features (`track_b_sl: float32[N, 173]`).
///
/// Uses static Slovenian closed-class function-word/particle/suffix lists with
/// Cyrillic/Greek->Latin confusable folding and zero learned weights.
/// Use `ai_distill_sl_feature_names()` for exact column names.
#[pyfunction]
#[pyo3(signature = (texts, max_sents = 200))]
pub fn extract_ai_distill_sl_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    max_sents: usize,
) -> Bound<'py, PyArray2<f32>> {
    let results: Vec<[f32; N_TRACK_B_SL]> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_track_b_sl_one(t.as_str(), max_sents))
            .collect()
    });
    let rows: Vec<Vec<f32>> = results.iter().map(|r| r.to_vec()).collect();
    PyArray2::from_vec2(py, &rows).expect("track_b_sl PyArray2")
}

/// Return the 173 feature names matching `extract_ai_distill_sl_batch`.
#[pyfunction]
pub fn ai_distill_sl_feature_names() -> Vec<String> {
    let mut b = Vec::with_capacity(N_TRACK_B_SL);
    let f4_chans = [
        "open_conn", "open_neg", "fw_rate", "clitic_rate", "pron_rate",
        "prep_rate", "sub_rate", "disc_formal_rate", "human_particle_rate",
        "archaic_rate", "fw_rel_mean", "fw_opener", "suf_verb_inf",
        "suf_nom_abstr", "suf_adj_ski", "suf_part_l", "suf_case_obl",
    ];
    for st in ["mean", "std", "mad", "lag1", "lag2", "jump"] {
        for ch in f4_chans {
            b.push(format!("f4_sl_{ch}_{st}"));
        }
    }
    for s in [
        "f4_sl_fw_m1_mean", "f4_sl_fw_m1_std", "f4_sl_fw_m1_iqr", "f4_sl_fw_m1_p9010",
        "f4_sl_fw_sm1_std", "f4_sl_fw_sm1_mad",
        "f4_sl_fw_m2_mean", "f4_sl_fw_m2_std", "f4_sl_fw_m2_iqr",
    ] {
        b.push(s.to_string());
    }
    for pref in ["f4_sl_fw_pos", "f4_sl_dm_pos"] {
        for st in ["bin0", "bin1", "bin2", "bin3", "ent"] {
            b.push(format!("{pref}_{st}"));
        }
    }
    for s in [
        "f4_sl_open_in_pa_a", "f4_sl_open_da_ko_ce", "f4_sl_clause_open_ki_da",
        "f4_sl_clause_clitic_pos2", "f4_sl_opener_ent",
        "f4_sl_p1_vs_p3", "f4_sl_p1_rate", "f4_sl_p2_rate", "f4_sl_p3_rate",
        "f4_sl_dm_vs_particle", "f4_sl_se_rate", "f4_sl_je_so_rate",
        "f4_sl_pa_rate", "f4_sl_ter_vs_in",
        "f4_sl_vendar_simplex", "f4_sl_ampak_simplex", "f4_sl_toda_simplex",
        "f4_sl_saj_vs_ker", "f4_sl_zgolj_le_vs_samo", "f4_sl_neg_rate",
    ] {
        b.push(s.to_string());
    }
    for s in [
        "f5b_sl_morph_h1", "f5b_sl_morph_h1_norm", "f5b_sl_morph_m1_mean",
        "f5b_sl_morph_m1_std", "f5b_sl_morph_m1_iqr", "f5b_sl_morph_m1_p9010",
        "f5b_sl_morph_sm1_std", "f5b_sl_morph_sm1_mad", "f5b_sl_morph_m2_mean",
        "f5b_sl_morph_m2_std", "f5b_sl_morph_m2_iqr", "f5b_sl_morph_m2_p9010",
        "f5b_sl_morph_gap_mean", "f5b_sl_morph_gap_cv", "f5b_sl_morph_lz78_full",
        "f5b_sl_morph_lz78_win_mean", "f5b_sl_morph_lz78_win_std",
        "f5b_sl_morph_lz78_win_iqr",
    ] {
        b.push(s.to_string());
    }
    for s in [
        "f5b_sl_bnd_comma_ki_da", "f5b_sl_bnd_comma_coord", "f5b_sl_bnd_comma_prep",
        "f5b_sl_bnd_open_disc", "f5b_sl_bnd_open_part", "f5b_sl_bnd_open_pron",
        "f5b_sl_bnd_open_prep", "f5b_sl_bnd_pre_comma_long", "f5b_sl_bnd_post_comma_fw",
        "f5b_sl_bnd_pre_period_long", "f5b_sl_bnd_pre_period_short",
        "f5b_sl_bnd_colon_content", "f5b_sl_bnd_semi_disc", "f5b_sl_bnd_quote_report",
    ] {
        b.push(s.to_string());
    }
    debug_assert_eq!(b.len(), N_TRACK_B_SL);
    b
}
