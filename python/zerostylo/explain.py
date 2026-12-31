"""Model-free, deterministic stylometric explainability utilities (NumPy-only).

Provides:
- ``compute_conflict_score``: Per-feature Conflict Score ``C = sum(|s_i|) / (|sum(s_i)| + eps)``
  and consensus ratio, optionally broken down per feature block.
- ``describe_feature``: Deterministic plain-language decoder for dense stats,
  prosody channels, structural/AI-detection features, and positional tokens.
- ``explain_pair``: Exact additive per-feature attribution for cosine or L1
  comparisons with supporting markers, diverging markers, and Conflict Score ``C``.
- ``explain_outliers``: Sentence-level anomaly tracing from ``extract_sentence_frames``
  pointing directly to ``text[start:end]`` character spans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

_DENSE_LABELS: dict[str, tuple[str, str]] = {
    "mattr_100": ("Higher lexical diversity (MATTR-100)", "Lower lexical diversity (MATTR-100)"),
    "yules_k": ("Higher vocabulary repetition (Yule's K)", "Lower vocabulary repetition (Yule's K)"),
    "hapax_ratio": ("More once-used words (hapax ratio)", "Fewer once-used words (hapax ratio)"),
    "fw_density": ("Higher function-word density", "Lower function-word density"),
    "inv_density": ("Higher invariable/discourse-word density", "Lower invariable/discourse-word density"),
    "wlen_1": ("More 1-letter words", "Fewer 1-letter words"),
    "wlen_2": ("More 2-letter words", "Fewer 2-letter words"),
    "wlen_3": ("More 3-letter words", "Fewer 3-letter words"),
    "wlen_4": ("More 4-letter words", "Fewer 4-letter words"),
    "wlen_5": ("More 5-letter words", "Fewer 5-letter words"),
    "wlen_6": ("More 6-letter words", "Fewer 6-letter words"),
    "wlen_7": ("More 7-letter words", "Fewer 7-letter words"),
    "wlen_8plus": ("More long words (8+ letters)", "Fewer long words (8+ letters)"),
    "mean_wlen": ("Longer average word length", "Shorter average word length"),
    "std_wlen": ("Wider word-length spread", "Narrower word-length spread"),
    "clause_mean": ("Longer average clauses", "Shorter average clauses"),
    "clause_median": ("Longer median clauses", "Shorter median clauses"),
    "clause_iqr": ("More variable clause lengths", "More uniform clause lengths"),
    "rate_comma": ("Higher comma rate", "Lower comma rate"),
    "rate_period": ("Higher period rate", "Lower period rate"),
    "rate_excl": ("More exclamation marks (!)", "Fewer exclamation marks (!)"),
    "rate_quest": ("More question marks (?)", "Fewer question marks (?)"),
    "rate_ellipsis": ("More ellipses (...)", "Fewer ellipses (...)"),
    "diacritic_c": ("Higher preservation of 'č'", "Lower preservation of 'č'"),
    "diacritic_s": ("Higher preservation of 'š'", "Lower preservation of 'š'"),
    "diacritic_z": ("Higher preservation of 'ž'", "Lower preservation of 'ž'"),
    "colloquial_ratio": ("Higher colloquial register ratio", "More standard/formal register ratio"),
}

_PROSODY_LABELS: dict[str, str] = {
    "ln_n_words": "sentence length (log words)",
    "n_clauses": "clauses per sentence",
    "mean_wlen": "mean word length",
    "std_wlen": "word-length spread",
    "long_w_ratio": "long-word ratio (>=8 chars)",
    "short_w_ratio": "short-word ratio (<=3 chars)",
    "comma_rate": "comma rate",
    "semi_rate": "semicolon rate",
    "colon_rate": "colon rate",
    "dash_rate": "dash rate",
    "paren_rate": "parenthesis rate",
    "excl_end": "exclamation endings",
    "quest_end": "question endings",
    "ellip_flag": "ellipsis usage",
    "cap_ratio": "capitalization ratio",
    "digit_ratio": "digit ratio",
    "quote_rate": "quotation-mark rate",
    "conj_start": "conjunction sentence starts",
    "neg_start": "negation sentence starts",
    "short_sent_flag": "short sentences (<=6 words)",
    "sl_fw_rate": "Slovenian function-word rate",
    "sl_clitic_rate": "Slovenian clitic rate",
    "sl_clitic_rel_pos": "Slovenian clitic position",
    "sl_clitic_pos2_hit": "Slovenian Wackernagel pos-2 clitic",
    "sl_particle_rate": "Slovenian particle rate",
    "sl_fw_rel_pos": "Slovenian function-word position",
    "sl_suf_ti": "Slovenian -ti suffix rate",
    "sl_suf_nje": "Slovenian -nje suffix rate",
    "sl_suf_ost": "Slovenian -ost suffix rate",
    "sl_suf_stvo": "Slovenian -stvo suffix rate",
    "sl_suf_cija": "Slovenian -cija suffix rate",
    "sl_suf_ski": "Slovenian -ski suffix rate",
}

_PROSODY_SUFFIX_LABELS: dict[str, str] = {
    "_mean": "average",
    "_std": "variability (std)",
    "_mad": "dispersion (MAD)",
    "_lag1": "lag-1 sentence autocorrelation",
    "_lag2": "lag-2 sentence autocorrelation",
    "_jump": "sentence-to-sentence jump size",
}


def compute_conflict_score(
    contributions: np.ndarray | Sequence[float],
    *,
    block_slices: Mapping[str, tuple[int, int]] | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute Per-Feature Conflict Score ``C = sum(|s_i|) / (|sum(s_i)| + eps)``.

    - ``conflict_score == 1.0``: pure consensus (all non-zero features agree in sign).
    - ``conflict_score >> 1.0``: heavy cancellation between agreeing and opposing signals.
    - ``consensus_ratio``: ``|sum(s_i)| / (sum(|s_i|) + eps)`` in ``[0, 1]``.
    """
    arr = np.asarray(contributions, dtype=np.float64).ravel()
    if arr.size == 0:
        return {
            "conflict_score": 1.0,
            "consensus_ratio": 1.0,
            "net_sum": 0.0,
            "abs_sum": 0.0,
            "pos_sum": 0.0,
            "neg_sum": 0.0,
            "n_pos": 0,
            "n_neg": 0,
            "block_conflict": {},
        }

    abs_sum = float(np.sum(np.abs(arr)))
    net_sum = float(np.sum(arr))
    pos_sum = float(np.sum(arr[arr > 0]))
    neg_sum = float(np.sum(arr[arr < 0]))
    conflict = float(abs_sum / (abs(net_sum) + eps)) if abs_sum > 0 else 1.0
    consensus = float(abs(net_sum) / (abs_sum + eps)) if abs_sum > 0 else 1.0

    block_conflict: dict[str, dict[str, float]] = {}
    if block_slices:
        for bname, (s0, s1) in block_slices.items():
            sub = arr[s0:s1]
            b_abs = float(np.sum(np.abs(sub)))
            b_net = float(np.sum(sub))
            b_c = float(b_abs / (abs(b_net) + eps)) if b_abs > 0 else 1.0
            block_conflict[bname] = {
                "conflict_score": round(b_c, 4),
                "net_sum": round(b_net, 5),
                "abs_sum": round(b_abs, 5),
            }

    return {
        "conflict_score": round(conflict, 4),
        "consensus_ratio": round(consensus, 4),
        "net_sum": round(net_sum, 5),
        "abs_sum": round(abs_sum, 5),
        "pos_sum": round(pos_sum, 5),
        "neg_sum": round(neg_sum, 5),
        "n_pos": int(np.sum(arr > 0)),
        "n_neg": int(np.sum(arr < 0)),
        "block_conflict": block_conflict,
    }


_RIGIDITY_LABELS: dict[str, tuple[str, str]] = {
    "r_weighted_mean": (
        "Higher weighted positional rigidity (more positionally locked)",
        "Lower weighted positional rigidity (freer word placement)",
    ),
    "r_unweighted_mean": (
        "Higher mean positional rigidity across active features",
        "Lower mean positional rigidity across active features",
    ),
    "r_std": (
        "Wider spread of positional rigidity across features",
        "More uniform positional rigidity across features",
    ),
}


def describe_feature(name: str, direction: str = "HIGH") -> str:
    """Deterministically decode a feature name into plain language."""
    if name in _RIGIDITY_LABELS:
        hi, lo = _RIGIDITY_LABELS[name]
        if direction == "HIGH":
            return hi
        if direction == "LOW":
            return lo
        return f"Diverges on {name}"

    if name.startswith("fw_bg:"):
        bg = name[6:].replace("<MASK>", "[content]")
        verb = "Overuses" if direction == "HIGH" else ("Avoids" if direction == "LOW" else "Diverges on")
        return f"{verb} function-word bigram `{bg}`"

    if name in _DENSE_LABELS:
        hi, lo = _DENSE_LABELS[name]
        if direction == "HIGH":
            return hi
        if direction == "LOW":
            return lo
        return f"Diverges on {name}"

    if name in _PROSODY_LABELS:
        label = _PROSODY_LABELS[name]
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} {label}"

    for sfx, sfx_label in _PROSODY_SUFFIX_LABELS.items():
        if name.endswith(sfx):
            base = name[: -len(sfx)]
            if base in _PROSODY_LABELS:
                prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
                return f"{prefix} {sfx_label} of {_PROSODY_LABELS[base]}"

    if name.startswith("shuf_"):
        pretty = name[5:].replace("_", " ")
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} sequence-order excess ({pretty})"

    if name.startswith(("f1_", "f2_", "f3_", "f4_", "f5a_", "f5b_")):
        group, _, rest = name.partition("_")
        group_map = {
            "f1": "positional rhythm",
            "f2": "stream compressibility",
            "f3": "structural contour",
            "f4": "English closed-class syntax",
            "f5a": "syllable/punctuation rhythm",
            "f5b": "English morph/boundary",
        }
        prefix = "Higher" if direction == "HIGH" else ("Lower" if direction == "LOW" else "Divergent")
        return f"{prefix} {group_map.get(group, group)}: {rest.replace('_', ' ')}"

    verb = "Overuses" if direction == "HIGH" else ("Avoids" if direction == "LOW" else "Diverges on")
    return f"{verb} `{name}`"


@dataclass
class FeatureContribution:
    index: int
    name: str
    value_a: float
    value_b: float
    contribution: float
    tag: str
    description: str


@dataclass
class PairExplanation:
    metric: str
    label_a: str
    label_b: str
    similarity: float
    conflict_score: float
    consensus_ratio: float
    block_conflict: dict[str, dict[str, float]] = field(default_factory=dict)
    supporting: list[FeatureContribution] = field(default_factory=list)
    diverging: list[FeatureContribution] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"### Pair Explanation: {self.label_a} vs. {self.label_b}",
            f"- **Metric:** `{self.metric}` | **Score:** `{self.similarity:.4f}` | "
            f"**Conflict C:** `{self.conflict_score:.3f}` | **Consensus:** `{self.consensus_ratio:.3f}`",
        ]
        if self.block_conflict:
            lines.append("")
            lines.append("#### Per-Block Consensus")
            lines.append("| Block | Net | Abs | Conflict C |")
            lines.append("| :--- | ---: | ---: | ---: |")
            for b, stats in self.block_conflict.items():
                lines.append(
                    f"| `{b}` | `{stats['net_sum']:+.4f}` | `{stats['abs_sum']:.4f}` | `{stats['conflict_score']:.3f}` |"
                )
        if self.supporting:
            lines.append("")
            lines.append("#### Top Supporting Features")
            lines.append(f"| Feature | {self.label_a} | {self.label_b} | Contrib | Pattern | Summary |")
            lines.append("| :--- | ---: | ---: | ---: | :--- | :--- |")
            for item in self.supporting:
                lines.append(
                    f"| `{item.name}` | `{item.value_a:+.3f}` | `{item.value_b:+.3f}` | "
                    f"`{item.contribution:+.4f}` | `{item.tag}` | {item.description} |"
                )
        if self.diverging:
            lines.append("")
            lines.append("#### Top Diverging Features")
            lines.append(f"| Feature | {self.label_a} | {self.label_b} | Contrib | Summary |")
            lines.append("| :--- | ---: | ---: | ---: | :--- |")
            for item in self.diverging:
                lines.append(
                    f"| `{item.name}` | `{item.value_a:+.3f}` | `{item.value_b:+.3f}` | "
                    f"`{item.contribution:+.4f}` | {item.description} |"
                )
        return "\n".join(lines)


def explain_pair(
    u: np.ndarray | Sequence[float],
    v: np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    *,
    metric: Literal["cosine", "l1"] = "cosine",
    top_k: int = 15,
    block_slices: Mapping[str, tuple[int, int]] | None = None,
    labels: tuple[str, str] = ("Doc A", "Doc B"),
    eps: float = 1e-8,
) -> PairExplanation:
    """Compute exact additive per-feature attribution for a document pair.

    Parameters
    ----------
    u, v:
        1D feature vectors of equal length (typically z-scored across a corpus).
    feature_names:
        Human-readable names corresponding to each dimension of ``u`` and ``v``.
    metric:
        ``"cosine"`` computes ``s_i = u_hat_i * v_hat_i`` on L2-normalized vectors.
        ``"l1"`` computes ``s_i = -|u_i - v_i|`` (negative Burrows Manhattan distance).
    top_k:
        Maximum number of supporting and diverging features to return.
    block_slices:
        Optional mapping ``block_name -> (start, end)`` for per-block Conflict Score.
    """
    ua = np.asarray(u, dtype=np.float64).ravel()
    va = np.asarray(v, dtype=np.float64).ravel()
    if ua.shape != va.shape:
        raise ValueError(f"Shape mismatch: u has shape {ua.shape}, v has shape {va.shape}")
    if len(feature_names) != ua.size:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match vector dim ({ua.size})"
        )

    if metric == "cosine":
        un = ua / (float(np.linalg.norm(ua)) + eps)
        vn = va / (float(np.linalg.norm(va)) + eps)
        contrib = un * vn
        sim = float(np.sum(contrib))
        support_idx = np.argsort(-contrib)
        diverge_idx = np.argsort(contrib)
    elif metric == "l1":
        contrib = -np.abs(ua - va)
        sim = float(np.sum(contrib))
        # Closest agreement first (least negative), largest gap first (most negative)
        support_idx = np.argsort(-contrib)
        diverge_idx = np.argsort(contrib)
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cosine' or 'l1'.")

    cstats = compute_conflict_score(contrib, block_slices=block_slices)

    supporting: list[FeatureContribution] = []
    for idx in support_idx[:top_k]:
        i = int(idx)
        cval = float(contrib[i])
        if metric == "cosine" and cval <= 0.0:
            break
        uval, vval = float(ua[i]), float(va[i])
        if metric == "cosine":
            tag = "BOTH_HIGH" if (uval >= 0 and vval >= 0) else "BOTH_LOW"
            direction = "HIGH" if tag == "BOTH_HIGH" else "LOW"
        else:
            tag = "ALIGNED"
            direction = "HIGH" if (0.5 * (uval + vval)) >= 0 else "LOW"
        supporting.append(
            FeatureContribution(
                index=i,
                name=feature_names[i],
                value_a=uval,
                value_b=vval,
                contribution=cval,
                tag=tag,
                description=describe_feature(feature_names[i], direction),
            )
        )

    diverging: list[FeatureContribution] = []
    for idx in diverge_idx[:top_k]:
        i = int(idx)
        cval = float(contrib[i])
        if cval >= 0.0:
            break
        uval, vval = float(ua[i]), float(va[i])
        diverging.append(
            FeatureContribution(
                index=i,
                name=feature_names[i],
                value_a=uval,
                value_b=vval,
                contribution=cval,
                tag="DIVERGE",
                description=describe_feature(feature_names[i], "DIFF"),
            )
        )

    return PairExplanation(
        metric=metric,
        label_a=labels[0],
        label_b=labels[1],
        similarity=round(sim, 5),
        conflict_score=cstats["conflict_score"],
        consensus_ratio=cstats["consensus_ratio"],
        block_conflict=cstats["block_conflict"],
        supporting=supporting,
        diverging=diverging,
    )


@dataclass
class SentenceOutlier:
    sentence_idx: int
    start_char: int
    end_char: int
    rms_z: float
    max_abs_z: float
    snippet: str
    top_drivers: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OutlierReport:
    n_sentences: int
    z_threshold: float
    outliers: list[SentenceOutlier] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"### Sentence Outlier Trace ({len(self.outliers)} / {self.n_sentences} sentences, z >= {self.z_threshold:.1f})",
        ]
        for o in self.outliers:
            drivers = ", ".join(f"`{d['name']}` ({d['z']:+.2f})" for d in o.top_drivers)
            lines.append(
                f"- **#{o.sentence_idx} [{o.start_char}:{o.end_char}]** "
                f"(rms_z=`{o.rms_z:.2f}`, max|z|=`{o.max_abs_z:.2f}`): "
                f"{o.snippet!r} — drivers: {drivers}"
            )
        return "\n".join(lines)


def explain_outliers(
    text: str,
    frames: np.ndarray,
    spans: Sequence[tuple[int, int]],
    feature_names: Sequence[str],
    *,
    top_k: int = 5,
    z_threshold: float = 2.0,
    max_drivers: int = 4,
    max_snippet_chars: int = 160,
) -> OutlierReport:
    """Identify anomalous sentences using within-document channel z-scores."""
    mat = np.asarray(frames, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"frames must be 2D [S, D], got shape {mat.shape}")
    n_sents, dim = mat.shape
    if len(spans) != n_sents:
        raise ValueError(f"spans length ({len(spans)}) must match frames rows ({n_sents})")
    if len(feature_names) != dim:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match frames cols ({dim})"
        )
    if n_sents < 2:
        return OutlierReport(n_sentences=n_sents, z_threshold=z_threshold, outliers=[])

    mu = mat.mean(axis=0)
    sd = mat.std(axis=0)
    active = sd > 1e-6
    z = np.zeros_like(mat)
    z[:, active] = (mat[:, active] - mu[active]) / sd[active]

    rms_z = np.sqrt(np.mean(z * z, axis=1))
    max_abs_z = np.max(np.abs(z), axis=1)

    order = np.argsort(-rms_z)
    outliers: list[SentenceOutlier] = []
    for idx in order:
        i = int(idx)
        if float(max_abs_z[i]) < z_threshold and len(outliers) >= top_k:
            break
        if float(max_abs_z[i]) < z_threshold:
            continue
        cs, ce = spans[i]
        raw_snip = text[cs:ce].strip()
        if len(raw_snip) > max_snippet_chars:
            raw_snip = raw_snip[: max_snippet_chars - 1].rstrip() + "…"
        d_order = np.argsort(-np.abs(z[i]))[:max_drivers]
        drivers = [
            {
                "name": feature_names[int(j)],
                "z": round(float(z[i, int(j)]), 3),
                "value": round(float(mat[i, int(j)]), 4),
                "description": describe_feature(
                    feature_names[int(j)], "HIGH" if z[i, int(j)] >= 0 else "LOW"
                ),
            }
            for j in d_order
        ]
        outliers.append(
            SentenceOutlier(
                sentence_idx=i,
                start_char=int(cs),
                end_char=int(ce),
                rms_z=round(float(rms_z[i]), 4),
                max_abs_z=round(float(max_abs_z[i]), 4),
                snippet=raw_snip,
                top_drivers=drivers,
            )
        )
        if len(outliers) >= top_k:
            break

    return OutlierReport(n_sentences=n_sents, z_threshold=z_threshold, outliers=outliers)


# ---------------------------------------------------------------------------
# v0.2 Attribution & Model-Free Flow-JEPA Distillations
# ---------------------------------------------------------------------------


def _row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        nrm = float(np.linalg.norm(arr))
        return arr / nrm if nrm > eps else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = np.where(norms > eps, arr / safe, 0.0)
    return out


class WithinAuthorWhitener:
    """Reference-only within-author shrinkage covariance whitening.

    Fits pooled within-author covariance ``Sigma_W`` strictly on reference docs,
    regularizes ``Sigma_lambda = (1 - shrink) * Sigma_W + shrink * (tr(Sigma_W)/d) * I``,
    and projects ``x' = Sigma_lambda^{-1/2} (x - mu_ref)`` (optionally L2-normalized).
    """

    def __init__(
        self,
        *,
        shrink: float = 0.25,
        sqrt_rates: bool = False,
        eps: float = 1e-6,
    ) -> None:
        if not (0.0 <= shrink <= 1.0):
            raise ValueError(f"shrink must be in [0, 1], got {shrink}")
        self.shrink = float(shrink)
        self.sqrt_rates = bool(sqrt_rates)
        self.eps = float(eps)
        self.mu_ref_: np.ndarray | None = None
        self.whitening_matrix_: np.ndarray | None = None
        self.n_authors_with_pairs_: int = 0

    def _prep(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
        if self.sqrt_rates:
            arr = np.sqrt(np.maximum(arr, 0.0))
        return arr

    def fit(self, X: np.ndarray, author_ids: Sequence[Any]) -> "WithinAuthorWhitener":
        mat = self._prep(X)
        n, d = mat.shape
        if len(author_ids) != n:
            raise ValueError(
                f"author_ids length ({len(author_ids)}) must match X rows ({n})"
            )
        if n == 0 or d == 0:
            raise ValueError("Cannot fit WithinAuthorWhitener on an empty matrix.")

        self.mu_ref_ = mat.mean(axis=0)
        groups: dict[Any, list[int]] = {}
        for i, aid in enumerate(author_ids):
            groups.setdefault(aid, []).append(i)

        residuals: list[np.ndarray] = []
        n_paired_authors = 0
        for idxs in groups.values():
            if len(idxs) >= 2:
                sub = mat[idxs]
                residuals.append(sub - sub.mean(axis=0, keepdims=True))
                n_paired_authors += 1

        self.n_authors_with_pairs_ = n_paired_authors
        if residuals:
            r_mat = np.vstack(residuals)
            denom = float(max(r_mat.shape[0], 1))
            sigma_w = (r_mat.T @ r_mat) / denom
        else:
            centered = mat - self.mu_ref_
            denom = float(max(n - 1, 1))
            sigma_w = (centered.T @ centered) / denom

        trace_mean = float(np.trace(sigma_w)) / float(d)
        if trace_mean <= self.eps:
            trace_mean = 1.0
        sigma_reg = (1.0 - self.shrink) * sigma_w + (self.shrink * trace_mean) * np.eye(
            d, dtype=np.float64
        )
        sigma_reg = 0.5 * (sigma_reg + sigma_reg.T)
        evals, evecs = np.linalg.eigh(sigma_reg)
        evals = np.maximum(evals, self.eps)
        inv_sqrt = 1.0 / np.sqrt(evals)
        self.whitening_matrix_ = (evecs * inv_sqrt) @ evecs.T
        return self

    def transform(self, X: np.ndarray, *, l2_norm: bool = True) -> np.ndarray:
        if self.mu_ref_ is None or self.whitening_matrix_ is None:
            raise RuntimeError("WithinAuthorWhitener must be fitted before transform().")
        mat = self._prep(X)
        proj = (mat - self.mu_ref_) @ self.whitening_matrix_
        if l2_norm:
            proj = _row_l2_normalize(proj)
        return np.ascontiguousarray(proj, dtype=np.float32)

    def score_centroids(
        self,
        X_query: np.ndarray,
        X_ref: np.ndarray,
        author_ids: Sequence[Any],
    ) -> tuple[list[Any], np.ndarray]:
        """Project ref & query, build L2-normalized author centroids, return cosine scores."""
        q_w = self.transform(X_query, l2_norm=True)
        r_w = self.transform(X_ref, l2_norm=True)
        if len(author_ids) != r_w.shape[0]:
            raise ValueError(
                f"author_ids length ({len(author_ids)}) must match X_ref rows ({r_w.shape[0]})"
            )
        groups: dict[Any, list[int]] = {}
        for i, aid in enumerate(author_ids):
            groups.setdefault(aid, []).append(i)
        authors = sorted(groups.keys(), key=lambda x: str(x))
        centroids = np.vstack([r_w[groups[a]].mean(axis=0) for a in authors])
        centroids = _row_l2_normalize(centroids).astype(np.float32)
        scores = np.ascontiguousarray(q_w @ centroids.T, dtype=np.float32)
        return authors, scores


def whiten_within_author(
    X: np.ndarray,
    author_ids: Sequence[Any],
    *,
    shrink: float = 0.25,
    sqrt_rates: bool = False,
    X_query: np.ndarray | None = None,
) -> (
    tuple[np.ndarray, WithinAuthorWhitener]
    | tuple[np.ndarray, np.ndarray, WithinAuthorWhitener]
):
    """Fit ``WithinAuthorWhitener`` on reference ``X`` and return whitened vector(s)."""
    whitener = WithinAuthorWhitener(shrink=shrink, sqrt_rates=sqrt_rates).fit(
        X, author_ids
    )
    x_w = whitener.transform(X, l2_norm=True)
    if X_query is not None:
        return x_w, whitener.transform(X_query, l2_norm=True), whitener
    return x_w, whitener


def length_residualize(
    scores: np.ndarray | Sequence[float],
    n_words: np.ndarray | Sequence[float],
    mean_sent_len: np.ndarray | Sequence[float] | None = None,
    *,
    fit_mask: np.ndarray | Sequence[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """OLS-residualize scores against ``[1, log1p(n_words)(, mean_sent_len)]``."""
    y = np.asarray(scores, dtype=np.float64).ravel()
    nw = np.asarray(n_words, dtype=np.float64).ravel()
    if y.shape != nw.shape:
        raise ValueError(f"scores ({y.shape}) and n_words ({nw.shape}) must match.")
    cols = [np.ones_like(y), np.log1p(np.maximum(nw, 0.0))]
    if mean_sent_len is not None:
        msl = np.asarray(mean_sent_len, dtype=np.float64).ravel()
        if msl.shape != y.shape:
            raise ValueError(
                f"mean_sent_len ({msl.shape}) must match scores ({y.shape})."
            )
        cols.append(msl)
    design = np.column_stack(cols)
    if fit_mask is not None:
        mask = np.asarray(fit_mask, dtype=bool).ravel()
        if mask.shape != y.shape:
            raise ValueError(f"fit_mask ({mask.shape}) must match scores ({y.shape}).")
        if not np.any(mask):
            raise ValueError("fit_mask must contain at least one True entry.")
        beta, _, _, _ = np.linalg.lstsq(design[mask], y[mask], rcond=None)
    else:
        beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return resid, beta


def punct_vs_syntax_divergence(
    pu_a: np.ndarray | Sequence[float],
    lm_a: np.ndarray | Sequence[float],
    pu_b: np.ndarray | Sequence[float],
    lm_b: np.ndarray | Sequence[float],
    *,
    metric: Literal["cosine", "l1"] = "cosine",
    eps: float = 1e-6,
    threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare punctuation-on vs. lexical/morphological distances for a pair or batch."""
    pa = np.asarray(pu_a, dtype=np.float64)
    pb = np.asarray(pu_b, dtype=np.float64)
    la = np.asarray(lm_a, dtype=np.float64)
    lb = np.asarray(lm_b, dtype=np.float64)
    if pa.shape != pb.shape or la.shape != lb.shape:
        raise ValueError("Paired punctuation and syntax arrays must have matching shapes.")

    single = pa.ndim == 1
    if single:
        pa, pb, la, lb = pa[None, :], pb[None, :], la[None, :], lb[None, :]
    elif pa.ndim != 2 or la.ndim != 2 or pa.shape[0] != la.shape[0]:
        raise ValueError("Inputs must be 1D vectors or 2D [N, D] batches with matching N.")

    if metric == "cosine":
        pa_n, pb_n = _row_l2_normalize(pa), _row_l2_normalize(pb)
        la_n, lb_n = _row_l2_normalize(la), _row_l2_normalize(lb)
        pu_dist = 1.0 - np.sum(pa_n * pb_n, axis=1)
        lm_dist = 1.0 - np.sum(la_n * lb_n, axis=1)
    elif metric == "l1":
        pu_dist = np.mean(np.abs(pa - pb), axis=1)
        lm_dist = np.mean(np.abs(la - lb), axis=1)
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cosine' or 'l1'.")

    div = pu_dist - lm_dist
    ratio = (pu_dist + eps) / (lm_dist + eps)

    def _diag(d: float) -> str:
        if d > threshold:
            return "orthographic_shift"
        if d < -threshold:
            return "syntactic_shift"
        return "balanced"

    if single:
        d_val = float(div[0])
        return {
            "pu_dist": float(pu_dist[0]),
            "lm_dist": float(lm_dist[0]),
            "divergence": d_val,
            "ratio": float(ratio[0]),
            "diagnosis": _diag(d_val),
        }
    return {
        "pu_dist": pu_dist.astype(np.float32),
        "lm_dist": lm_dist.astype(np.float32),
        "divergence": div.astype(np.float32),
        "ratio": ratio.astype(np.float32),
        "diagnosis": [_diag(float(d)) for d in div],
    }


def conditional_knn_spread(
    what_vecs: np.ndarray,
    where_vecs: np.ndarray,
    *,
    query_what: np.ndarray | None = None,
    query_where: np.ndarray | None = None,
    k: int = 16,
    exclude_self: bool = True,
) -> dict[str, np.ndarray]:
    """Model-free Flow-JEPA analogue using streaming Rust ``symz_topk`` in ``What`` space.

    Returns ``cond_err`` (distance from query's ``Where`` to its ``What``-neighbors' ``Where``
    centroid) and ``cond_spread`` (exact O(k·D) mean pairwise cosine distance among those
    neighbors' ``Where`` vectors).
    """
    from zerostylo._zerostylo import symz_topk

    w_pool = np.ascontiguousarray(what_vecs, dtype=np.float32)
    wh_pool = np.ascontiguousarray(
        _row_l2_normalize(np.asarray(where_vecs, dtype=np.float64)), dtype=np.float32
    )
    if w_pool.ndim != 2 or wh_pool.ndim != 2 or w_pool.shape[0] != wh_pool.shape[0]:
        raise ValueError("what_vecs and where_vecs must be 2D arrays with equal row counts.")
    n_pool = w_pool.shape[0]
    if n_pool < 2:
        raise ValueError("Need at least 2 pool documents for conditional_knn_spread.")

    is_self_query = query_what is None
    if is_self_query:
        q_what = w_pool
        q_where = wh_pool
        use_exclude = bool(exclude_self)
    else:
        q_what = np.ascontiguousarray(query_what, dtype=np.float32)
        if query_where is None:
            raise ValueError("query_where must be provided when query_what is provided.")
        q_where = np.ascontiguousarray(
            _row_l2_normalize(np.asarray(query_where, dtype=np.float64)), dtype=np.float32
        )
        if q_what.shape[0] != q_where.shape[0]:
            raise ValueError("query_what and query_where must have equal row counts.")
        use_exclude = False

    max_k = n_pool - 1 if use_exclude else n_pool
    k_eff = max(1, min(int(k), max_k))
    nbr_idx, nbr_scores = symz_topk(q_what, w_pool, k=k_eff, exclude_self=use_exclude)
    nbr_idx_arr = np.asarray(nbr_idx, dtype=np.int64)
    nbr_sc_arr = np.asarray(nbr_scores, dtype=np.float32)

    n_q = q_what.shape[0]
    cond_err = np.zeros(n_q, dtype=np.float32)
    cond_spread = np.zeros(n_q, dtype=np.float32)
    for i in range(n_q):
        wk = wh_pool[nbr_idx_arr[i]].astype(np.float64)
        cent = _row_l2_normalize(wk.mean(axis=0))
        cond_err[i] = float(1.0 - np.dot(q_where[i].astype(np.float64), cent))
        if wk.shape[0] >= 2:
            s = wk.sum(axis=0)
            kf = float(wk.shape[0])
            mean_pair_cos = (float(np.dot(s, s)) - kf) / (kf * (kf - 1.0))
            cond_spread[i] = float(1.0 - mean_pair_cos)
        else:
            cond_spread[i] = 0.0

    return {
        "cond_err": cond_err,
        "cond_spread": cond_spread,
        "neighbor_indices": nbr_idx_arr,
        "neighbor_scores": nbr_sc_arr,
    }


@dataclass
class ChunkDispersion:
    chunk_idx: int
    n_words: int
    what_medoid_dist: float
    where_medoid_dist: float
    what_where_mismatch: float
    snippet: str


@dataclass
class DispersionReport:
    n_chunks: int
    mean_dispersion: float
    max_dispersion: float
    suspect_indices: list[int] = field(default_factory=list)
    chunks: list[ChunkDispersion] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"### Intra-Document Dispersion ({self.n_chunks} chunks | "
            f"mean=`{self.mean_dispersion:.4f}` | max=`{self.max_dispersion:.4f}` | "
            f"suspects={self.suspect_indices})"
        ]
        for c in self.chunks:
            lines.append(
                f"- **#{c.chunk_idx}** ({c.n_words}w | what_d=`{c.what_medoid_dist:.4f}` | "
                f"where_d=`{c.where_medoid_dist:.4f}` | mismatch=`{c.what_where_mismatch:.4f}`): "
                f"{c.snippet!r}"
            )
        return "\n".join(lines)


def intra_doc_dispersion(
    text_or_chunks: str | Sequence[str],
    *,
    words: Sequence[str] | None = None,
    morph_suffixes: Sequence[str] = (),
    morph_prefixes: Sequence[str] = (),
    chunk_words: int = 300,
    stride: int = 150,
    min_chunk_words: int = 60,
    x_scale: Literal[
        "linear_char", "linear_tok", "chebyshev_char", "dual_edge_log", "polar_2d_fan"
    ] = "dual_edge_log",
    lang_agnostic: bool = True,
    max_snippet_chars: int = 120,
) -> DispersionReport:
    """Measure chunk-to-medoid dispersion and ``What↔Where`` mismatch inside a document."""
    from zerostylo._zerostylo import (
        extract_fixed_vocab_counts,
        extract_prosodic_batch,
        extract_spectrogram_soft_batch,
    )

    if isinstance(text_or_chunks, str):
        toks = text_or_chunks.split()
        chunks: list[str] = []
        if len(toks) <= chunk_words:
            if toks:
                chunks.append(" ".join(toks))
        else:
            pos = 0
            step = max(1, int(stride))
            while pos < len(toks):
                seg = toks[pos : pos + chunk_words]
                if len(seg) >= min_chunk_words or not chunks:
                    chunks.append(" ".join(seg))
                if pos + chunk_words >= len(toks):
                    break
                pos += step
    else:
        chunks = [str(c) for c in text_or_chunks if str(c).strip()]

    n_chunks = len(chunks)
    if n_chunks < 2:
        items = [
            ChunkDispersion(
                chunk_idx=i,
                n_words=len(c.split()),
                what_medoid_dist=0.0,
                where_medoid_dist=0.0,
                what_where_mismatch=0.0,
                snippet=(c[: max_snippet_chars - 1].rstrip() + "…" if len(c) > max_snippet_chars else c),
            )
            for i, c in enumerate(chunks)
        ]
        return DispersionReport(
            n_chunks=n_chunks,
            mean_dispersion=0.0,
            max_dispersion=0.0,
            suspect_indices=[],
            chunks=items,
        )

    word_list = [str(w).strip().lower() for w in (words or []) if str(w).strip()]
    what_blocks: list[np.ndarray] = []
    pros_p, _, _ = extract_prosodic_batch(chunks, lang_agnostic=lang_agnostic)
    what_blocks.append(np.asarray(pros_p, dtype=np.float64))
    if word_list:
        fw_map = {w: i for i, w in enumerate(word_list)}
        cnt = extract_fixed_vocab_counts(chunks, fw_map, ngram_min=1, ngram_max=1, mode="word")
        rs = np.maximum(cnt.sum(axis=1, keepdims=True), 1.0)
        what_blocks.append(np.log1p(1000.0 * cnt / rs).astype(np.float64))
    what_raw = np.hstack(what_blocks)

    where_raw = np.asarray(
        extract_spectrogram_soft_batch(
            chunks,
            word_list,
            list(morph_suffixes),
            list(morph_prefixes),
            unit="sentence",
            x_scale=x_scale,
        ),
        dtype=np.float64,
    )

    def _norm_z(m: np.ndarray) -> np.ndarray:
        mu = m.mean(axis=0, keepdims=True)
        sd = m.std(axis=0, keepdims=True)
        active = sd > 1e-6
        z = np.where(active, (m - mu) / np.where(active, sd, 1.0), 0.0)
        return _row_l2_normalize(z)

    what_n = _norm_z(what_raw)
    where_n = _norm_z(where_raw)

    def _medoid_dists(m: np.ndarray) -> np.ndarray:
        dmat = 1.0 - np.clip(m @ m.T, -1.0, 1.0)
        med = int(np.argmin(dmat.sum(axis=1)))
        return dmat[:, med]

    what_d = _medoid_dists(what_n)
    where_d = _medoid_dists(where_n)
    mismatch = np.abs(where_d - what_d)
    combined = 0.5 * (what_d + where_d)
    mean_disp = float(np.mean(combined))
    max_disp = float(np.max(combined))
    mu_c = float(np.mean(combined))
    sd_c = float(np.std(combined))
    thresh = mu_c + 1.5 * sd_c if sd_c > 1e-6 else mu_c + 0.5
    suspects = [int(i) for i in range(n_chunks) if combined[i] >= thresh]

    items = []
    for i, c in enumerate(chunks):
        snip = c.strip()
        if len(snip) > max_snippet_chars:
            snip = snip[: max_snippet_chars - 1].rstrip() + "…"
        items.append(
            ChunkDispersion(
                chunk_idx=i,
                n_words=len(c.split()),
                what_medoid_dist=round(float(what_d[i]), 5),
                where_medoid_dist=round(float(where_d[i]), 5),
                what_where_mismatch=round(float(mismatch[i]), 5),
                snippet=snip,
            )
        )

    return DispersionReport(
        n_chunks=n_chunks,
        mean_dispersion=round(mean_disp, 5),
        max_dispersion=round(max_disp, 5),
        suspect_indices=suspects,
        chunks=items,
    )


def fuse_symz_scores(
    score_matrices: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    apply_symz: bool = True,
) -> np.ndarray:
    """Fuse multiple 2D similarity matrices via per-block ``SymZ`` late fusion.

    Parameters
    ----------
    score_matrices:
        Non-empty sequence of 2D arrays with identical shape ``[Q, P]``.
    weights:
        Optional positive weights (auto-normalized to sum to ``1.0``). Defaults to uniform.
    apply_symz:
        If ``True`` (default), apply Rust ``symz_matrix`` to each view before summing.
    """
    from zerostylo._zerostylo import symz_matrix

    if not score_matrices:
        raise ValueError("score_matrices must be non-empty.")

    mats = [np.ascontiguousarray(m, dtype=np.float32) for m in score_matrices]
    ref_shape = mats[0].shape
    if len(ref_shape) != 2:
        raise ValueError(f"Expected 2D score matrices [Q, P], got shape {ref_shape}.")
    for i, m in enumerate(mats[1:], start=1):
        if m.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch: score_matrices[0] has {ref_shape}, score_matrices[{i}] has {m.shape}."
            )

    n_views = len(mats)
    if weights is None:
        w = np.full(n_views, 1.0 / float(n_views), dtype=np.float64)
    else:
        if len(weights) != n_views:
            raise ValueError(
                f"weights length ({len(weights)}) must match score_matrices length ({n_views})."
            )
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum.")
        w = w / float(np.sum(w))

    fused = np.zeros(ref_shape, dtype=np.float64)
    for m, wi in zip(mats, w):
        if wi == 0.0:
            continue
        view = symz_matrix(m) if apply_symz else m
        fused += wi * np.asarray(view, dtype=np.float64)
    return np.ascontiguousarray(fused, dtype=np.float32)


def flag_relative_contrast_spikes(
    probs: Sequence[float] | np.ndarray,
    *,
    hard_threshold: float = 0.70,
    min_prob: float = 0.15,
    min_delta: float = 0.15,
    min_ratio: float = 5.0,
    min_windows: int = 3,
    median_floor: float = 0.02,
) -> dict[str, Any]:
    """Flag windows that spike sharply above the document median (H106b Mode C band).

    Designed for sliding-window AI/paraphrase detection where rewritten passages
    score several times above their surrounding human baseline while remaining
    below hard absolute thresholds (e.g. ``0.70``).
    """
    arr = np.asarray(probs, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return {
            "doc_median": 0.0,
            "flags": np.zeros(0, dtype=bool),
            "ratios": np.zeros(0, dtype=np.float64),
            "deltas": np.zeros(0, dtype=np.float64),
            "spike_indices": [],
        }

    doc_med = float(np.median(arr))
    deltas = arr - doc_med
    ratios = arr / max(doc_med, float(median_floor))
    if n < int(min_windows):
        flags = np.zeros(n, dtype=bool)
    else:
        flags = (
            (arr < float(hard_threshold))
            & (arr >= float(min_prob))
            & (deltas >= float(min_delta))
            & (ratios >= float(min_ratio))
        )

    return {
        "doc_median": doc_med,
        "flags": flags,
        "ratios": ratios,
        "deltas": deltas,
        "spike_indices": [int(i) for i in np.flatnonzero(flags)],
    }
