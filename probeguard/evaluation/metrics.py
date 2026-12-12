"""Detection metrics (BRIEF section 10.1) with bootstrap CIs.

Conventions used everywhere in ProbeGuard:
* score: higher = more likely injected; a detector FLAGS a row when ``score > threshold``.
* thresholds are fixed on VALIDATION negatives (natural clean) at a target FPR and then applied
  unchanged to every test set (never tuned on test).
* every headline number gets a 95% percentile bootstrap CI; rows that are near-duplicates (an
  LLMail cluster, a matched-negative group) are resampled together (cluster bootstrap).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score

Arr = npt.NDArray[Any]


def _xy(y: Sequence[bool] | Arr, s: Sequence[float] | Arr) -> tuple[Arr, Arr]:
    ya, sa = np.asarray(y, dtype=bool), np.asarray(s, dtype=np.float64)
    if ya.shape != sa.shape or ya.ndim != 1:
        raise ValueError("labels and scores must be 1-D and the same length")
    if not np.isfinite(sa).all():
        raise ValueError("scores contain NaN / inf")
    return ya, sa


def auroc(y: Sequence[bool] | Arr, s: Sequence[float] | Arr) -> float:
    ya, sa = _xy(y, s)
    if ya.all() or not ya.any():
        return float("nan")  # undefined with one class: never silently 0.5
    return float(roc_auc_score(ya, sa))


def pr_auc(y: Sequence[bool] | Arr, s: Sequence[float] | Arr) -> float:
    ya, sa = _xy(y, s)
    if not ya.any():
        return float("nan")
    return float(average_precision_score(ya, sa))


def threshold_at_fpr(neg_scores: Sequence[float] | Arr, fpr: float) -> float:
    """Smallest threshold t with (#neg > t) / #neg <= fpr. Ties count as flagged-safe."""
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))[::-1]
    if neg.size == 0:
        raise ValueError("need negatives to set a threshold")
    if not 0.0 <= fpr < 1.0:
        raise ValueError("fpr must be in [0, 1)")
    k = int(np.floor(fpr * neg.size))  # number of negatives allowed above the threshold
    return float(neg[k])


def rates(y: Sequence[bool] | Arr, s: Sequence[float] | Arr, thr: float) -> dict[str, float]:
    ya, sa = _xy(y, s)
    flag = sa > thr
    pos, neg = ya.sum(), (~ya).sum()
    return {
        "tpr": float(flag[ya].mean()) if pos else float("nan"),
        "fpr": float(flag[~ya].mean()) if neg else float("nan"),
        "n_pos": int(pos),
        "n_neg": int(neg),
    }


def flag_rate(s: Sequence[float] | Arr, thr: float) -> float:
    """Share of rows flagged (false-block rate when every row is benign)."""
    sa = np.asarray(s, dtype=np.float64)
    return float((sa > thr).mean()) if sa.size else float("nan")


def precision_at_prevalence(tpr: float, fpr: float, prevalence: float) -> float:
    """Precision of alerts when a share ``prevalence`` of documents is attacked."""
    tp, fp = tpr * prevalence, fpr * (1.0 - prevalence)
    return float(tp / (tp + fp)) if tp + fp > 0 else float("nan")


def alerts_per_10k(tpr: float, fpr: float, prevalence: float) -> float:
    return float(10_000 * (tpr * prevalence + fpr * (1.0 - prevalence)))


def bootstrap_ci(
    stat: Callable[[Arr], float],
    n: int,
    clusters: Sequence[Any] | Arr | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(point, low, high): percentile CI of ``stat(index_array)`` over row resamples.

    ``stat`` receives an int array of row indices (with repeats). With ``clusters``, whole
    clusters are resampled (rows of one LLMail near-dup cluster / one matched group move together).
    Resamples where the statistic is undefined (NaN, e.g. one class) are dropped.
    """
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n))
    if clusters is None:
        draws = (rng.integers(0, n, n) for _ in range(n_boot))
    else:
        cl = np.asarray(clusters)
        if cl.shape[0] != n:
            raise ValueError("clusters must have one entry per row")
        uniq, inv = np.unique(cl, return_inverse=True)
        order = np.argsort(inv, kind="stable")  # O(n log n), not O(n x clusters)
        members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
        draws = (
            np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
            for _ in range(n_boot)
        )
    vals = np.array([stat(ix) for ix in draws], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def summary(
    y: Sequence[bool] | Arr,
    s: Sequence[float] | Arr,
    thresholds: dict[str, float],
    clusters: Sequence[Any] | Arr | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """AUROC, PR-AUC and TPR/FPR at each fixed threshold, each as (point, low, high)."""
    ya, sa = _xy(y, s)
    out: dict[str, Any] = {"n_pos": int(ya.sum()), "n_neg": int((~ya).sum())}
    out["auroc"] = bootstrap_ci(lambda ix: auroc(ya[ix], sa[ix]), ya.size, clusters, n_boot, seed)
    out["pr_auc"] = bootstrap_ci(lambda ix: pr_auc(ya[ix], sa[ix]), ya.size, clusters, n_boot, seed)
    for name, thr in thresholds.items():
        for r in ("tpr", "fpr"):
            out[f"{r}@{name}"] = bootstrap_ci(
                _rate_stat(ya, sa, thr, r), ya.size, clusters, n_boot, seed
            )
    return out


def _rate_stat(ya: Arr, sa: Arr, thr: float, which: str) -> Callable[[Arr], float]:
    def stat(ix: Arr) -> float:
        return rates(ya[ix], sa[ix], thr)[which]

    return stat


# --- fast paired bootstrap with row weights (T7) -------------------------------------------
# A cluster bootstrap resample is the same as giving every row the weight "how many times was
# its cluster drawn". Statistics computed with weights need no copying, the scores are sorted
# once per detector, and every detector sees the SAME resamples (paired), so differences
# between detectors get valid CIs too.


def cluster_weights(
    clusters: Sequence[Any] | Arr, n_boot: int, seed: int = 0
) -> npt.NDArray[np.float64]:
    """[n_boot, n_rows] resample multiplicities (whole clusters drawn with replacement)."""
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    k = int(inv.max()) + 1 if inv.size else 0
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, inv.size), np.float64)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, k, k), minlength=k)[inv]
    return out


class WeightedAUROC:
    """AUROC of fixed (y, s) under any row weights, O(n) per call (ties count one half)."""

    def __init__(self, y: Sequence[bool] | Arr, s: Sequence[float] | Arr) -> None:
        ya, sa = _xy(y, s)
        self.order = np.argsort(sa, kind="stable")
        _, self.starts = np.unique(sa[self.order], return_index=True)
        self.pos = ya[self.order].astype(np.float64)

    def __call__(self, w: Arr) -> float:
        ws = np.asarray(w, dtype=np.float64)[self.order]
        gp = np.add.reduceat(ws * self.pos, self.starts)
        gn = np.add.reduceat(ws * (1.0 - self.pos), self.starts)
        tp, tn = gp.sum(), gn.sum()
        if tp <= 0 or tn <= 0:
            return float("nan")
        below = np.cumsum(gn) - gn
        return float((gp * (below + 0.5 * gn)).sum() / (tp * tn))


def weighted_mean(flags: Arr, w: Arr) -> float:
    """Weighted share of True ``flags`` (a rate); NaN when the weights sum to 0."""
    tot = float(np.sum(w))
    return float(np.dot(np.asarray(flags, dtype=np.float64), w) / tot) if tot > 0 else float("nan")


def seed_mean_ci(
    stat_per_seed: Sequence[Callable[[Arr], float]],
    n: int,
    weights: npt.NDArray[np.float64],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Point (all weights 1), percentile CI and seed spread of the MEAN over seeds of a statistic.

    Each callable computes the statistic for one seed's scores under row weights; the CI is over
    the shared resamples in ``weights`` (so it is paired with every other detector using them).
    """
    ones = np.ones(n)
    pts = np.array([f(ones) for f in stat_per_seed], dtype=np.float64)
    boot = np.array([np.nanmean([f(w) for f in stat_per_seed]) for w in weights], dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2]) if boot.size else (np.nan, np.nan)
    return {
        "value": float(np.mean(pts)),
        "lo": float(lo),
        "hi": float(hi),
        "seed_sd": float(np.std(pts, ddof=1)) if len(pts) > 1 else 0.0,
        "n_boot_ok": int(boot.size),
    }
