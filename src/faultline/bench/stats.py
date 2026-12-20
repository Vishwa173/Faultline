"""Confidence intervals for benchmark results, and agreement between two graders.

The unit of resampling is the template, not the trial. Trials of one template share its fault,
its difficulty and most of its wording, so they are correlated: ten trials of one template carry
far less information than ten trials of ten templates. Treating them as independent gives
intervals that are too narrow. Every interval here therefore comes from a cluster bootstrap:
resample templates with replacement, recompute the statistic, repeat, take percentiles.

The point estimate of a rate is the mean of the per-template rates, so every template weighs the
same even when some of its trials are missing (infrastructure errors leave no result).

With few templates the percentile interval is itself approximate and tends to be slightly too
narrow; the number of templates is reported beside every interval so a reader can judge it.

When every template scored 0 (or every one scored 1), every resample is identical and the
bootstrap interval collapses to a point, which would claim certainty that 0/10 does not give.
In that case the interval is the exact Clopper-Pearson bound with each template counted as one
trial: 0 of 10 templates gives [0, 31%].
"""

import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a bootstrap confidence interval."""

    value: float
    low: float
    high: float
    n_clusters: int
    n_obs: int
    confidence: float = DEFAULT_CONFIDENCE

    def pct(self) -> str:
        """The estimate as a percentage with its interval, e.g. ``60% [30, 90]``."""
        return f"{self.value:.0%} [{self.low * 100:.0f}, {self.high * 100:.0f}]"

    def signed_pct(self) -> str:
        """A difference as signed percentage points, e.g. ``+20 pp [+5, +35]``."""
        return f"{self.value * 100:+.0f} pp [{self.low * 100:+.0f}, {self.high * 100:+.0f}]"


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _percentile(sorted_xs: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile of already sorted values, ``q`` in [0, 1]."""
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def _bootstrap_mean(
    values: Sequence[float], n_obs: int, n_resamples: int, confidence: float, seed: int
) -> Estimate:
    """Percentile interval for the mean of ``values``, one value per cluster."""
    if not values:
        raise ValueError("no clusters to estimate from")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    rng = random.Random(seed)
    k = len(values)
    means = sorted(_mean(rng.choices(values, k=k)) for _ in range(n_resamples))
    tail = (1 - confidence) / 2
    return Estimate(
        value=_mean(values),
        low=_percentile(means, tail),
        high=_percentile(means, 1 - tail),
        n_clusters=k,
        n_obs=n_obs,
        confidence=confidence,
    )


def _cluster_means(groups: Mapping[Hashable, Sequence[float]]) -> dict[Hashable, float]:
    empty = [g for g, xs in groups.items() if not xs]
    if empty:
        raise ValueError(f"clusters with no observations: {empty}")
    return {g: _mean([float(x) for x in xs]) for g, xs in groups.items()}


def cluster_bootstrap(
    groups: Mapping[Hashable, Sequence[float]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> Estimate:
    """Mean of the per-cluster means, with a cluster bootstrap interval.

    ``groups`` maps each cluster (template) to its observations: 0/1 for pass rates, or any
    number (steps, tokens). The same seed gives the same interval.
    """
    means = _cluster_means(groups)
    n_obs = sum(len(xs) for xs in groups.values())
    values = list(means.values())
    is_rate = all(x in (0, 1) for xs in groups.values() for x in xs)
    if is_rate and len(set(values)) == 1 and values[0] in (0, 1):
        return _all_same_rate(values[0], len(values), n_obs, confidence)
    return _bootstrap_mean(values, n_obs, n_resamples, confidence, seed)


def _all_same_rate(value: float, k: int, n_obs: int, confidence: float) -> Estimate:
    """Exact interval for 0 of k (or k of k) successes, with templates as the trials."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    bound = ((1 - confidence) / 2) ** (1 / k)  # P(k failures | rate) = tail, solved for rate
    low, high = (0.0, 1 - bound) if value == 0 else (bound, 1.0)
    return Estimate(value, low, high, n_clusters=k, n_obs=n_obs, confidence=confidence)


def paired_difference(
    a: Mapping[Hashable, Sequence[float]],
    b: Mapping[Hashable, Sequence[float]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> Estimate:
    """Mean of ``a - b`` over the clusters both have, with a cluster bootstrap interval.

    Pairing by template removes the variation between templates (some are simply harder), so
    the interval is much narrower than comparing two separate intervals. An interval that
    excludes 0 means the difference is unlikely to be resampling noise. Clusters present in
    only one side are left out; the caller should check that ``n_clusters`` is what it expects.
    """
    shared = sorted(set(a) & set(b), key=str)
    if not shared:
        raise ValueError("the two result sets share no clusters")
    ma = _cluster_means({g: a[g] for g in shared})
    mb = _cluster_means({g: b[g] for g in shared})
    diffs = [ma[g] - mb[g] for g in shared]
    n_obs = sum(len(a[g]) + len(b[g]) for g in shared)
    return _bootstrap_mean(diffs, n_obs, n_resamples, confidence, seed)


def group_by(
    items: Iterable[Any], cluster: Callable[[Any], Hashable], metric: Callable[[Any], float]
) -> dict[Hashable, list[float]]:
    """Collect ``metric(item)`` per ``cluster(item)``, ready for :func:`cluster_bootstrap`."""
    groups: dict[Hashable, list[float]] = {}
    for item in items:
        groups.setdefault(cluster(item), []).append(float(metric(item)))
    return groups


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items on which two graders give the same label."""
    _check_pairs(a, b)
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa: agreement between two graders, corrected for agreement by chance.

    1 is perfect agreement, 0 is what two graders guessing at their own label frequencies would
    reach, negative is worse than chance. Returns None when it is undefined: both graders gave
    every item the same single label, so chance agreement is already 1.
    """
    _check_pairs(a, b)
    n = len(a)
    observed = percent_agreement(a, b)
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in ca) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _check_pairs(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise ValueError(f"label lists differ in length: {len(a)} and {len(b)}")
    if not a:
        raise ValueError("no labels to compare")
