"""Bootstrap intervals and grader agreement."""

import random

import pytest

from faultline.bench.stats import (
    Estimate,
    cluster_bootstrap,
    cohens_kappa,
    group_by,
    paired_difference,
    percent_agreement,
)


def test_point_estimate_is_the_mean_of_template_means():
    # 3/4 and 0/2: the per-trial mean would be 0.5, the per-template mean is 0.375.
    est = cluster_bootstrap({"a": [1, 1, 1, 0], "b": [0, 0]}, n_resamples=200)
    assert est.value == pytest.approx(0.375)
    assert (est.n_clusters, est.n_obs) == (2, 6)


def test_interval_contains_the_estimate_and_stays_within_the_template_means():
    groups = {"a": [1, 1], "b": [0, 1], "c": [0, 0], "d": [1, 0, 1]}
    est = cluster_bootstrap(groups, n_resamples=2000)
    assert 0 <= est.low <= est.value <= est.high <= 1


def test_same_seed_same_interval_different_seed_different_interval():
    groups = {str(i): [i / 13] for i in range(13)}
    assert cluster_bootstrap(groups, seed=1) == cluster_bootstrap(groups, seed=1)
    assert cluster_bootstrap(groups, seed=1) != cluster_bootstrap(groups, seed=2)


def test_identical_templates_give_a_zero_width_interval():
    est = cluster_bootstrap({t: [1, 0] for t in "abcde"}, n_resamples=500)
    assert est.low == est.value == est.high == 0.5


def test_all_zero_or_all_one_gives_the_exact_bound_not_a_point():
    # 0 of 10 templates: the upper bound solves (1 - p)^10 = 0.025, so p = 0.3085.
    zero = cluster_bootstrap({t: [0, 0] for t in "abcdefghij"})
    assert (zero.value, zero.low) == (0.0, 0.0)
    assert zero.high == pytest.approx(1 - 0.025**0.1)
    one = cluster_bootstrap({t: [1] for t in "abcdefghij"})
    assert one.high == 1.0 and one.low == pytest.approx(0.025**0.1)
    # More templates, a tighter bound.
    assert cluster_bootstrap({str(i): [0] for i in range(60)}).high < 0.07


def test_more_templates_give_a_narrower_interval():
    few = cluster_bootstrap({str(i): [i % 2] for i in range(10)})
    many = cluster_bootstrap({str(i): [i % 2] for i in range(100)})
    assert (many.high - many.low) < (few.high - few.low)


def test_rejects_empty_input_and_bad_confidence():
    with pytest.raises(ValueError, match="no clusters"):
        cluster_bootstrap({})
    with pytest.raises(ValueError, match="no observations"):
        cluster_bootstrap({"a": []})
    with pytest.raises(ValueError, match="confidence"):
        cluster_bootstrap({"a": [1]}, confidence=1.0)


def test_cluster_bootstrap_covers_the_truth_where_the_per_trial_bootstrap_does_not():
    """Simulated benchmarks: each template is easy (95%) or hard (5%) with equal odds, so the
    true rate over the population of templates is 0.5.

    Trials of one template are strongly correlated, which is the case in the real benchmark.
    The cluster interval should contain 0.5 about 95% of the time; treating every trial as
    independent gives intervals about half as wide that miss far more often.
    """
    rng = random.Random(7)
    reps, templates, trials = 200, 20, 5
    cluster_hits = naive_hits = 0
    for rep in range(reps):
        groups = {}
        for t in range(templates):
            p = 0.95 if rng.random() < 0.5 else 0.05
            groups[t] = [int(rng.random() < p) for _ in range(trials)]
        clustered = cluster_bootstrap(groups, n_resamples=500, seed=rep)
        flat = {(t, i): [x] for t, xs in groups.items() for i, x in enumerate(xs)}
        naive = cluster_bootstrap(flat, n_resamples=500, seed=rep)
        cluster_hits += clustered.low <= 0.5 <= clustered.high
        naive_hits += naive.low <= 0.5 <= naive.high
    assert cluster_hits / reps >= 0.88
    assert naive_hits / reps <= 0.80


def test_paired_difference_uses_shared_templates_only():
    a = {"x": [1, 1], "y": [1, 0], "only_a": [1]}
    b = {"x": [0, 1], "y": [0, 0], "only_b": [0]}
    est = paired_difference(a, b, n_resamples=500)
    assert est.n_clusters == 2
    assert est.value == pytest.approx(0.5)  # (0.5 + 0.5) / 2


def test_paired_difference_is_narrower_than_the_two_separate_intervals():
    # Templates differ a lot in difficulty; b is a constant 20 points better on each.
    base = {str(i): [i / 20] for i in range(20)}
    better = {k: [min(1.0, v[0] + 0.2)] for k, v in base.items()}
    diff = paired_difference(better, base)
    single = cluster_bootstrap(base)
    assert diff.low > 0
    assert (diff.high - diff.low) < (single.high - single.low) / 2


def test_paired_difference_needs_a_shared_template():
    with pytest.raises(ValueError, match="share no clusters"):
        paired_difference({"a": [1]}, {"b": [1]})


def test_group_by_collects_per_cluster():
    items = [("t1", True), ("t2", False), ("t1", False)]
    assert group_by(items, lambda r: r[0], lambda r: r[1]) == {"t1": [1.0, 0.0], "t2": [0.0]}


def test_estimate_formatting():
    est = Estimate(value=0.6, low=0.3, high=0.9, n_clusters=10, n_obs=10)
    assert est.pct() == "60% [30, 90]"
    diff = Estimate(value=0.2, low=-0.05, high=0.35, n_clusters=10, n_obs=20)
    assert diff.signed_pct() == "+20 pp [-5, +35]"


def test_kappa_textbook_example():
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15. Observed 0.7, chance 0.5.
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert percent_agreement(a, b) == pytest.approx(0.7)
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_perfect_and_opposite():
    labels = [True, False, True, True, False]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)
    assert cohens_kappa(labels, [not x for x in labels]) < 0


def test_high_agreement_can_still_be_weak_kappa():
    # A judge that says "pass" to everything agrees 90% when 90% pass, yet adds nothing.
    human = [True] * 9 + [False]
    judge = [True] * 10
    assert percent_agreement(human, judge) == pytest.approx(0.9)
    assert cohens_kappa(human, judge) == pytest.approx(0.0)


def test_kappa_undefined_when_both_graders_use_one_label():
    assert cohens_kappa([True] * 4, [True] * 4) is None


def test_agreement_rejects_mismatched_lists():
    with pytest.raises(ValueError, match="differ in length"):
        cohens_kappa([1, 0], [1])
    with pytest.raises(ValueError, match="no labels"):
        percent_agreement([], [])
