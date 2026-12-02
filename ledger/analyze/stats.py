"""Exact statistics for per-prompt noise floors: Fisher's exact test, its exact power, sample size, intervals.

Pure Python (`math` and `statistics` only), so every number can be recomputed anywhere. The p-values match
`scipy.stats.fisher_exact(table, alternative="two-sided")` and R's `fisher.test()`.

Notation: a baseline arm with k0 events in n0 outcomes and a run arm with k1 events in n1 outcomes.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from functools import lru_cache
from statistics import NormalDist

# A table counts as "as or less likely than the observed one" if its probability is within this relative
# tolerance of the observed probability. Same convention as R's fisher.test (1 + 1e-7), so exact ties are
# not lost to floating-point error.
TIE_TOLERANCE = 1 + 1e-7
# Binomial outcomes rarer than this contribute nothing visible to a power calculation and are skipped.
NEGLIGIBLE = 1e-16

FORMULA = (
    "n = (z_a * sqrt(2 * pbar * (1 - pbar)) + z_b * sqrt(p0 * (1 - p0) + p1 * (1 - p1)))^2 / d^2; "
    "n_cc = (n / 4) * (1 + sqrt(1 + 4 / (n * d)))^2; N_formula = ceil(n_cc); "
    "where p0, p1 = the shift's from and to rates, pbar = (p0 + p1) / 2, d = |p1 - p0|, "
    "z_a = Phi^-1(1 - alpha_per_prompt / 2), z_b = Phi^-1(power). "
    "N = the smallest n >= N_formula at which the exact power of the two-sided Fisher test with n outcomes "
    "in each arm, computed by enumerating every pair of binomial outcomes, is at least `power`."
)
FORMULA_SOURCE = (
    "Fleiss, Tytun & Ury (1980), 'A simple approximation for calculating sample sizes for comparing "
    "independent proportions', Biometrics 36:343-346 (continuity-corrected normal approximation to the "
    "power of Fisher's exact test); Fleiss, Levin & Paik, Statistical Methods for Rates and Proportions, "
    "3rd ed., section 4.2."
)


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _check_counts(k: int, n: int) -> None:
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"invalid count {k} of {n}")


def binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(_log_choose(n, k) + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p). Sums the shorter tail outward from k and stops when terms vanish."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    ratio = p / (1 - p)
    if k < (n + 1) * p:  # lower tail: pmf(j - 1) = pmf(j) * j / ((n - j + 1) * ratio), decreasing
        term = binom_pmf(k, n, p)
        total = term
        for j in range(k, 0, -1):
            term *= j / ((n - j + 1) * ratio)
            total += term
            if term < total * 1e-17:
                break
        return min(1.0, total)
    term = binom_pmf(k + 1, n, p)  # upper tail from k + 1: pmf(j + 1) = pmf(j) * (n - j) / (j + 1) * ratio
    total = term
    for j in range(k + 1, n):
        term *= (n - j) / (j + 1) * ratio
        total += term
        if term < total * 1e-17:
            break
    return max(0.0, 1.0 - total)


def _hypergeom(n0: int, n1: int, total: int) -> tuple[int, list[float]]:
    """Distribution of the baseline arm's event count given both arm sizes and the total event count."""
    lo, hi = max(0, total - n1), min(total, n0)
    denom = _log_choose(n0 + n1, total)
    return lo, [math.exp(_log_choose(n0, x) + _log_choose(n1, total - x) - denom) for x in range(lo, hi + 1)]


def fisher_exact(k0: int, n0: int, k1: int, n1: int) -> float:
    """Two-sided p-value of Fisher's exact test of k0/n0 against k1/n1.

    With both margins fixed, the baseline count follows a hypergeometric distribution; the p-value is the
    total probability of every table no more likely than the observed one.
    """
    _check_counts(k0, n0)
    _check_counts(k1, n1)
    lo, probs = _hypergeom(n0, n1, k0 + k1)
    observed = probs[k0 - lo] * TIE_TOLERANCE
    return min(1.0, math.fsum(p for p in probs if p <= observed))


def _rejected(n0: int, n1: int, total: int, alpha: float) -> list[int]:
    """Baseline counts x for which the table (x, total - x) has a two-sided Fisher p-value <= alpha."""
    lo, probs = _hypergeom(n0, n1, total)
    ordered = sorted(probs)
    cumulative = []
    running = 0.0
    for p in ordered:
        running += p
        cumulative.append(running)
    out = []
    for i, p in enumerate(probs):
        j = bisect_right(ordered, p * TIE_TOLERANCE)
        if cumulative[j - 1] <= alpha:
            out.append(lo + i)
    return out


def _support(n: int, p: float) -> dict[int, float]:
    pmf = {k: binom_pmf(k, n, p) for k in range(n + 1)}
    return {k: v for k, v in pmf.items() if v > NEGLIGIBLE}


@lru_cache(maxsize=4096)
def exact_power(n0: int, n1: int, p0: float, p1: float, alpha: float) -> float:
    """Probability that Fisher's two-sided test flags (p <= alpha) when the baseline's true rate is p0 and
    the run's is p1, by enumerating every pair of binomial outcomes."""
    a, b = _support(n0, p0), _support(n1, p1)
    power = 0.0
    for total in range(min(a) + min(b), max(a) + max(b) + 1):
        for x in _rejected(n0, n1, total, alpha):
            y = total - x
            if x in a and y in b:
                power += a[x] * b[y]
    return min(1.0, power)


def sample_size(p0: float, p1: float, alpha: float, power: float) -> dict[str, float | int]:
    """Per-arm sample size to detect p0 -> p1 with a two-sided test at level alpha (see FORMULA)."""
    if not (0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0) or p0 == p1:
        raise ValueError("the shift needs two different rates between 0 and 1")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must be strictly between 0 and 1")
    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    pbar = (p0 + p1) / 2
    d = abs(p1 - p0)
    n = (z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / d**2
    n_cc = (n / 4) * (1 + math.sqrt(1 + 4 / (n * d))) ** 2
    return {
        "z_alpha": z_a,
        "z_power": z_b,
        "n_normal": n,
        "n_continuity_corrected": n_cc,
        "n": math.ceil(n_cc),
    }


def required_n(
    p0: float, p1: float, alpha: float, power: float, max_factor: int = 4
) -> dict[str, float | int]:
    """The formula's N, then the smallest n >= it whose exact Fisher power reaches the target."""
    ss = sample_size(p0, p1, alpha, power)
    n = int(ss["n"])
    limit = max_factor * n + 10
    while exact_power(n, n, p0, p1, alpha) < power:
        n += 1
        if n > limit:
            raise ValueError(f"exact power did not reach {power} by n = {limit}")
    return {**ss, "n_formula": int(ss["n"]), "n": n, "exact_power": exact_power(n, n, p0, p1, alpha)}


def flag_limits(k0: int, n0: int, n1: int, alpha: float) -> tuple[int | None, int | None]:
    """For a run of n1 outcomes against a baseline of k0/n0: the nearest run event counts below and above the
    baseline rate that Fisher's test would flag at alpha (None if no count on that side is flagged)."""
    _check_counts(k0, n0)
    center = k0 * n1 / n0
    low = high = None
    for k1 in range(math.ceil(center) - 1, -1, -1):
        if fisher_exact(k0, n0, k1, n1) <= alpha:
            low = k1
            break
    for k1 in range(math.floor(center) + 1, n1 + 1):
        if fisher_exact(k0, n0, k1, n1) <= alpha:
            high = k1
            break
    return low, high


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided confidence interval for a binomial rate, by bisection."""
    _check_counts(k, n)
    tail = (1 - confidence) / 2

    def solve(f, want: float) -> float:  # f increasing in p on [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid) < want:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p), tail)  # P(X >= k | p) = tail
    high = 1.0 if k == n else solve(lambda p: -binom_cdf(k, n, p), -tail)  # P(X <= k | p) = tail
    return low, high
