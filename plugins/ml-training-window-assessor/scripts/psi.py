"""Population Stability Index between a reference sample and a newer one.

    from psi import psi
    psi(current_period_values, extension_period_values)

The bins come from the reference sample only. Values that hold a large share of
it (zeros, flags, small category codes) get a bin each; the rest is cut at the
reference quantiles, with open ends so that shifted data cannot fall outside.
Standard library only.
"""
import math
from bisect import bisect_left
from collections import Counter
from statistics import quantiles


def _clean(values):
    return [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]


def psi(expected, actual, bins=10):
    expected, actual = _clean(expected), _clean(actual)
    if not expected or not actual:
        raise ValueError("both samples need at least one non-missing value")
    heavy = {v for v, n in Counter(expected).items() if n / len(expected) >= 1 / bins}
    rest = [v for v in expected if v not in heavy]
    edges = sorted(set(quantiles(rest, n=bins))) if len(rest) > 1 else []

    def bin_of(value):
        return ("value", value) if value in heavy else ("range", bisect_left(edges, value))

    before = Counter(map(bin_of, expected))
    after = Counter(map(bin_of, actual))
    total = 0.0
    for key in before.keys() | after.keys():
        a = max(before[key] / len(expected), 0.001)
        b = max(after[key] / len(actual), 0.001)
        total += (b - a) * math.log(b / a)
    return total
