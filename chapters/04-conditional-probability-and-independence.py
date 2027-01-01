"""Chapter 4 | Conditional probability and independence."""

import numpy as np

def conditional(target, given, weights=None):
    target = np.asarray(target)
    given = np.asarray(given)
    if target.ndim != 1 or target.shape != given.shape:
        raise ValueError("Use two matching lists of cases.")
    if target.dtype != bool or given.dtype != bool:
        raise ValueError("Use Boolean masks.")
    if weights is None:
        w = np.ones(target.size)
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape != given.shape or not np.isfinite(w).all():
        raise ValueError("Use one finite weight per case.")
    if (w < 0).any():
        raise ValueError("Weights cannot be negative.")
    denominator = w[given].sum()
    if denominator == 0:
        raise ValueError("Condition has zero weight.")
    return w[target & given].sum() / denominator


short = [True, True, False, False]
video = [True, False, True, False]
w = [4, 2, 3, 1]
print(conditional(video, short, w), conditional(short, video, w))


def draw_cards(replace, trials=100_000, seed=2026):
    rng = np.random.default_rng(seed)
    first = rng.integers(0, 5, size=trials)
    if replace:
        second = rng.integers(0, 5, size=trials)
    else:
        slot = rng.integers(0, 4, size=trials)
        second = slot + (slot >= first)
        assert (second != first).all()
    return first < 3, second < 3

kept_out = draw_cards(False)
put_back = draw_cards(True)
for r1, r2 in (kept_out, put_back):
    print(int(r1.sum()), int(r2.sum()), int((r1 & r2).sum()))
    print(r2.mean(), conditional(r2, r1), conditional(r2, ~r1))


import pandas as pd

for r1, r2 in (kept_out, put_back):
    first = np.where(r1, "red", "blue")
    second = np.where(r2, "red", "blue")
    table = pd.crosstab(first, second, normalize="index")
    print(table.round(5))
    np.testing.assert_allclose(table.loc["red", "red"],
                               conditional(r2, r1))
    np.testing.assert_allclose(table.loc["blue", "red"],
                               conditional(r2, ~r1))
    np.testing.assert_allclose(table.sum(axis=1), 1.0)


def independent_counts(both, only_a, only_b, neither):
    cells = (both, only_a, only_b, neither)
    if any(type(c) is not int or c < 0 for c in cells):
        raise ValueError("Use nonnegative Python integer counts.")
    n = sum(cells)
    if n == 0:
        raise ValueError("No population to sample.")
    return n * both == (both + only_a) * (both + only_b)

light = (2, 8, 18, 72)
busy = (15, 15, 10, 10)
pooled = tuple(x + y for x, y in zip(light, busy))
assert independent_counts(*light)
assert independent_counts(*busy)
assert not independent_counts(*pooled)

# Full stream, then review queue with the 00 case removed.
assert independent_counts(1, 1, 1, 1)
assert not independent_counts(1, 1, 1, 0)


assert independent_counts(0, 0, 3, 7)
assert conditional([False, True], [True, False]) == 0
try:
    conditional([False, True], [False, False])
except ValueError as error:
    print(error)
else:
    raise AssertionError("Missing condition was accepted.")


rng = np.random.default_rng(41)
u, v, t = rng.random((3, 100_000))
opening = u < 0.40
prefix = opening & (v < 0.75)
door = prefix & (t < 0.60)
window = prefix & (t >= 0.60) & (t < 0.85)
assert not (door & window).any()
print(prefix.mean(), door.mean(), window.mean(),
      (door | window).mean())


from itertools import combinations

a = np.array([True, True, False, False])
b = np.array([True, False, True, False])
c = a == b
for x, y in combinations([a, b, c], 2):
    cells = [x & y, x & ~y, ~x & y, ~x & ~y]
    assert independent_counts(*(int(m.sum()) for m in cells))

assert (a & b & c).mean() == 1 / 4
assert a.mean() * b.mean() * c.mean() == 1 / 8
assert conditional(c, a & b) == 1


from sklearn.datasets import load_digits

data = load_digits()
images, digit = data.images, data.target
heavy = images.sum(axis=(1, 2)) >= 360
edge = images[:, :, [0, 7]].max(axis=(1, 2)) >= 5

def four_counts(a, b):
    masks = [a & b, a & ~b, ~a & b, ~a & ~b]
    return tuple(int(mask.sum()) for mask in masks)

cells = four_counts(heavy, edge)
assert cells == (6, 141, 99, 1551)
print(pd.crosstab(heavy, edge, margins=True))


overall = edge.mean()
among_heavy = conditional(edge, heavy)
among_light = conditional(edge, ~heavy)
reverse = conditional(heavy, edge)
print(overall, among_heavy, among_light, reverse)
print("Percentage point change:", 100 * (among_heavy - overall))
print("Independent in this file?", independent_counts(*cells))

reconstructed = (heavy.mean() * among_heavy
                 + (~heavy).mean() * among_light)
np.testing.assert_allclose(reconstructed, overall)


for j in range(10):
    eligible = heavy & (digit == j)
    n = int(eligible.sum())
    hits = int((eligible & edge).sum())
    if n == 0:
        print(j, hits, n, "undefined")
    else:
        rate = conditional(edge, eligible)
        print(j, hits, n, f"{rate:.2%}")
