"""Chapter 3 | Sample spaces, events and probability rules."""

import numpy as np

def normalize(shares):
    w = np.asarray(shares, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("Supply a single nonempty list.")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Use finite, nonnegative shares.")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The total must be finite and positive.")
    return w / total

def event_probability(p, mask):
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != p.shape:
        raise ValueError("Use one True or False per outcome.")
    return float(p[mask].sum())

words = np.array(["left", "right", "around", "back"])
p = normalize([5, 3, 1, 1])
buttons = (words == "left") | (words == "right")
print(p, event_probability(p, buttons))


rng = np.random.default_rng(2026)
draws = rng.integers(1, 21, size=100_000)
a = draws <= 8
b = (draws >= 6) & (draws <= 12)

events = {
    "A": a, "B": b, "at least one": a | b,
    "both": a & b, "exactly one": a ^ b,
    "neither": ~(a | b),
}
for name, mask in events.items():
    print(name, int(mask.sum()), round(float(mask.mean()), 5))


assert (a | b).sum() == a.sum() + b.sum() - (a & b).sum()
assert (a | b).sum() + (~(a | b)).sum() == len(draws)


word_rng = np.random.default_rng(17)
tickets = word_rng.integers(0, 10, size=100_000)
print((tickets < 8).mean())


from scipy.stats import rv_discrete

codes = np.arange(4)
model = rv_discrete(values=(codes, p))
library_p = model.pmf(codes)
np.testing.assert_allclose(library_p, p)
np.testing.assert_allclose(model.pmf([0, 1]).sum(), 0.8)

sample = model.rvs(size=100_000,
                   random_state=np.random.default_rng(42))
print((sample < 2).mean())


from itertools import product, combinations

pairs = list(product(range(1, 7), repeat=2))
hit = [x + y in (2, 7) for x, y in pairs]
assert len(pairs) == 36 and sum(hit) == 7
np.testing.assert_allclose(np.mean(hit), 7 / 36)

# For the audit, assign the errors to items 0 and 1.
groups = list(combinations(range(10), 3))
found = [0 in group or 1 in group for group in groups]
assert len(groups) == 120 and sum(found) == 64
np.testing.assert_allclose(np.mean(found), 8 / 15)


regions = np.array([
    [0, 0, 0, 675], [1, 0, 0, 110], [0, 1, 0, 75],
    [0, 0, 1, 55],  [1, 1, 0, 40],  [1, 0, 1, 20],
    [0, 1, 1, 15],  [1, 1, 1, 10],
])
counts = regions[:, 3]
flags = regions[:, :3].astype(bool)
x, y, z = flags.T
totals = [counts[m].sum() for m in
          (x, y, z, x & y, x & z, y & z, x & y & z)]
assert totals == [180, 140, 100, 50, 30, 25, 10]
number = flags.sum(axis=1)
assert counts.sum() == 1000
assert counts[number >= 1].sum() == 325
assert counts[number >= 2].sum() == 85


from sklearn.datasets import load_digits

images = load_digits().images
assert images.shape == (1797, 8, 8)
ink = images.sum(axis=(1, 2))
edges = images[:, :, [0, 7]]
edge_max = edges.max(axis=(1, 2))
heavy = ink >= 360
edge = edge_max >= 5

for i in [0, 26, 263, 430]:
    print(i, ink[i], edge_max[i], heavy[i], edge[i])


regions = [heavy & ~edge, heavy & edge,
           ~heavy & edge, ~heavy & ~edge]
assert (np.sum(regions, axis=0) == 1).all()
print([int(mask.sum()) for mask in regions])

review = heavy | edge
alerts = int(heavy.sum()) + int(edge.sum())
shared = int((heavy & edge).sum())
needed = int(review.sum())
assert needed == alerts - shared
print(needed, review.mean(), 250 - needed)


strict = (ink > 360) | edge
dropped = (ink == 360) & ~edge
assert np.array_equal(review & ~strict, dropped)
print(int((ink == 360).sum()), int(dropped.sum()), int(strict.sum()))
