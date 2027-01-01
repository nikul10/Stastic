"""Chapter 6 | Random variables, PMFs, PDFs and CDFs."""

import numpy as np

def review_pmf(x):
    values = np.array([0, 1, 2])
    masses = np.array([0.25, 0.50, 0.25])
    return masses[values == x].sum()

def review_cdf(x):
    return sum(review_pmf(k) for k in (0, 1, 2) if k <= x)

for x in [-1, 0, 1, 1.5, 2, 3]:
    print(x, review_pmf(x), review_cdf(x))


rng = np.random.default_rng(606)
n = 500_000
decisions = rng.random((n, 2)) < 0.5
reviews = decisions.sum(axis=1)
frequency = np.bincount(reviews, minlength=3)
mass = frequency / n
cumulative = frequency.cumsum() / n
print(frequency, mass, cumulative)

minutes = np.where(reviews == 0, 0, 2 + 3 * reviews)
print((minutes <= 5).mean(), (minutes < 5).mean())


scores = np.array([0.2, 0.5, 0.9])
totals = np.array([0.35, 0.80, 1.00])
weights = np.diff(np.r_[0.0, totals])
draws = rng.choice(scores, size=n, p=weights)
print(weights)
print((draws >= 0.5).mean(), (draws > 0.5).mean())
print(scores[np.searchsorted(totals, 0.80, side="left")])


def timer_pdf(t):
    t = np.asarray(t, dtype=float)
    return np.where((0 <= t) & (t <= 1), 2 * t, 0.0)

def timer_cdf(t):
    t = np.asarray(t, dtype=float)
    return np.clip(t, 0.0, 1.0) ** 2

grid = np.array([-0.1, 0, 0.5, 0.8, 1, 1.1])
print(timer_pdf(grid))
print(timer_cdf(grid))
exact = timer_cdf(0.8) - timer_cdf(0.5)
print(exact)


for strips in (4, 100, 10_000):
    right = np.arange(1, strips + 1) / strips
    area = timer_pdf(right).sum() / strips
    np.testing.assert_allclose(area, 1 + 1 / strips)
    print(strips, area)


times = np.sqrt(rng.random(n))
in_range = (times > 0.5) & (times <= 0.8)
rounded = (times >= 0.795) & (times < 0.805)
print(in_range.sum(), in_range.mean())
print(rounded.sum(), rounded.mean())

def empirical_cdf(sample, x):
    return (sample <= x).mean()

step = empirical_cdf(times, 0.8) - empirical_cdf(times, 0.5)
np.testing.assert_allclose(in_range.mean(), step)
print(empirical_cdf(times, 0.95))


hit = rng.random(n) < 0.20
extra = np.where(hit, 0.0, times)
print((extra == 0).mean())
print((extra <= 0.5).mean())
print(((extra > 0) & (extra <= 0.5)).mean())
print(np.median(extra))

second = np.sqrt(rng.random(n))
assert not np.array_equal(second, times)
first = np.minimum(times, second)
copied = np.minimum(times, times)
print((times <= 0.8).mean(), (first <= 0.8).mean())
np.testing.assert_array_equal(copied, times)


from scipy import stats

review_law = stats.rv_discrete(
    values=([0, 1, 2], [0.25, 0.5, 0.25])
)
timer_law = stats.triang(c=1, loc=0, scale=1)
for x in [-1, 0, 1, 1.5, 2, 3]:
    np.testing.assert_allclose(review_law.pmf(x), review_pmf(x))
    np.testing.assert_allclose(review_law.cdf(x), review_cdf(x))

np.testing.assert_allclose(timer_law.pdf(grid), timer_pdf(grid))
np.testing.assert_allclose(timer_law.cdf(grid), timer_cdf(grid))
np.testing.assert_allclose(timer_law.ppf(0.9), np.sqrt(0.9))
np.testing.assert_allclose(review_law.ppf(0.6), 1)
print(timer_law.cdf(0.8) - timer_law.cdf(0.5))


library_rng = np.random.default_rng(607)
counts_lib = review_law.rvs(size=n, random_state=library_rng)
times_lib = timer_law.rvs(size=n, random_state=library_rng)
print(np.bincount(counts_lib) / n)
print(((times_lib > 0.5) & (times_lib <= 0.8)).mean())


from sklearn.datasets import load_digits

digits = load_digits()
bright = digits.images >= 8
D = bright.sum(axis=(1, 2))
N = D.size
counts = np.bincount(D, minlength=65)
running = counts.cumsum()
pmf = counts / N
cdf = running / N
print(N, D.min(), D.max())
print(counts[23:26], running[23:26])

np.testing.assert_allclose(pmf.sum(), 1)
np.testing.assert_allclose(cdf[-1], 1)
assert np.all(np.diff(cdf) >= 0)


cut = int(np.flatnonzero(10 * running >= 9 * N)[0])
budget = N // 10
higher = np.flatnonzero(D > cut)
tied = np.flatnonzero(D == cut)
slots = budget - higher.size
print(cut, budget, higher.size, tied.size, slots)

assert 0 <= slots <= tied.size
lottery = np.random.default_rng(608)
extra_ids = lottery.choice(tied, size=slots, replace=False)
queue = np.concatenate([higher, extra_ids])
assert np.unique(queue).size == queue.size == budget
assert np.all(D[queue] >= cut)


empirical = stats.ecdf(D).cdf
library_cdf = empirical.evaluate(np.arange(65))
np.testing.assert_allclose(library_cdf, cdf)
quantile = np.quantile(D, 0.90, method="inverted_cdf")
assert quantile == cut

labels = digits.target
for label in [4, 8]:
    group = labels == label
    chosen = group & (D > cut)
    rate = chosen.sum() / group.sum()
    print(label, chosen.sum(), group.sum(), rate)
