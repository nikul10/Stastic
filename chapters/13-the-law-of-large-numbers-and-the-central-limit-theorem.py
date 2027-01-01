"""Chapter 13 | The law of large numbers and the central limit theorem."""

import numpy as np

rng = np.random.default_rng(1300)

def waits(shape):
    u = rng.random(shape)
    return -2 * np.log1p(-u)

def running_means(values):
    result = np.empty(len(values))
    avg = 0.0
    for count, x in enumerate(values, start=1):
        avg += (x - avg) / count
        result[count - 1] = avg
    return result

path = waits(2_000)
running = running_means(path)
for n in [1, 4, 16, 64, 256, 1_000, 2_000]:
    print("Running", n, running[n - 1])
assert np.isclose(running[-1], path.mean())


R = 100_000

def batch_means(n, repeats):
    means = np.empty(repeats)
    for start in range(0, repeats, 1000):
        stop = min(start + 1000, repeats)
        block = waits((stop - start, n))
        means[start:stop] = block.sum(axis=1) / n
    return means

averages = {}
for n in [1, 4, 16, 64, 320]:
    means = batch_means(n, R)
    averages[n] = means
    center = means.sum() / R
    sd = np.sqrt(((means - center)**2).sum() / R)
    miss = (np.abs(means - 2) >= 0.5).mean()
    bound = min(1., 4 / (n * 0.5**2))
    print("Batch", n, center, sd, 2 / np.sqrt(n))
    print("Miss", miss, bound)


for n, means in averages.items():
    z = (means - 2) / (2 / np.sqrt(n))
    cdf = [(z <= t).mean().item() for t in [-1, 0, 1]]
    print("Standardized", n, z.mean(), z.std(), cdf)
    print("Within two", (np.abs(z) <= 2).mean())

slow = (averages[64] > 2.5).mean()
fast = (averages[64] <= 1.5).mean()
inside = 1 - slow - fast
print("Tails", fast, slow, inside)


def poisson_cdf(k, mean):
    term = np.exp(-mean)
    total = term
    for j in range(1, k + 1):
        term *= mean / j
        total += term
    return total

def Phi(t, pieces=20_000):
    width = abs(t) / pieces
    x = (np.arange(pieces) + 0.5) * width
    y = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    return 0.5 + np.sign(t) * width * y.sum()

fast_exact = 1 - poisson_cdf(63, 48)
slow_exact = poisson_cdf(63, 80)
middle_exact = 1 - fast_exact - slow_exact
print("Exact", fast_exact, slow_exact, middle_exact)
print("Normal", Phi(-2), 1 - Phi(2), Phi(2) - Phi(-2))


def success_counts(n, prob, repeats):
    out = np.empty(repeats, dtype=int)
    for start in range(0, repeats, 1000):
        stop = min(start + 1000, repeats)
        u = rng.random((stop - start, n))
        out[start:stop] = (u < prob).sum(axis=1)
    return out

correct = success_counts(25, 0.8, R)
print("At least 22", (correct >= 22).mean())
mass = 0.8**25
pass_exact = mass
for k in (25, 24, 23):
    mass *= k / (4 * (26 - k))
    pass_exact += mass
print(pass_exact, 1 - Phi(0.75), 1 - Phi(1))

rare = success_counts(100, 0.01, R)
print("Zero rare events", (rare == 0).mean(), 0.99**100)
print("Normal", Phi((0.5 - 1) / np.sqrt(0.99)))


two_times = 1 + success_counts(4, 0.5, R) / 2
print("Four waits", (np.abs(two_times - 2) >= 1).mean())
print("SD", two_times.std())

original = success_counts(100, 0.8, R)
copied_score = (4 * original) / 400
fresh_score = success_counts(400, 0.8, R) / 400
assert np.array_equal(copied_score, original / 100)
print("Copies", copied_score.mean(), copied_score.std())
print("Fresh", fresh_score.mean(), fresh_score.std())


from scipy.stats import binom, norm, poisson

for t in [-2., -1., 0., 0.75, 1., 2.]:
    print("CDF", t, Phi(t), norm.cdf(t))
    assert abs(Phi(t) - norm.cdf(t)) < 1e-9

assert np.isclose(fast_exact, poisson.sf(63, 48))
assert np.isclose(slow_exact, poisson.cdf(63, 80))
assert np.isclose(pass_exact, binom.sf(21, 25, 0.8))
print("Rare", binom.pmf(0, 100, 0.01))

for n in averages:
    lower = poisson.sf(n - 1, 0.75 * n)
    upper = poisson.cdf(n - 1, 1.25 * n)
    exact_miss = lower + upper
    approx_miss = 2 * norm.sf(0.25 * np.sqrt(n))
    print("Exact vs normal", n, exact_miss, approx_miss)


paths_rng = np.random.default_rng(1301)
series = paths_rng.exponential(2, size=(3, 2_000))
lengths = np.arange(1, 2_001)
traces = series.cumsum(axis=1) / lengths
print("At 1000 and 2000", traces[:, [999, 1999]])
assert np.allclose(traces[0], running_means(series[0]))

draw = np.random.default_rng(1302)
for n in [1, 4, 64]:
    means = draw.exponential(2, size=(R, n)).mean(axis=1)
    z = (means - 2) / (2 / np.sqrt(n))
    print("Figures", n, means.mean(), means.std())
    print("Outside", (means > 8).sum(),
          (np.abs(z) > 4).sum())
    assert abs(means.mean() - 2) < 0.03
    assert abs(z.std() - 1) < 0.02


verify = np.random.default_rng(1303)
camera = verify.normal(0, 3, size=(R, 9)).mean(axis=1)
print("Camera", (np.abs(camera) <= 2).mean())
lib_counts = verify.binomial(25, 0.8, size=R)
print("Library pass", (lib_counts >= 22).mean())

def check_fraction(observed, target, repeats):
    se = np.sqrt(target * (1 - target) / repeats)
    print("Gap and SE", observed - target, se)
    assert abs(observed - target) < 6 * se

check_fraction(slow, slow_exact, R)
check_fraction(fast, fast_exact, R)
check_fraction((correct >= 22).mean(), pass_exact, R)
check_fraction((lib_counts >= 22).mean(), pass_exact, R)
check_fraction((np.abs(camera) <= 2).mean(),
               norm.cdf(2) - norm.cdf(-2), R)


import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
truth = labels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

distances = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
predicted = distances.argmin(axis=1)
errors = (predicted != truth).astype(int)
print(len(errors), errors.sum())
assert len(errors) == 597 and errors.sum() == 71


p = errors.mean()
q = 1 - p
sizes = [20, 100, 400]
print(p, q, p * q)
np.testing.assert_allclose(errors.var(), p * q)
for size in sizes:
    se = np.sqrt(p * q / size)
    print(size, size // 10, se)


rng = np.random.default_rng(1313)
repeats = 50_000

def draw_counts(size):
    counts = np.empty(repeats, dtype=int)
    for start in range(0, repeats, 500):
        count = min(500, repeats - start)
        shape = (count, size)
        block = rng.choice(errors, shape, replace=True)
        counts[start:start + count] = block.sum(axis=1)
    return counts

batch_results = {}
for size in sizes:
    counts = draw_counts(size)
    scores = 1 - counts / size
    passed = counts <= size // 10
    batch_results[size] = passed.mean()
    print(size, scores.mean(), scores.std(), passed.sum())
    print("Pass fraction", passed.mean())


from math import comb
from scipy.stats import binom

by_hand = 0.0
for j in range(3):
    mass = comb(20, j) * p**j * q**(20 - j)
    by_hand += mass
    print(j, mass)

np.testing.assert_allclose(by_hand, binom.cdf(2, 20, p))


from scipy.stats import norm

for size in sizes:
    k = size // 10
    mean_count = size * p
    sd_count = np.sqrt(size * p * q)
    z = (k + 0.5 - mean_count) / sd_count
    approx = norm.cdf(z)
    exact = binom.cdf(k, size, p)
    print(size, z, exact, approx)
    print("Simulation gap", batch_results[size] - exact)


for size in sizes:
    prob = binom.cdf(size // 10, size, p)
    pass_se = np.sqrt(prob * (1 - prob) / repeats)
    gap = abs(batch_results[size] - prob)
    print(size, pass_se, gap)
    assert gap < 6 * pass_se
