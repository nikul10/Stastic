"""Chapter 14 | Sampling, estimators, bias and variance."""

import numpy as np

def assess(values, target):
    t = np.asarray(values, dtype=float)
    m = t.sum() / t.size
    bias = m - target
    var = ((t - m)**2).sum() / t.size
    mse = ((t - target)**2).sum() / t.size
    assert np.isclose(mse, var + bias**2)
    return np.array([m, bias, var, mse])

jobs = np.array([1., 3., 5., 7.])
pairs = []
for i in range(4):
    for j in range(i + 1, 4):
        pairs.append((jobs[i] + jobs[j]) / 2)

T = np.array(pairs)
U = T + 1
V = (T + 3) / 2
for rule in [T, U, V]:
    print(rule, assess(rule, 4))


rng = np.random.default_rng(1402)
trials = 100_000

def srs_indices(N, n, rows):
    if not 1 <= n <= N:
        raise ValueError("Require 1 <= n <= N")
    deck = np.tile(np.arange(N), (rows, 1))
    r = np.arange(rows)
    for i in range(n):
        j = rng.integers(i, N, size=rows)
        old = deck[:, i].copy()
        deck[:, i] = deck[r, j]
        deck[r, j] = old
    return deck[:, :n]

idx = srs_indices(4, 2, trials)
assert np.all(idx[:, 0] != idx[:, 1])
srs_times = jobs[idx].sum(axis=1) / 2
wr_idx = rng.integers(0, 4, size=(trials, 2))
wr_times = jobs[wr_idx].sum(axis=1) / 2
print("Distinct", assess(srs_times, 4))
print("Replacement", assess(wr_times, 4))


file_errors = np.zeros(100, dtype=int)
file_errors[:15] = 1
rates20 = np.empty(trials)
for start in range(0, trials, 1000):
    stop = min(start + 1000, trials)
    ids = srs_indices(100, 20, stop - start)
    rates20[start:stop] = file_errors[ids].sum(axis=1) / 20

def variance_of_rate(rate, N, n):
    return (1 - n / N) * rate * (1 - rate) / (n - 1)

estimated_var = variance_of_rate(rates20, 100, 20)
actual_var = 0.15 * 0.85 / 20 * (100 - 20) / 99
print("Rate", assess(rates20, 0.15))
print("Variances", estimated_var.mean(), actual_var)
print("SEs", np.sqrt(estimated_var).mean(),
      np.sqrt(actual_var))
print("One audit", np.sqrt(variance_of_rate(4/20, 100, 20)))
print("Zero SE", (estimated_var == 0).mean())


coin = (rng.random((trials, 3)) < 0.5).astype(float)
means3 = coin.sum(axis=1) / 3
residuals = coin - means3[:, None]
Q = (residuals**2).sum(axis=1)
print("Divide by 3", assess(Q / 3, 0.25))
print("Divide by 2", assess(Q / 2, 0.25))

def eight_risks(p):
    r = p * (1 - p)
    return np.array([r / 8, (1 + 4 * r) / 100])

for prob in [0.05, 0.25, 0.5, 0.95]:
    k = (rng.random((trials, 8)) < prob).sum(axis=1)
    raw = assess(k / 8, prob)
    smooth = assess((k + 1) / 10, prob)
    print("Risk", prob, raw[-1], smooth[-1])
    print("Theory", eight_risks(prob))


def scores():
    return (rng.random((trials, 2)) < 0.5).sum(axis=1) / 2

first = scores()
second = scores()
choose_first = first >= second
reported = np.where(choose_first, first, second)
new_first = scores()
new_second = scores()
fresh = np.where(choose_first, new_first, new_second)
print("First", assess(first, 0.5))
print("Selected", assess(reported, 0.5))
print("Fresh", assess(fresh, 0.5))


def split_variance(m):
    left = 0.16 / m * (100 - m) / 99
    right = 0.0196 / (40 - m) * (900 - (40 - m)) / 899
    return 0.1**2 * left + 0.9**2 * right

splits = np.arange(1, 40)
variances = split_variance(splits)
best = splits[variances.argmin()]
print("Best", best, 40 - best, split_variance(best))
for m in [4, 9, 10, 20]:
    print("Split", m, 40 - m, np.sqrt(split_variance(m)))


from scipy.stats import binom, hypergeom

outcomes = np.arange(9)
grid = np.linspace(0., 1., 401)
max_gap = 0.
for prob in grid:
    masses = binom.pmf(outcomes, 8, prob)
    t = outcomes / 8
    u = (outcomes + 1) / 10
    exact = np.array([
        (masses * (t - prob)**2).sum(),
        (masses * (u - prob)**2).sum()
    ])
    gap = np.max(np.abs(exact - eight_risks(prob)))
    max_gap = max(max_gap, gap)
print("Largest gap", max_gap)
assert max_gap < 1e-12


library = np.random.default_rng(1403)
law = hypergeom(M=100, n=15, N=20)
counts = law.rvs(size=trials, random_state=library)
print("Count mean and variance", law.mean(), law.var())
print("Zero errors", law.pmf(0))
print("Exactly four", law.pmf(4), (counts == 4).mean())
print("SD of rate", law.std() / 20, (counts / 20).std())

assert np.isclose(law.var() / 20**2, actual_var)
assert np.allclose(Q / 3, coin.var(axis=1, ddof=0))
assert np.allclose(Q / 2, coin.var(axis=1, ddof=1))
assert np.isclose(T.var(), 5 / 3)


for m in [4, 9, 10, 20]:
    difficult = library.hypergeometric(20, 80, m, trials)
    routine = library.hypergeometric(18, 882, 40-m, trials)
    pooled40 = (difficult + routine) / 40
    weighted40 = (0.1 * difficult / m
                  + 0.9 * routine / (40 - m))
    results = assess(weighted40, 0.038)
    expected = split_variance(m)
    print(m, "Pooled", assess(pooled40, 0.038))
    print(m, "Weighted", results)
    assert abs(results[1]) < 6 * np.sqrt(expected / trials)
    assert abs(results[2] / expected - 1) < 0.03


import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

distances = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
pred = distances.argmin(axis=1)
nine = np.flatnonzero(pred == 9)
other = np.flatnonzero(pred != 9)
assert (len(nine), len(other)) == (75, 522)


N = len(test)
w = len(nine) / N
rng = np.random.default_rng(1400)
i = rng.choice(nine, 30, replace=False)
j = rng.choice(other, 30, replace=False)
assert len(np.unique(np.concatenate([i, j]))) == 60

miss9 = (pred[i] != labels[1200 + i]).sum()
miss_rest = (pred[j] != labels[1200 + j]).sum()
pooled = (miss9 + miss_rest) / 60
weighted = w * miss9 / 30 + (1 - w) * miss_rest / 30
print(miss9, miss_rest, pooled, weighted)


v9_hat = variance_of_rate(miss9 / 30, len(nine), 30)
vr_hat = variance_of_rate(miss_rest / 30, len(other), 30)
audit_var = w**2 * v9_hat + (1 - w)**2 * vr_hat
print("Estimated SE", np.sqrt(audit_var))


errors = (pred != labels[1200:]).astype(int)
err9 = errors[nine]
rest = errors[other]
assert (err9.sum(), rest.sum()) == (24, 47)
p9, pr = err9.mean(), rest.mean()
theta = errors.mean()
np.testing.assert_allclose(theta, w * p9 + (1 - w) * pr)
print(p9, pr, theta)
print((p9 + pr) / 2 - theta)


def rate_var(p, size, draws):
    return p * (1 - p) / draws * (size - draws) / (size - 1)

def plan(m, weight):
    v9 = rate_var(p9, len(nine), m)
    vr = rate_var(pr, len(other), 60 - m)
    bias = (weight - w) * (p9 - pr)
    var = weight**2 * v9 + (1 - weight)**2 * vr
    return bias, var

theory = {
    "Pooled 30/30": plan(30, 0.5),
    "Weighted 30/30": plan(30, w),
    "SRS 60": (0.0, rate_var(theta, N, 60)),
    "Weighted 8/52": plan(8, w),
}
for name, (bias, var) in theory.items():
    print(name, bias, np.sqrt(var), var + bias**2)


sim = np.random.default_rng(1401)
R = 100_000

def rates(pop, n):
    bad = int(pop.sum())
    good = len(pop) - bad
    counts = sim.hypergeometric(bad, good, n, size=R)
    return counts / n

r9, rr = rates(err9, 30), rates(rest, 30)
samples = {
    "Pooled 30/30": (r9 + rr) / 2,
    "Weighted 30/30": w * r9 + (1 - w) * rr,
    "SRS 60": rates(errors, 60),
    "Weighted 8/52": w * rates(err9, 8)
                     + (1 - w) * rates(rest, 52),
}


for name, estimates in samples.items():
    differences = estimates - theta
    simulated_bias = differences.mean()
    simulated_mse = (differences**2).mean()
    print(name, simulated_bias, estimates.std(),
          simulated_mse)
    bias, var = theory[name]
    assert abs(simulated_bias - bias) < 6 * np.sqrt(var / R)
    np.testing.assert_allclose(
        simulated_mse, var + bias**2, rtol=0.02, atol=0
    )


options = np.arange(1, 60)
costs = np.array([plan(m, w)[1] for m in options])
winner = options[costs.argmin()]
print("Best split", winner, 60 - winner)
for m in (8, 11, 12, 30):
    print(m, 60 - m, 100 * np.sqrt(plan(m, w)[1]))


for m in (8, 30):
    _, overall_var = plan(m, w)
    nine_var = rate_var(p9, len(nine), m)
    print(m, np.sqrt(overall_var), np.sqrt(nine_var))
