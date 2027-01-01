"""Chapter 8 | Bernoulli, binomial, categorical and multinomial distributions."""

import numpy as np

def integer(x):
    return (isinstance(x, (int, np.integer))
            and not isinstance(x, bool))

def choose(n, k):
    if not integer(n) or n < 0:
        raise ValueError("Use a nonnegative integer n.")
    if not integer(k) or k < 0 or k > n:
        return 0
    n, k = int(n), int(k)
    result = 1
    for i in range(1, k + 1):
        result = result * (n - i + 1) // i
    return result

def bin_mass(n, k, p):
    if not 0 <= p <= 1:
        raise ValueError("p must lie in [0, 1].")
    ways = choose(n, k)
    if ways == 0:
        return 0.0
    return ways * p**k * (1 - p)**(n - k)

mass = np.array([bin_mass(10, k, 0.2) for k in range(11)])
print(mass[:3], mass[3:].sum())
np.testing.assert_allclose(mass.sum(), 1)


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("Use a list of at least two chances.")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Use finite probabilities in [0, 1].")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("The probabilities must sum to 1.")
    return p / p.sum()

def multi_mass(n, counts, p):
    p = probabilities(p)
    if not integer(n) or n < 0:
        raise ValueError("Use a nonnegative integer n.")
    if len(counts) != len(p):
        raise ValueError("Use one count per probability.")
    if any(not integer(k) or k < 0 for k in counts):
        return 0.0
    if sum(counts) != n:
        return 0.0
    left, ways, weight = int(n), 1, 1.0
    for k, chance in zip(counts, p):
        ways *= choose(left, k)
        weight *= chance**k
        left -= int(k)
    return ways * weight

route = [0.5, 0.3, 0.2]
print(multi_mass(4, [2, 1, 1], route))
print(multi_mass(6, [3, 2, 1], route))


def draw_labels(rng, p, shape):
    p = probabilities(p)
    cuts = p.cumsum()[:-1]
    u = rng.random(shape)
    return np.searchsorted(cuts, u, side="right")

def tally(labels, classes):
    columns = []
    for j in range(classes):
        columns.append((labels == j).sum(axis=1))
    return np.column_stack(columns)

rng = np.random.default_rng(808)
runs = 200_000
labels = draw_labels(rng, route, (runs, 6))
counts = tally(labels, 3)
first = labels[:, 0]
print(np.bincount(first, minlength=3) / runs)
print(counts.mean(axis=0))
assert (counts.sum(axis=1) == 6).all()


handoff = rng.random((runs, 10)) < 0.2
X = handoff.sum(axis=1)
print(handoff[:, 0].mean(), X.mean(), X.var())
print((X > 2).sum(), (X > 2).mean())

match = (counts == [3, 2, 1]).all(axis=1)
one_h = counts[:, 2] == 1
print(match.sum(), match.mean(), one_h.sum())
print(match[one_h].mean())

answers = counts[:, 0]
questions = counts[:, 1]
cov = ((answers - answers.mean()) *
       (questions - questions.mean())).mean()
print(cov)


words = draw_labels(rng, [0.45, 0.35, 0.20], runs)
print((words == 1).mean(), (words != 0).mean())

votes = rng.random((runs, 3)) < 0.8
print((votes.sum(axis=1) >= 2).mean(), votes[:, 0].mean())

passes = rng.random((runs, 6)) < 0.4
print(passes[:, :5].any(axis=1).mean())
print(passes.any(axis=1).mean())

sun1 = rng.random(runs) < 0.6
sun2 = rng.random(runs) < np.where(sun1, 0.8, 0.3)
fresh = rng.random(runs) < 0.6
print(sun1.mean(), sun2.mean())
print((sun1 != sun2).mean(), (sun1 != fresh).mean())


replaced = rng.random((runs, 3)) < 3/5
print((replaced.sum(axis=1) == 2).mean())

def sample_distinct(rng, runs, total, marked, n):
    if not all(integer(v) for v in [runs, total, marked, n]):
        raise ValueError("Use integer counts.")
    if runs < 1 or not 0 <= marked <= total or not 0 <= n <= total:
        raise ValueError("Inconsistent population or draw size.")
    hits = np.zeros(runs, dtype=int)
    for i in range(n):
        chance = (marked - hits) / (total - i)
        hits += rng.random(runs) < chance
    return hits

blue = sample_distinct(rng, runs, 5, 3, 3)
print((blue == 2).mean())


from scipy import stats

binary = stats.bernoulli(0.2)
batch = stats.binom(10, 0.2)
six = stats.multinomial(n=6, p=route)
one = stats.multinomial(n=1, p=route)

np.testing.assert_allclose(binary.pmf([0, 1]), [0.8, 0.2])
np.testing.assert_allclose(batch.pmf(np.arange(11)), mass)
np.testing.assert_allclose(batch.sf(2), mass[3:].sum())
np.testing.assert_allclose(one.pmf([0, 1, 0]), 0.3)
np.testing.assert_allclose(six.pmf([3, 2, 1]), 0.135)
np.testing.assert_allclose(six.cov()[0, 1], -0.9)

conditional = six.pmf([3, 2, 1]) / stats.binom.pmf(1, 6, 0.2)
np.testing.assert_allclose(conditional,
                           stats.binom.pmf(3, 5, 5/8))
print(batch.sf(2), conditional)


lib = np.random.default_rng(809)
single = lib.binomial(1, 0.2, size=runs)
totals = lib.binomial(10, 0.2, size=runs)
action = lib.choice(3, size=runs, p=route)
vectors = lib.multinomial(6, route, size=runs)

print(single.mean(), (totals > 2).mean())
print(np.bincount(action, minlength=3) / runs)
print((vectors == [3, 2, 1]).all(axis=1).mean())
print(stats.hypergeom.pmf(2, 5, 3, 3))


for n in range(7):
    for k in range(n + 1):
        a = multi_mass(n, [k, n-k], [0.2, 0.8])
        np.testing.assert_allclose(a, bin_mass(n, k, 0.2))

all_masses = []
for a in range(7):
    for q in range(7 - a):
        h = 6 - a - q
        all_masses.append(multi_mass(6, [a, q, h], route))
np.testing.assert_allclose(sum(all_masses), 1)

assert bin_mass(0, 0, 0.2) == 1
assert bin_mass(3, 0, 0) == 1
assert bin_mass(3, 3, 1) == 1
assert multi_mass(3, [1, 1, 0], route) == 0
assert multi_mass(2, [0, 2], [0, 1]) == 1
assert multi_mass(2, [1, 1], [0, 1]) == 0


from sklearn.datasets import load_digits

pixels, truth = load_digits(return_X_y=True)
train, test = pixels[:1200], pixels[1200:]
scores = []
for digit in range(10):
    template = train[truth[:1200] == digit].mean(axis=0)
    scores.append(((test - template)**2).sum(axis=1))

scores = np.column_stack(scores)
prediction = scores.argmin(axis=1)
ranked = np.sort(scores, axis=1)
review = (ranked[:, 1] - ranked[:, 0]) < 100
wrong = prediction != truth[1200:]

auto = ~review & ~wrong
missed = ~review & wrong
record = np.where(review, 1, np.where(wrong, 2, 0))
freq = np.array([auto.sum(), review.sum(), missed.sum()])
np.testing.assert_array_equal(np.bincount(record), freq)
p_file = freq / len(test)
print(freq, p_file)


size = 20
target = [17, 2, 1]
cell = multi_mass(size, target, p_file)
print(cell, size * p_file)

grid = np.zeros((size + 1, size + 1))
for r in range(size + 1):
    for m in range(size - r + 1):
        grid[m, r] = multi_mass(size, [size-r-m, r, m], p_file)

np.testing.assert_allclose(grid.sum(), 1)
np.testing.assert_allclose(grid[1, 2], cell)
print(grid[:6, :7].sum())


review_mass = grid.sum(axis=0)
tail = np.array([review_mass[c+1:].sum() for c in range(size+1)])
slots = np.flatnonzero(tail < 0.05)[0]
print(tail[2:5], slots)

project_rng = np.random.default_rng(810)
idx = project_rng.integers(0, len(test), size=(runs, size))
sample = tally(record[idx], 3)
print((sample == target).all(axis=1).mean())
print((sample[:, 1] > 2).mean(), (sample[:, 1] > slots).mean())


def distinct_mass(r):
    ways = choose(54, r) * choose(543, 20-r)
    return ways / choose(597, 20)

without = np.array([distinct_mass(r) for r in range(21)])
tail_distinct = np.array([without[c+1:].sum() for c in range(21)])
print(tail_distinct[2:5], np.flatnonzero(tail_distinct < 0.05)[0])

draws = sample_distinct(project_rng, runs, 597, 54, 20)
print((draws > 2).mean(), (draws > 4).mean())


k = np.arange(21)
np.testing.assert_allclose(cell, stats.multinomial.pmf(
    target, n=20, p=p_file))
np.testing.assert_allclose(review_mass,
                           stats.binom.pmf(k, 20, 54/597))
np.testing.assert_allclose(tail,
                           stats.binom.sf(k, 20, 54/597))
np.testing.assert_allclose(without,
                           stats.hypergeom.pmf(k, 597, 54, 20))
np.testing.assert_allclose(tail_distinct,
                           stats.hypergeom.sf(k, 597, 54, 20))
