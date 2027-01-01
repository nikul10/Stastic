"""Chapter 7 | Expectation and variance."""

import numpy as np

def moments(values, probabilities):
    x = np.asarray(values, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if x.ndim != 1 or p.shape != x.shape or x.size == 0:
        raise ValueError("Use matching nonempty lists.")
    if not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError("Values and weights must be finite.")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be in [0, 1].")
    if not np.isclose(p.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Probabilities must add to one.")
    mean = (p * x).sum()
    variance = (p * (x - mean)**2).sum()
    return mean, variance, np.sqrt(variance)

costs = np.array([0.5, 200.5])
prob = np.array([0.9, 0.1])
print(moments(costs, prob))


def describe(sample):
    x = np.asarray(sample, dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Use a nonempty sample of finite values.")
    center = x.sum() / x.size
    variance = ((x - center)**2).sum() / x.size
    return center, variance, np.sqrt(variance)

attempts = np.array([1, 2, 4])
weights = np.array([0.6, 0.3, 0.1])
print(moments(attempts, weights))
print(moments(attempts**2, weights)[0])

flag_cost = moments([0, 1000], [11/13, 2/13])
print(flag_cost)
np.testing.assert_allclose(flag_cost[0], 2000/13)
np.testing.assert_allclose(flag_cost[1], 22000000/169)


rng = np.random.default_rng(707)
n = 500_000
review = rng.random(n) < 0.10
bills = 0.5 + 200 * review
print(review.sum(), describe(bills))
for forecast in [0.5, 20.5, 40.5]:
    errors = (bills - forecast)**2
    expected = moments((costs - forecast)**2, prob)[0]
    print(forecast, expected, errors.sum() / n)


batches = 40_000
size = 100
decisions = rng.random((batches, size)) < 0.10
separate = 0.5 * size + 200 * decisions.sum(axis=1)
shared = size * (0.5 + 200 * (rng.random(batches) < 0.10))

for total in [separate, shared]:
    average = total / size
    print(describe(total))
    print(describe(average))
    np.testing.assert_allclose(describe(average)[2],
                               describe(total)[2] / size)


fast = rng.random(n) < 0.75
sign = np.where(rng.random(n) < 0.5, -1, 1)
response = np.where(fast, 10 + 2*sign, 30 + 4*sign)
print(describe(response))

fresh = np.sqrt(rng.random(n))
hit = rng.random(n) < 0.20
extra = np.where(hit, 0, fresh)
print(describe(fresh))
print(describe(extra))

group = moments([8, 12, 26, 34], [0.375, 0.375, 0.125, 0.125])
np.testing.assert_allclose(group[:2], [15, 82])


from scipy import stats

attempt_law = stats.rv_discrete(values=(attempts, weights))
review_law = stats.rv_discrete(values=([0, 1], prob))
timer_law = stats.triang(c=1, loc=0, scale=1)

def library_moments(law):
    return law.mean(), law.var(), law.std()

np.testing.assert_allclose(library_moments(attempt_law),
                           moments(attempts, weights))
np.testing.assert_allclose(attempt_law.moment(2), 3.4)

m, v, s = library_moments(review_law)
np.testing.assert_allclose([0.5 + 200*m, 200**2*v, 200*s],
                           moments(costs, prob))

np.testing.assert_allclose(library_moments(timer_law),
                           [2/3, 1/18, np.sqrt(1/18)])
cached_mean = 0.8 * timer_law.mean()
cached_var = 0.8 * timer_law.moment(2) - cached_mean**2
np.testing.assert_allclose([cached_mean, cached_var],
                           [8/15, 26/225])


for data in [bills, separate, shared, response, fresh, extra]:
    reference = (np.mean(data), np.var(data), np.std(data))
    np.testing.assert_allclose(describe(data), reference)

large = np.array([1e9 - 1, 1e9 + 1])
print(np.mean(large**2) - np.mean(large)**2)
print(describe(large)[1], np.var(large))


from sklearn.datasets import load_digits

digits = load_digits()
train = digits.data[:1200]
train_labels = digits.target[:1200]
test = digits.data[1200:]
test_labels = digits.target[1200:]
templates = []
for digit in range(10):
    examples = train[train_labels == digit]
    template = examples.sum(axis=0) / len(examples)
    templates.append(template)

print(train.shape, test.shape)


scores = []
for template in templates:
    difference = test - template
    scores.append((difference**2).sum(axis=1))

scores = np.column_stack(scores)
predicted = scores.argmin(axis=1)
ranked = np.sort(scores, axis=1)
gap = ranked[:, 1] - ranked[:, 0]
bright = (test >= 8).sum(axis=1)

policies = {
    "Automatic": np.zeros(len(test), dtype=bool),
    "Bright": bright > 24,
    "Close": gap < 100,
}


wrong = predicted != test_labels
print(wrong.sum())
prices = np.array([0.5, 200.5, 1000.5])
for name, check in policies.items():
    bill = 0.5 + np.where(check, 200, 1000 * wrong)
    counts = np.array([(bill == c).sum() for c in prices])
    summary = moments(prices, counts / len(bill))
    print(name, counts, np.round(summary, 2))
    print("Reviews", check.sum(), "caught", (check & wrong).sum())
    np.testing.assert_allclose(summary, describe(bill))
    assert counts.sum() == len(test)


from sklearn.neighbors import NearestCentroid

keep = train.max(axis=0) > train.min(axis=0)
reader = NearestCentroid()
reader.fit(train[:, keep], train_labels)
np.testing.assert_allclose(reader.centroids_,
                           np.array(templates)[:, keep])
np.testing.assert_array_equal(reader.predict(test[:, keep]),
                              predicted)
print(keep.sum())
