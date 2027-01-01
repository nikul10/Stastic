"""Chapter 1 | Descriptive statistics, simulations and mini project."""

import numpy as np

def describe(values, correction=0):
    x = np.asarray(values, dtype=float)
    n = x.size
    if x.ndim != 1 or n == 0 or not np.isfinite(x).all():
        raise ValueError("Use one nonempty list of finite numbers.")
    if correction not in (0, 1) or n <= correction:
        raise ValueError("Use 0 or 1 and keep n - correction positive.")

    mean = x.sum() / n
    ordered = np.sort(x)
    left = (n - 1) // 2
    right = n // 2
    median = (ordered[left] + ordered[right]) / 2
    deviations = x - mean
    q = (deviations * deviations).sum()
    variance = q / (n - correction)
    return mean, median, variance, variance ** 0.5

print(np.round(describe([2, 4, 9]), 4))


rng = np.random.default_rng(2026)

def simulate(cards, n, repeats=100_000):
    if n < 2:
        raise ValueError("Need at least two draws per sample.")
    draws = rng.choice(cards, size=(repeats, n), replace=True)
    means = draws.sum(axis=1, keepdims=True) / n
    errors = draws - means
    q = (errors * errors).sum(axis=1)
    # Each array below holds one result per sample.
    v = q / n
    corrected = q / (n - 1)
    return (means.sum() / repeats, v.sum() / repeats,
            corrected.sum() / repeats)

cards2 = simulate([0, 2], 2)
cards3 = simulate([2, 4, 9], 3)
print(np.round(cards2, 4))
print(np.round(cards3, 4))


def library(values, correction=0):
    x = np.asarray(values, dtype=float)
    return (np.mean(x), np.median(x),
            np.var(x, ddof=correction),
            np.std(x, ddof=correction))

cases = [[2, 4, 9], [2, 4, 24], [1, 0, 1, 1, 0, 1],
         [0, 0, 1, 1], [9, 2, 2, 4], [7, 7, 7]]
for case in cases:
    for correction in (0, 1):
        np.testing.assert_allclose(describe(case, correction),
                                   library(case, correction))
np.testing.assert_allclose(describe([6]), [6, 6, 0, 0])
print("All 13 summary checks passed.")


train = np.array([[0., 0.], [0., 0.], [1., 1.], [1., 1.]])
new = np.array([[2., 2.]])

def scale_column(column, future):
    center, _, _, sd = describe(column)
    scale = sd if sd > 0 else 1.0
    return (future - center) / scale

manual = np.column_stack([
    scale_column(train[:, j], new[:, j]) for j in range(2)
])
print(manual)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(train)
np.testing.assert_allclose(scaler.mean_, [0.5, 0.5])
np.testing.assert_allclose(scaler.var_, [0.25, 0.25])
np.testing.assert_allclose(scaler.scale_, [0.5, 0.5])
np.testing.assert_allclose(manual, [[3., 3.]])
np.testing.assert_allclose(scaler.transform(new), manual)
print(scaler.transform(train))


times = {
    "A": [38, 39, 40, 40, 40, 41, 42, 120],
    "B": [48, 49, 49, 50, 50, 51, 51, 52],
}

def report(values):
    x = np.asarray(values, dtype=float)
    mean, median, variance, sd = describe(x)
    late = int((x > 60).sum())
    return mean, median, variance, sd, late, late / x.size

for name, values in times.items():
    print(name, np.round(report(values), 3).tolist())


alternative = times["A"][:-1] + [44]
print("Alternative A", np.round(report(alternative), 3).tolist())
