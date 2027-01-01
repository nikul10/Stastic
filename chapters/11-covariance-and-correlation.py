"""Chapter 11 | Covariance and correlation."""

import numpy as np

def pair_stats(x, y, ddof=0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Supply two matched columns")
    if ddof not in (0, 1) or len(x) <= ddof:
        raise ValueError("Check the divisor")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Use finite paired observations")
    u = x - x.mean()
    v = y - y.mean()
    xx = (u * u).sum()
    yy = (v * v).sum()
    xy = (u * v).sum()
    cov = xy / (len(x) - ddof)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0, np.nan
    return cov, xy / (np.sqrt(xx) * np.sqrt(yy))

size = np.array([1, 2, 3, 4])
time = np.array([1, 3, 2, 4])
print(pair_stats(size, time))
print(pair_stats(size, time, ddof=1))
print(pair_stats(size, [5, 5, 5, 5]))


middle = np.array([2, 4, 1, 3])
for times in [time, middle, time[::-1]]:
    print("Pairing", pair_stats(size, times))

print("Extra file", pair_stats(np.append(size, 20),
                               np.append(middle, 20)))
print("Milliseconds", pair_stats(size, 1000 * time))
print("Reversed", pair_stats(size, 10 - time))

big_x = size + 1e9
big_y = time + 1e9
raw = (big_x * big_y).mean() - big_x.mean() * big_y.mean()
print("Subtract first", pair_stats(big_x, big_y))
print("Subtract last", raw)


rng = np.random.default_rng(1111)
trials = 200_000
index = rng.integers(0, 4, size=(trials, 4))
xs = size[index]
ys = time[index]
print("First sample", index[0], xs[0], ys[0])

def center_rows(values):
    means = values.mean(axis=1, keepdims=True)
    return values - means

products = center_rows(xs) * center_rows(ys)
sums = products.sum(axis=1)
print("Mean with n", (sums / 4).mean())
print("Mean with n - 1", (sums / 3).mean())


grid = np.arange(-2, 3)
x_grid = np.repeat(grid, 5)
y_grid = np.tile(grid, 5)
print("Grid", pair_stats(x_grid, y_grid))
print("Curve", pair_stats(grid, grid**2))

x = rng.integers(-2, 3, size=trials)
y = x**2
print("Sampled curve", pair_stats(x, y))
print("Zero overall", (y == 0).mean())
print("Zero given x=0", (y[x == 0] == 0).mean())
print("Squared feature", pair_stats(x**2, y))


draw = rng.random(trials)
wrong_a = draw < 0.20
wrong_b = (draw < 0.12) | ((0.20 <= draw) & (draw < 0.38))
print("Both wrong", (wrong_a & wrong_b).mean())
print("B given A", wrong_b[wrong_a].mean())
print("Error indicators", pair_stats(wrong_a, wrong_b))

u = rng.random(trials)
v = rng.random(trials)
start = np.minimum(u, v)
finish = np.maximum(u, v)
print("Clip times", pair_stats(start, finish))


def signs(n):
    return 2 * rng.integers(0, 2, size=n) - 1

a = signs(trials)
b = signs(trials)
rho = 0.5
error1 = 2 * a
error2 = 4 * (rho * a + np.sqrt(1 - rho**2) * b)
average = (error1 + error2) / 2
print("Forecast errors", pair_stats(error1, error2))
for values in [error1, error2, average]:
    print("Mean squared error", (values**2).mean())


def ranks(values):
    values = np.asarray(values)
    result = np.empty(len(values))
    for i, value in enumerate(values):
        below = (values < value).sum()
        tied = (values == value).sum()
        first = below + 1
        last = below + tied
        result[i] = (first + last) / 2
    return result

score_a = np.array([1, 2, 3, 4])
score_b = np.array([1, 3, 3, 10])
rank_a = ranks(score_a)
rank_b = ranks(score_b)
print("Ranks", rank_a, rank_b)
pearson = pair_stats(score_a, score_b)[1]
spearman = pair_stats(rank_a, rank_b)[1]
print("Coefficients", pearson, spearman)


print("Covariance, n")
print(np.cov(size, time, ddof=0))
print("Covariance, n - 1")
print(np.cov(size, time, ddof=1))
print("Correlation")
print(np.corrcoef(size, time))

files = np.column_stack([size, time])
from_columns = np.cov(files, rowvar=False, ddof=0)
np.testing.assert_allclose(from_columns,
                           np.cov(size, time, ddof=0))
for adjustment in [0, 1]:
    c, r = pair_stats(size, time, ddof=adjustment)
    table = np.cov(size, time, ddof=adjustment)
    np.testing.assert_allclose(c, table[0, 1])
    ref_r = np.corrcoef(size, time)[0, 1]
    np.testing.assert_allclose(r, ref_r)


from scipy.stats import pearsonr, rankdata, spearmanr

reference_r = pearsonr(score_a, score_b).statistic
reference_s = spearmanr(score_a, score_b).statistic
np.testing.assert_allclose(rank_b, rankdata(score_b))
np.testing.assert_allclose(pearson, reference_r)
np.testing.assert_allclose(spearman, reference_s)
print("SciPy", reference_r, reference_s)

for left, right in [(start, finish), (error1, error2)]:
    c, r = pair_stats(left, right)
    ref_c = np.cov(left, right, ddof=0)[0, 1]
    np.testing.assert_allclose(c, ref_c)
    ref_r = pearsonr(left, right).statistic
    np.testing.assert_allclose(r, ref_r)
print("Library checks passed")


import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
print(iris.feature_names)
length = iris.data[:, 0]
width = iris.data[:, 1]
species = iris.target
names = iris.target_names
print(names, np.bincount(species))

def describe(a, b):
    da = a - a.mean()
    db = b - b.mean()
    c = (da * db).mean()
    r = c / (a.std() * b.std())
    return c, r

pooled, pooled_r = describe(length, width)
print(length.mean(), width.mean(), pooled, pooled_r)


groups = []
for code, name in enumerate(names):
    keep = species == code
    group_x = length[keep]
    group_y = width[keep]
    weight = len(group_x) / len(length)
    c, r = describe(group_x, group_y)
    mx, my = group_x.mean(), group_y.mean()
    groups.append((weight, mx, my, c))
    print(name, len(group_x), mx, my, c, r)
    check_r = np.corrcoef(group_x, group_y)[0, 1]
    np.testing.assert_allclose(r, check_r)


within = 0.0
between = 0.0
for weight, mx, my, c in groups:
    within += weight * c
    offset_x = mx - length.mean()
    offset_y = my - width.mean()
    between += weight * offset_x * offset_y

print(within, between, within + between)
np.testing.assert_allclose(within + between, pooled)
check = np.cov(length, width, ddof=0)
np.testing.assert_allclose(check[0, 1], pooled)


one_mm, r1 = describe(10 * length, width)
both_mm, r2 = describe(10 * length, 10 * width)
print(one_mm, r1)
print(both_mm, r2)
np.testing.assert_allclose(one_mm, 10 * pooled)
np.testing.assert_allclose(both_mm, 100 * pooled)
np.testing.assert_allclose([r1, r2], [pooled_r, pooled_r])
