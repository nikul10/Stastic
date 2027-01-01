"""Chapter 12 | The multivariate Gaussian."""

import numpy as np

rng = np.random.default_rng(1200)
n = 200_000

def standard_draw(size):
    z = np.empty(size)
    filled = 0
    while filled < size:
        count = size - filled
        y = -np.log1p(-rng.random(count))
        chance = np.exp(-0.5 * (y - 1)**2)
        keep = y[rng.random(count) < chance]
        end = filled + len(keep)
        z[filled:end] = keep
        filled = end
    z[rng.random(size) < 0.5] *= -1
    return z

inputs = standard_draw(2 * n).reshape(n, 2)
print("Inputs", inputs.mean(0), inputs.var(0))


def factor(table):
    S = np.asarray(table, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("Expected a square table")
    if not S.size or not np.isfinite(S).all():
        raise ValueError("Need a nonempty finite table")
    if not np.array_equal(S, S.T):
        raise ValueError("Expected symmetry")
    d = len(S)
    L = np.zeros((d, d))
    for i in range(d):
        row = L[i, :i]
        left = S[i, i] - row @ row
        if left <= 0:
            raise ValueError("Need positive definiteness")
        L[i, i] = np.sqrt(left)
        for j in range(i + 1, d):
            shared = L[j, :i] @ row
            L[j, i] = (S[j, i] - shared) / L[i, i]
    return L

mu = np.array([0., 0.])
sigma = np.array([[4., 3.], [3., 4.]])
L = factor(sigma)
print("Factor", L)
assert np.allclose(L @ L.T, sigma)


def moments(rows):
    mean = rows.mean(axis=0)
    centered = rows - mean
    cov = (centered.T @ centered) / len(rows)
    return mean, cov

pairs = inputs @ L.T + mu
avg, observed = moments(pairs)
print("Tracker", avg, observed)
xpos, ypos = pairs.T
wide = (xpos + ypos) / np.sqrt(2)
narrow = (xpos - ypos) / np.sqrt(2)
print("Axes", wide.var(), narrow.var())

for rho in [-0.75, 0., 0.75]:
    u, v = inputs.T
    y_link = rho * u + np.sqrt(1 - rho**2) * v
    cloud = np.column_stack((u, y_link))
    print("Cloud", rho, moments(cloud)[1])


def whiten(rows, mean, lower):
    delta = np.asarray(rows, dtype=float) - mean
    z = np.empty_like(delta, dtype=float)
    for i in range(len(lower)):
        shared = z[:, :i] @ lower[i, :i]
        z[:, i] = (delta[:, i] - shared) / lower[i, i]
    return z

def squared(rows, mean, lower):
    z = whiten(rows, mean, lower)
    return (z**2).sum(axis=1)

def density(rows, mean, lower):
    d = len(lower)
    d2 = squared(rows, mean, lower)
    scale = (2 * np.pi)**(d / 2) * lower.diagonal().prod()
    return np.exp(-d2 / 2) / scale

spots = np.array([[2., 2.], [2., -2.]])
dist = squared(spots, mu, L)
heights = density(spots, mu, L)
print("Spots", dist, heights, heights[0] / heights[1])
assert np.allclose(whiten(pairs, mu, L), inputs)


d2 = squared(pairs, mu, L)
cut = -2 * np.log(0.05)
print("Mean square distance", d2.mean())
print("One coordinate", (np.abs(xpos) <= 2).mean())
for q in [1., 4., cut]:
    print(q, (d2 <= q).mean(), 1 - np.exp(-q / 2))

a, c = sigma[0]
b = sigma[1, 1]
center = mu[1] + c / a * (2 - mu[0])
spread = np.sqrt(b - c**2 / a)
at_two = center + spread * standard_draw(n)
print("Conditional", at_two.mean(), at_two.var())
print("Above zero", (at_two > 0).mean())
print("Costs", (at_two**2).mean(),
      ((at_two - center)**2).mean())

band = ypos[np.abs(xpos - 2) < 0.05]
print("Narrow band", len(band), band.mean(), band.var())


sign = np.where(rng.random(n) < 0.5, -1., 1.)
first = inputs[:, 0]
second = sign * first
cross = np.column_stack((first, second))
print("Cross", moments(cross))
print("Exact cancellation", (first + second == 0).mean())

for off in (7., 6.):
    try:
        factor([[4., off], [off, 9.]])
    except ValueError as error:
        print("Rejected", off, error)
    else:
        raise AssertionError("Expected factor to fail")

mu3 = np.array([1., 2., 3.])
sigma3 = np.array([[4., 2., -2.],
                   [2., 5., 1.],
                   [-2., 1., 11.]])
L3 = factor(sigma3)
z3 = whiten([[5., 2., 3.]], mu3, L3)
print("Three inputs", z3, (z3**2).sum())


from scipy.stats import chi2, multivariate_normal, norm

ref_L = np.linalg.cholesky(sigma)
values, vectors = np.linalg.eigh(sigma)
print("Eigenvalues", values)
print("Directions in columns", vectors)

model = multivariate_normal(mean=mu, cov=sigma)
ref_dist = np.linalg.solve(ref_L, (spots - mu).T)
ref_d2 = (ref_dist**2).sum(axis=0)
print("SciPy density", model.pdf(spots))
print("SciPy cutoff", chi2.ppf(0.95, df=2))
print("One coordinate", norm.cdf(1) - norm.cdf(-1))
print("Above zero", norm.sf(0, loc=center, scale=spread))

assert np.allclose(L, ref_L)
assert np.allclose(L3, np.linalg.cholesky(sigma3))
assert np.allclose(dist, ref_d2)
assert np.allclose(heights, model.pdf(spots))
assert np.isclose(cut, chi2.ppf(0.95, df=2))


other = np.random.default_rng(1201)
library_pairs = other.multivariate_normal(mu, sigma, n)
lib_mean = library_pairs.mean(axis=0)
lib_cov = np.cov(library_pairs, rowvar=False, ddof=0)
print("Library", lib_mean, lib_cov)

ref_z = np.linalg.solve(ref_L, (library_pairs - mu).T)
ref_q = (ref_z**2).sum(axis=0)
print("Library coverage", (ref_q <= cut).mean())

for batch in (pairs, library_pairs):
    mean_check, cov_check = moments(batch)
    assert np.max(np.abs(mean_check - mu)) < 0.04
    assert np.max(np.abs(cov_check - sigma)) < 0.09
    share = (squared(batch, mu, L) <= cut).mean()
    assert abs(share - 0.95) < 0.005


import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
pairs = iris.data[iris.target == 0, :2]
train, test = pairs[:35], pairs[35:]
x = train[:, 0]
y = train[:, 1]
mx, my = x.mean(), y.mean()
dx, dy = x - mx, y - my
a = (dx**2).mean()
b = (dy**2).mean()
c = (dx * dy).mean()
cov = np.array([[a, c], [c, b]])
print(mx, my, cov)


assert a > 0
slope = c / a
variance = b - c**2 / a
assert variance > 0
sd = np.sqrt(variance)

def predict(length):
    return my + slope * (length - mx)

lengths = test[:, 0]
pred = predict(lengths)
lo, hi = pred - 1.96 * sd, pred + 1.96 * sd
print(slope, variance, sd)
print(lengths[0], pred[0], lo[0], hi[0])


widths = test[:, 1]
base_error = widths - my
model_error = widths - pred
base_mse = (base_error**2).mean()
model_mse = (model_error**2).mean()
inside = (lo <= widths) & (widths <= hi)
print(base_mse, model_mse)
print(inside.sum(), len(test), inside.mean())
print(test[~inside])
print(lo[~inside], hi[~inside])


rng = np.random.default_rng(1211)
n_sim = 200_000
z1 = rng.standard_normal(n_sim)
z2 = rng.standard_normal(n_sim)
sim_x = mx + np.sqrt(a) * z1
sim_y = predict(sim_x) + sd * z2

sim_cov = np.cov(sim_x, sim_y, ddof=0)
print(sim_x.mean(), sim_y.mean())
print(sim_cov)


from scipy.stats import norm

covered = np.abs(sim_y - predict(sim_x)) <= 1.96 * sd
target = norm.cdf(1.96) - norm.cdf(-1.96)
print(covered.mean(), target)
print(1 - model_mse / base_mse)
