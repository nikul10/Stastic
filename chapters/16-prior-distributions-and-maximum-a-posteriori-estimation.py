"""Chapter 16 | Prior distributions and MAP estimation."""

import numpy as np

settings = np.array([0.25, 0.50, 0.75])
weights = np.array([0.6, 0.3, 0.1])
record = np.array([1, 1, 0])
likelihood = np.ones(settings.size)
for bit in record:
    factor = settings if bit == 1 else 1 - settings
    likelihood *= factor

joint = weights * likelihood
evidence = joint.sum()
posterior = joint / evidence
print("Likelihood", likelihood)
print("Evidence and probabilities", evidence, posterior)
print("MLE and MAP", settings[likelihood.argmax()],
      settings[posterior.argmax()])
print("Prediction", (posterior * settings).sum())
np.testing.assert_allclose(posterior, [6/17, 8/17, 3/17])


def update(a, b, k, n):
    if not (np.isfinite([a, b]).all() and a > 0 and b > 0):
        raise ValueError("Need positive finite shapes")
    if not (0 <= k <= n and int(k) == k and int(n) == n):
        raise ValueError("Check counts")
    return a + k, b + (n - k)

def beta_peak(A, B):
    if A < 1 or B < 1:
        return "unbounded"
    if A == B == 1:
        return "all points"
    if A == 1:
        return 0.0
    if B == 1:
        return 1.0
    return (A - 1) / (A + B - 2)

for args in [(2, 6, 2, 5), (2, 6, 0, 40), (1, 1, 0, 3),
             (1, 1, 3, 3), (1, 1, 0, 0), (0.5, 1, 0, 3)]:
    A, B = update(*args)
    print(A, B, beta_peak(A, B), A / (A + B))

first = update(2, 6, 1, 2)
assert update(*first, 1, 3) == update(2, 6, 2, 5)


def midpoint_grid(size):
    return (np.arange(size) + 0.5) / size

def normalize_logs(log_height):
    shifted = log_height - log_height.max()
    scaled = np.exp(shifted)
    return scaled / scaled.sum()

def grid_update(a, b, k, n, size):
    update(a, b, k, n)
    p = midpoint_grid(size)
    lp = (a-1) * np.log(p) + (b-1) * np.log1p(-p)
    ll = k * np.log(p) + (n-k) * np.log1p(-p)
    prior_mass = normalize_logs(lp)
    mass = normalize_logs(lp + ll)
    return p, mass, (prior_mass * np.exp(ll)).sum()

for size in (10, 100, 10_000):
    grid, mass, marginal = grid_update(2, 6, 2, 5, size)
    mode_grid = grid[mass.argmax()]
    mean_grid = (grid * mass).sum()
    area = mass[grid > 0.5].sum()
    print(size, mode_grid, mean_grid, area, marginal)


def draw_prior(rng, size):
    rows = rng.random((size, 7))
    rows.sort(axis=1)
    return rows[:, 1].copy()

rng = np.random.default_rng(1601)
trials = 300_000
latent = draw_prior(rng, trials)
print("Prior sample", latent.mean(), latent.var())
assert abs(latent.mean() - 1/4) < 0.002
assert abs(latent.var() - 1/48) < 0.0005


observed = np.array([1, 0, 0, 1, 0])
x = rng.random((trials, 5)) < latent[:, None]
ordered = (x == observed).all(axis=1)
keep = x.sum(axis=1) == 2
print("Record", ordered.mean(), keep.mean())

rates = latent[keep]
y = rng.random((rates.size, 2)) < rates[:, None]
print("Posterior", rates.size, rates.mean(), rates.var())
print("Above half", (rates > 0.5).mean())
print("Next", y[:, 0].mean(), y.all(axis=1).mean())

def check_fraction(flags, target):
    se = np.sqrt(target * (1-target) / flags.size)
    assert abs(flags.mean() - target) < 5 * se

check_fraction(ordered, 7/330)
check_fraction(keep, 7/33)
check_fraction(rates > 0.5, 299/4096)
check_fraction(y[:, 0], 4/13)
check_fraction(y.all(axis=1), 10/91)


grid, mass, _ = grid_update(2, 6, 2, 5, 100_000)
f_p = mass * grid.size
z = np.log(grid) - np.log1p(-grid)
f_z = f_p * grid * (1-grid)
peak_p = f_p.argmax()
peak_z = f_z.argmax()
print("Original", grid[peak_p])
print("Log odds", z[peak_z], grid[peak_z])

mu_grid = np.linspace(-3, 4, 70_001)
errors = np.array([-1., 1., 3.])
residuals = errors[:, None] - mu_grid[None, :]
sq = (residuals**2).sum(axis=0)
objective = sq + 4 * mu_grid**2
camera = mu_grid[objective.argmin()]
print("Camera", camera)
assert abs(camera - 3/7) < 0.0001


from scipy.stats import beta, betabinom
from scipy.special import betaln
from scipy.optimize import minimize_scalar

dist = beta(4, 9)
fit = minimize_scalar(lambda p: -dist.logpdf(p),
                      bounds=(0, 1), method="bounded")
assert fit.success
print("Peak", fit.x)
print("Mean, variance, tail", dist.mean(),
      dist.var(), dist.sf(0.5))

log_ev = betaln(4, 9) - betaln(2, 6)
event = betabinom.pmf(2, 5, 2, 6)
two = betabinom.pmf(np.arange(3), 2, 4, 9)
print("Evidence", np.exp(log_ev), event)
print("Future", two)

np.testing.assert_allclose(
    [fit.x, dist.mean(), dist.var(), dist.sf(0.5)],
    [3/11, 4/13, 18/1183, 299/4096], atol=1e-5
)
np.testing.assert_allclose(two, np.array([90, 72, 20])/182)


library = np.random.default_rng(1602)
p40 = beta.rvs(2, 46, size=trials, random_state=library)
visitor41 = library.random(trials) < p40
print("After 40 misses", p40.mean(), visitor41.mean())
check_fraction(visitor41, 1/24)

from scipy.stats import norm
def camera_cost(mu):
    data = norm.logpdf(errors, loc=mu, scale=2).sum()
    prior = norm.logpdf(mu, loc=0, scale=1)
    return -data - prior

camera_fit = minimize_scalar(camera_cost)
assert camera_fit.success
print("Gaussian MAP", camera_fit.x)
assert abs(camera_fit.x - 3/7) < 1e-6


from scipy.integrate import quad

def recorder_joint(p):
    return beta.pdf(p, 2, 2) * (p/2) * (1-p/2)**2

den, den_err = quad(recorder_joint, 0, 1)
num, num_err = quad(lambda p: p * recorder_joint(p), 0, 1)
best = minimize_scalar(lambda p: -recorder_joint(p),
                       bounds=(0, 1), method="bounded")
assert best.success
actual = num / den
print("Recorder", den, best.x, actual, actual/2)
np.testing.assert_allclose(
    [den, best.x, actual, actual/2],
    [1/8, 1-1/np.sqrt(5), 19/35, 19/70], atol=1e-5
)


hidden = library.beta(2, 2, size=trials)
hits = library.random((trials, 4)) < hidden[:, None]
saved = library.random((trials, 4)) < 0.5
visible = hits & saved
matches = (visible[:, :3] == [1, 0, 0]).all(axis=1)
new_hit = hits[matches, 3]
new_record = visible[matches, 3]
print("Survivors", matches.sum())
print("Observed rates", new_hit.mean(), new_record.mean())
check_fraction(matches, 1/8)
check_fraction(new_hit, 19/35)
check_fraction(new_record, 19/70)


import numpy as np

news_rng = np.random.default_rng(1616)
articles = 100_000
n = 4
future = 20

def launch(a, b):
    p = news_rng.beta(a, b, size=articles)
    k = news_rng.binomial(n, p)
    return p, k

p_home, k_home = launch(2, 6)
print("Launch counts", np.bincount(k_home))


def forecast(k, n, a=2, b=6):
    return {
        "MLE": k / n,
        "MAP": (k + a - 1) / (n + a + b - 2),
        "Mean": (k + a) / (n + a + b)
    }

home = forecast(k_home, n)
for name, q in forecast(np.arange(n + 1), n).items():
    print(name, q)


def brier(h, m, q):
    loss = h * (1-q)**2 + (m-h) * q**2
    return (loss / m).mean()

h_home = news_rng.binomial(future, p_home)
for name, q in home.items():
    print(name, brier(h_home, future, q))

empty = (k_home == 0)
print("Zero at launch", empty.sum(), h_home[empty].sum())
print(h_home[empty].sum() / (future * empty.sum()))


p_digest, k_digest = launch(6, 2)
digest = forecast(k_digest, n)
updated = forecast(k_digest, n, a=6, b=2)["Mean"]
h_digest = news_rng.binomial(future, p_digest)

for name, q in digest.items():
    print(name, brier(h_digest, future, q))

for p, rules in [(p_home, home), (p_digest, digest)]:
    print("Baseline", (p * (1-p)).mean())
    for name, q in rules.items():
        print(name, ((q - p)**2).mean())


def by_count(k, h):
    rates = []
    for j in range(n + 1):
        group = (k == j)
        count = group.sum()
        rate = h[group].mean() / future if count else np.nan
        rates.append(rate)
    return np.array(rates)

home_next = by_count(k_home, h_home)
digest_next = by_count(k_digest, h_digest)
print(home_next, digest_next)


adjustments = {"MLE": (0, 0), "MAP": (1, 6), "Mean": (2, 8)}

def risk_at(p, n, r, w):
    return (n*p*(1-p) + (r-w*p)**2) / (n+w)**2

for p in (0.25, 0.75):
    for name, (r, w) in adjustments.items():
        print(p, name, risk_at(p, n, r, w))


def risk(mu, n, r, w):
    return (n/6 + w**2/48 + (r-w*mu)**2) / (n+w)**2

for mu, p, rules in [(0.25, p_home, home),
                     (0.75, p_digest, digest)]:
    for name, (r, w) in adjustments.items():
        exact = risk(mu, n, r, w)
        errors = (rules[name] - p)**2
        se = errors.std(ddof=1) / np.sqrt(articles)
        print(mu, name, exact, errors.mean(), se)
        assert abs(errors.mean() - exact) < 5 * se


for size in (4, 40):
    for name, (r, w) in adjustments.items():
        print(size, name, 1/6 + risk(0.75, size, r, w))

print("Updated mean", brier(h_digest, future, updated))
