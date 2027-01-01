"""Chapter 15 | Maximum likelihood estimation."""

import numpy as np

x = np.array([1, 0, 0, 1, 0])

def click_loglik(y, p):
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("Need a nonempty list")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Outcomes must be 0 or 1")
    if not 0 <= p <= 1:
        raise ValueError("Probability outside [0, 1]")
    k = int(y.sum())
    misses = y.size - k
    if p == 0:
        return 0.0 if k == 0 else -np.inf
    if p == 1:
        return 0.0 if misses == 0 else -np.inf
    return k * np.log(p) + misses * np.log1p(-p)

for p in (0.2, 0.4, 0.8):
    ll = click_loglik(x, p)
    print(p, np.exp(ll), ll, -ll / x.size)

assert click_loglik([0, 0], 0) == 0
assert click_loglik([1, 1], 1) == 0
assert click_loglik([1, 0], 0) == -np.inf
assert click_loglik([0, 1], 1) == -np.inf


grid = np.linspace(0, 1, 1001)
values = np.array([click_loglik(x, p) for p in grid])
winner = grid[values.argmax()]
print("Grid", winner, values.max())

long_record = np.tile(x, 400)
for p in (0.4, 0.6):
    factors = np.where(long_record == 1, p, 1-p)
    print(p, factors.prod(), click_loglik(long_record, p))

gap = (click_loglik(long_record, 0.4)
       - click_loglik(long_record, 0.6))
print("Log ratio", gap, 400 * np.log(1.5))
assert np.isclose(gap, 400 * np.log(1.5))


rng = np.random.default_rng(1501)
runs = 100_000
for p in (0.2, 0.4, 0.8):
    u = rng.random((runs, x.size))
    draws = (u < p).astype(int)
    match = np.all(draws == x, axis=1)
    two = draws.sum(axis=1) == 2
    prob = p**2 * (1 - p)**3
    print(p, match.mean(), two.mean(), prob, 10 * prob)
    for observed, target in [(match, prob), (two, 10*prob)]:
        se = np.sqrt(target * (1 - target) / runs)
        assert abs(observed.mean() - target) < 5 * se


truth = 0.4
for n in (5, 20, 100):
    u = rng.random((runs, n))
    estimates = (u < truth).sum(axis=1) / n
    center = estimates.sum() / runs
    sd = np.sqrt(((estimates - center)**2).sum() / runs)
    target = np.sqrt(truth * (1 - truth) / n)
    no_click = (estimates == 0).mean()
    print(n, center, sd, target, no_click, (1-truth)**n)
    assert abs(center - truth) < 5 * target / np.sqrt(runs)
    assert abs(sd / target - 1) < 0.02


def score(p):
    return 2 / p - 2 / (1-p) - 1 / (2-p)

def bisect_peak(slope, a, b, steps):
    if not (a < b and slope(a) > 0 and slope(b) < 0):
        raise ValueError("Check the endpoints")
    for _ in range(steps):
        mid = (a + b) / 2
        value = slope(mid)
        if value == 0:
            return mid
        if value > 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2

root = bisect_peak(score, 0.4, 0.5, 32)
exact = (11 - np.sqrt(41)) / 10
print("Bisection", root, exact, score(root))
assert abs(root - exact) < 2e-11


def normal_fit(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Need finite measurements")
    if np.all(y == y[0]):
        raise ValueError("No positive variance maximizes L")
    center = y.sum() / y.size
    v = ((y - center)**2).sum() / y.size
    return center, v

errors = np.array([-1., 1., 3.])
print("Camera", normal_fit(errors))
z = rng.normal(loc=1, scale=2, size=(runs, 3))
means = z.sum(axis=1) / 3
sums = ((z - means[:, None])**2).sum(axis=1)
print("Mean and variances", means.mean(),
      (sums / 3).mean(), (sums / 2).mean())
np.testing.assert_allclose(
    [(sums / 3).mean(), (sums / 2).mean()],
    [8/3, 4], rtol=0.02
)


u = rng.random((runs, 4))
waits = -np.log1p(-u) / 2
estimated_rates = 4 / waits.sum(axis=1)
print("Waiting", waits.mean(), estimated_rates.mean(),
      1 / waits.mean())

v = rng.random((runs, 3))
rounded = np.floor(4.5 * v + 0.5)
seen = np.all(rounded == [1, 2, 4], axis=1)
prob_rounded = 1 / 4.5**3
print("Rounded", seen.mean(), prob_rounded)
se = np.sqrt(prob_rounded * (1-prob_rounded) / runs)
assert abs(seen.mean() - prob_rounded) < 5 * se


from scipy.stats import bernoulli, binom, multinomial

for p in (0, 0.2, 0.4, 0.8, 1):
    terms = bernoulli.logpmf(x, p)
    np.testing.assert_allclose(terms.sum(), click_loglik(x, p))

ordered = bernoulli.pmf(x, 0.4).prod()
counted = binom.pmf(2, 5, 0.4)
print("Binary", ordered, counted)
assert np.isclose(counted, 10 * ordered)

freq = np.array([3, 2, 1])
probs = freq / freq.sum()
actions = multinomial.pmf(freq, n=6, p=probs)
print("Actions", probs, actions)
assert np.isclose(actions, 5/36)


from scipy.optimize import minimize_scalar

def two_channel_nll(p):
    return -(click_loglik([1, 0, 0], p)
             + click_loglik([1, 0], p/2))

opt = minimize_scalar(two_channel_nll, bounds=(0, 1),
                      method="bounded",
                      options={"xatol": 1e-12})
print("Optimizer", opt.success, opt.x, opt.fun)
assert opt.success and abs(opt.x - root) < 1e-7

def fit_clicks(y):
    result = minimize_scalar(
        lambda p: -click_loglik(y, p),
        bounds=(0, 1), method="bounded"
    )
    if not result.success:
        raise RuntimeError(result.message)
    candidates = [0.0, result.x, 1.0]
    return max(candidates, key=lambda p: click_loglik(y, p))

for y in (x, [0]*6, [1]*6):
    print("With endpoints", fit_clicks(y), np.mean(y))
    assert abs(fit_clicks(y) - np.mean(y)) < 1e-5


from scipy.stats import expon, norm, poisson, uniform

counts = np.array([1, 2, 3])
times = np.array([0.25, 0.25, 0.5, 1.0])
readings = np.array([1., 2., 4.])

pfit = minimize_scalar(
    lambda rate: -poisson.logpmf(counts, rate).sum(),
    bounds=(0, 10), method="bounded"
)
assert pfit.success
_, mean_wait = expon.fit(times, floc=0)
mu, sigma = norm.fit(errors)
_, upper = uniform.fit(readings, floc=0)
results = [pfit.x, 1/mean_wait, mu, sigma**2, upper]
print("Library", results)
np.testing.assert_allclose(results, [2, 2, 1, 8/3, 4],
                           atol=1e-5)

def rounded_likelihood(b):
    model = uniform(loc=0, scale=b)
    hi = model.cdf(readings + 0.5)
    lo = model.cdf(readings - 0.5)
    return (hi - lo).prod()

for b in (3.5, 4.0, 4.5, 5.0):
    print("Bins", b, rounded_likelihood(b))


import numpy as np

click_rng = np.random.default_rng(1515)
true_rates = np.array([0.15, 0.45])

def impressions(per_cell):
    u = click_rng.random((2, 8, per_cell))
    return (u < true_rates[:, None, None]).astype(int)

train = impressions(40)
print(train.sum(axis=2))


clicks = train.sum(axis=2)
rows, servers, m = train.shape
overall = clicks.sum() / train.size
by_type = clicks.sum(axis=1) / (servers * m)
by_cell = clicks / m

fits = {
    "Pooled": np.full(clicks.shape, overall),
    "Visitor": np.repeat(by_type[:, None], servers, axis=1),
    "Visitor and server": by_cell,
}
print(overall, by_type, by_cell)


def mean_loss(y, rates):
    q = rates[:, :, None]
    assigned = np.where(y == 1, q, 1 - q)
    if np.any(assigned == 0):
        return np.inf
    return -np.log(assigned).mean()

training = {}
for name, rates in fits.items():
    training[name] = mean_loss(train, rates)
    print(name, training[name])


validation = impressions(4_000)
held_out = {}
for name, rates in fits.items():
    held_out[name] = mean_loss(validation, rates)
    print(name, training[name], held_out[name])
choice = min(held_out, key=held_out.get)
print("Selected", choice)


def expected_loss(rates):
    if np.any((rates == 0) | (rates == 1)):
        return np.inf
    p = true_rates[:, None]
    loss = -p * np.log(rates) - (1-p) * np.log(1-rates)
    return loss.mean()

for name, rates in fits.items():
    print(name, expected_loss(rates))


check_rng = np.random.default_rng(1516)
hits = check_rng.binomial(40, 0.15, size=(100_000, 8))
one_rate = hits[:, 0] / 40
shared_rate = hits.sum(axis=1) / 320
for estimates, n in [(one_rate, 40), (shared_rate, 320)]:
    se = np.sqrt(0.15 * 0.85 / n)
    print(n, estimates.mean(), estimates.std(), se)
    assert abs(estimates.std() / se - 1) < 0.02


zero = (hits == 0).any(axis=1)
print(zero.mean(), 1 - (1 - 0.85**40)**8)

test_rate = np.array([[0.0]])
miss = np.array([[[0]]])
click = np.array([[[1]]])
assert mean_loss(miss, test_rate) == 0
assert mean_loss(click, test_rate) == np.inf


test = impressions(4_000)
test_score = mean_loss(test, fits[choice])
print(test.sum(axis=(1, 2)))
print(choice, test.size, test_score)
