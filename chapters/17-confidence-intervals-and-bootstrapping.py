"""Chapter 17 | Confidence intervals and bootstrapping."""

import numpy as np

def percentile_bounds(values):
    v = np.sort(np.asarray(values, dtype=float), axis=-1)
    B = v.shape[-1]
    if B < 1:
        raise ValueError("Need at least one replicate")
    low_rank = (B + 39) // 40
    high_rank = (39 * B + 39) // 40
    return v[..., low_rank - 1], v[..., high_rank - 1]

times = np.array([2., 4., 9.])
means = []
for i in range(3):
    for j in range(3):
        for k in range(3):
            total = times[i] + times[j] + times[k]
            means.append(total / 3)
means = np.array(means)
lo, hi = percentile_bounds(means)
print("Exact", means.mean(), means.std(), lo, hi)
print("Basic", 2 * times.mean() - hi, 2 * times.mean() - lo)
assert np.isclose(means.var(), 26/9)


def bootstrap_means(data, draws, rng):
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or draws < 2:
        raise ValueError("Check the data and draw count")
    index = rng.integers(0, x.size, size=(draws, x.size))
    return x[index].sum(axis=1) / x.size

jobs = np.array([4., 5., 7., 8., 10., 10.,
                 12., 13., 15., 17., 19., 24.])
draws = 19_999
boot = bootstrap_means(jobs, draws,
                       np.random.default_rng(1701))
center = boot.sum() / draws
boot_se = np.sqrt(((boot - center)**2).sum() / (draws-1))
left, right = percentile_bounds(boot)
print("Times", jobs.mean(), center, boot_se, left, right)
print("Basic", 2*jobs.mean()-right, 2*jobs.mean()-left)
exact_se = jobs.std(ddof=0) / np.sqrt(jobs.size)
print("Exact bootstrap SE", exact_se)
assert abs(boot_se / exact_se - 1) < 0.03


z95 = 1.959963984540054

def summarize(lower, upper, target):
    covered = (lower <= target) & (target <= upper)
    rate = covered.mean()
    mcse = np.sqrt(rate * (1-rate) / covered.size)
    width = (upper - lower).mean()
    return np.array([rate, mcse, width])

rng = np.random.default_rng(1702)
R = 50_000
normal_data = rng.normal(100, 20, size=(R, 25))
avg = normal_data.sum(axis=1) / 25
sq = ((normal_data - avg[:, None])**2).sum(axis=1)
sd = np.sqrt(sq / 24)
for name, h in [("Known", z95*20/5),
                ("Use z with s", z95*sd/5),
                ("Use t with s", 2.06389856*sd/5)]:
    result = summarize(avg-h, avg+h, 100)
    print(name, result)


def proportions(k, n):
    k = np.asarray(k, dtype=float)
    if n <= 0 or np.any((k < 0) | (k > n)):
        raise ValueError("Check the sample and count")
    r = k / n
    h = z95 * np.sqrt(r * (1-r) / n)
    wald = (np.maximum(0, r-h), np.minimum(1, r+h))
    d = n + z95**2
    c = (k + z95**2/2) / d
    h = z95 * np.sqrt(n*r*(1-r) + z95**2/4) / d
    lower = np.where(k == 0, 0., c-h)
    upper = np.where(k == n, 1., c+h)
    return wald, (lower, upper)

for k, n in [(18, 20), (180, 200), (20, 20), (0, 40)]:
    wald, wilson = proportions(k, n)
    print(k, n, np.array(wald), np.array(wilson))


def binomial_table(n, p):
    prob = np.zeros(n + 1)
    prob[0] = 1.
    for _ in range(n):
        misses = (1-p) * prob
        hits = p * prob[:-1]
        prob = misses
        prob[1:] += hits
    return prob

def ideal_percentile(k, n):
    pmf = binomial_table(n, k/n)
    cdf = pmf.cumsum()
    ranks = np.searchsorted(cdf, [0.025, 0.975])
    return ranks / n

counts = np.arange(21)
pairs = np.array([ideal_percentile(k, 20) for k in counts])
wald, wilson = proportions(counts, 20)
rules = {"Wald": wald, "Wilson": wilson,
         "Percentile": (pairs[:, 0], pairs[:, 1])}

for p in (0.5, 0.9, 0.99):
    pmf = binomial_table(20, p)
    for label, (lower, upper) in rules.items():
        inside = (lower <= p) & (p <= upper)
        print(p, label, pmf[inside].sum(),
              (pmf * (upper - lower)).sum())


rng = np.random.default_rng(1703)
records = rng.random((R, 20)) < 0.9
totals = records.sum(axis=1)
for name, (lower, upper) in rules.items():
    stats_row = summarize(lower[totals], upper[totals], 0.9)
    print(name, stats_row)
    truth = binomial_table(20, 0.9)
    hit = (lower <= 0.9) & (0.9 <= upper)
    exact = truth[hit].sum()
    se = np.sqrt(exact * (1-exact) / R)
    assert abs(stats_row[0] - exact) < 5 * se


def nested_bootstrap(repeats, draws, seed):
    rng = np.random.default_rng(seed)
    data = rng.random((repeats, 20)) < 0.9
    bounds = np.empty((repeats, 2))
    for i in range(repeats):
        means = bootstrap_means(data[i], draws, rng)
        bounds[i] = percentile_bounds(means)
    return summarize(bounds[:, 0], bounds[:, 1], 0.9)

nested = nested_bootstrap(5_000, 999, 1704)
print("Simulated percentile", nested)


wrong = np.array([1., 1., 0.])
words = np.array([2., 8., 10.])
rng = np.random.default_rng(1705)
indices = rng.integers(0, 3, size=(draws, 3))
ratios = (wrong[indices].sum(axis=1)
          / words[indices].sum(axis=1))
print("Ratio", wrong.sum()/words.sum(),
      percentile_bounds(ratios), ratios.std(ddof=1))

rng = np.random.default_rng(1706)
u = rng.random((R, 10)) * 8
sample_max = u.max(axis=1)
upper_max = sample_max / 0.05**(1/10)
print("Maximum", summarize(sample_max, upper_max, 8))
assert np.all(sample_max < 8)


from scipy import stats

z = stats.norm.ppf(0.975)
tc = stats.t.ppf(0.975, df=24)
print("Critical values", z, tc)
np.testing.assert_allclose([z, tc], [z95, 2.06389856])

savings = np.array([1., 1., 2., 3., 5., 6.])
saving_ci = stats.t.interval(
    0.95, df=5, loc=savings.mean(), scale=stats.sem(savings)
)
print("Mean saving", saving_ci)

for k, n in [(18, 20), (180, 200), (0, 40), (20, 20)]:
    ci = stats.binomtest(k, n).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    np.testing.assert_allclose(proportions(k, n)[1], ci,
                               atol=1e-12)
for k in counts:
    exact_counts = stats.binom.ppf([0.025, 0.975], 20, k/20)
    np.testing.assert_allclose(pairs[k], exact_counts / 20)


bound = stats.binomtest(0, 40, alternative="less")
upper = bound.proportion_ci(
    confidence_level=0.95, method="exact"
).high
posterior = stats.beta(2, 46)
print("Upper confidence bound", upper)
print("Posterior area", posterior.cdf(upper))
print("Upper credible bound", posterior.ppf(0.95))
assert np.isclose(upper, 1 - 0.05**(1/40))

job_fit = stats.bootstrap(
    (jobs,), np.mean, confidence_level=0.95,
    n_resamples=draws, method="percentile",
    rng=np.random.default_rng(1701)
)
print("Library", job_fit.confidence_interval,
      job_fit.standard_error)
print("Rank cutoffs", percentile_bounds(
    job_fit.bootstrap_distribution
))


def error_fraction(e, w, axis=-1):
    return e.sum(axis=axis) / w.sum(axis=axis)

ratio_fit = stats.bootstrap(
    (wrong, words), error_fraction, paired=True,
    confidence_level=0.95, n_resamples=draws,
    method="percentile", rng=np.random.default_rng(1705)
)
print("Paired", ratio_fit.confidence_interval,
      ratio_fit.standard_error)
np.testing.assert_allclose(ratio_fit.confidence_interval,
                           [0, 0.5])

def rank_check(values):
    ours = percentile_bounds(values)
    reference = np.quantile(values, [0.025, 0.975],
                            method="inverted_cdf")
    np.testing.assert_allclose(ours, reference)

for sample in (means, boot, ratios, np.arange(40)):
    rank_check(sample)


import numpy as np

def collect(rng, speakers, m):
    high = rng.random(speakers) < 0.5
    rates = np.where(high, 0.70, 0.10)
    return rng.binomial(m, rates)

one_rng = np.random.default_rng(1721)
mistakes = collect(one_rng, 60, 8)
print("Counts", np.bincount(mistakes, minlength=9))
print("Overall", mistakes.sum(), mistakes.mean() / 8)


def intervals(rng, counts, m, B):
    g = counts.size
    n = g * m
    observed = counts.sum() / n
    clip_totals = rng.binomial(n, observed, size=B)
    rows = rng.integers(g, size=(B, g))
    speaker_totals = counts[rows].sum(axis=1)
    totals = np.stack([clip_totals, speaker_totals])
    return np.quantile(totals / n, [0.025, 0.975],
                       axis=1, method="inverted_cdf")


single = intervals(one_rng, mistakes, 8, 19_999)
lo, hi = single
print("Lower, upper, width")
print(np.column_stack([lo, hi, hi-lo]))
print("SE from speaker rates",
      (mistakes/8).std(ddof=1) / np.sqrt(60))


def model_errors(g, m):
    separate = np.sqrt(0.24 / (g*m))
    together = np.sqrt((0.24 + (m-1)*0.09) / (g*m))
    return separate, together

for m in (1, 2, 4, 8):
    print(m, model_errors(60, m))


def coverage_run(m, repeats, B):
    rng = np.random.default_rng(1750 + m)
    hits = np.zeros((repeats, 2), dtype=bool)
    widths = np.zeros((repeats, 2))
    centers = np.zeros(repeats)
    for i in range(repeats):
        data = collect(rng, 60, m)
        centers[i] = data.mean() / m
        low, high = intervals(rng, data, m, B)
        hits[i] = (low <= 0.4) & (0.4 <= high)
        widths[i] = high - low
    return hits, widths, centers

repeats = 2_000
B = 999
study = {}
for m in (1, 2, 4, 8):
    study[m] = coverage_run(m, repeats, B)


for m, (hits, widths, centers) in study.items():
    coverage = hits.mean(axis=0)
    se = np.sqrt(coverage * (1 - coverage) / repeats)
    print(m, hits.sum(axis=0), coverage, se)
    print("Width and SD", widths.mean(axis=0),
          centers.std(ddof=1))


paired_hits = study[8][0].astype(int)
gain = paired_hits[:, 1] - paired_hits[:, 0]
print("Gain and SE", gain.mean(),
      gain.std(ddof=1) / np.sqrt(repeats))
print("Only speaker", (gain == 1).sum())
print("Only clip", (gain == -1).sum())


for m in (1, 2, 4, 8):
    g = 480 // m
    print(g, m, model_errors(g, m)[1])
