"""Chapter 18 | Hypothesis testing and A/B tests."""

import numpy as np

def binom_probs(n, p):
    mass = np.array([1.0])
    for _ in range(n):
        nxt = np.zeros(len(mass) + 1)
        nxt[:-1] += (1-p) * mass
        nxt[1:] += p * mass
        mass = nxt
    return mass

fair = binom_probs(10, 0.5)
print("Sequence counts", fair * 1024)
print("Upper, two tails", fair[8:].sum(), 2*fair[:3].sum())
print("Assignment audit", 2*binom_probs(16, 0.5)[:3].sum())
print("Paired images", 2*binom_probs(12, 0.5)[:3].sum())
assert np.isclose(fair.sum(), 1)


def estimate(flags):
    fraction = np.mean(flags)
    se = np.sqrt(fraction * (1-fraction) / len(flags))
    return fraction, se

tails = np.cumsum(fair[::-1])[::-1]
cutoff = np.flatnonzero(tails <= 0.05)[0]
print("Cutoff", cutoff)
R = 200_000
votes_rng = np.random.default_rng(1801)
for prob in [0.5, 0.8]:
    votes = votes_rng.random((R, 10)) < prob
    votes_for_b = votes.sum(axis=1)
    truth = binom_probs(10, prob)[cutoff:].sum()
    print("Preference", prob, truth,
          estimate(votes_for_b >= cutoff))


from itertools import combinations

cards = np.array([1, 1, 1, 1, 0, 0, 0, 0])

def count_deals(scores):
    counts = []
    for ids in combinations(range(len(scores)), 4):
        counts.append(scores[list(ids)].sum())
    return np.array(counts)

in_b = count_deals(cards)
gaps = in_b/4 - (cards.sum() - in_b)/4
deal_p = np.mean(np.abs(gaps) >= 1)
print("Assignments", len(gaps), np.bincount(in_b))
print("Absolute tail", deal_p)
print("Half gap", np.mean(np.abs(gaps) >= 0.5))


shuffle_rng = np.random.default_rng(1802)
draws = 99_999
hits = 0
for _ in range(draws):
    shuffled = shuffle_rng.permutation(cards)
    gap = shuffled[:4].mean() - shuffled[4:].mean()
    hits += int(abs(gap) >= 1)
mc_p = (hits + 1) / (draws + 1)
mc_se = np.sqrt(deal_p * (1-deal_p) / draws)
print("Shuffles", hits, hits/draws, mc_p, mc_se)


a_time = np.array([21, 53, 13, 32, 46])
b_time = np.array([17, 52, 10, 27, 44])

def mean_score(x):
    means = x.mean(axis=-1)
    residuals = x - np.expand_dims(means, -1)
    n = x.shape[-1]
    spread2 = (residuals**2).sum(axis=-1) / (n-1)
    return means / np.sqrt(spread2/n)

observed_t = mean_score(a_time - b_time)
time_rng = np.random.default_rng(1803)
null_times = time_rng.standard_normal((R, 5))
null_t = mean_score(null_times)
print("Time", observed_t,
      estimate(np.abs(null_t) >= abs(observed_t)))


def ab_score(ka, na, kb, nb):
    pa, pb = ka/na, kb/nb
    gap = pb - pa
    pool = (ka + kb) / (na + nb)
    null_se = np.sqrt(pool*(1-pool)*(1/na + 1/nb))
    se = np.sqrt(pa*(1-pa)/na + pb*(1-pb)/nb)
    z = np.divide(gap, null_se, out=np.zeros_like(null_se),
                  where=null_se > 0)
    return gap, null_se, se, z

zcrit = 1.959963984540054
diff, e0, e1, score = ab_score(600, 1000, 660, 1000)
interval = diff + np.array([-1, 1]) * zcrit * e1
print("Assistant", diff, e0, e1, score, interval)
print("Test and cost rule", abs(score) >= zcrit,
      interval[0] > 0.03)


trial_rng = np.random.default_rng(1804)
n = 1000
random_order = trial_rng.permutation(2*n)
group_b = random_order < n
chance = np.where(group_b, 0.65, 0.60)
outcome = trial_rng.random(2*n) < chance
success_a = outcome[~group_b].sum()
success_b = outcome[group_b].sum()
assert group_b.sum() == n
print("One trial", success_a, success_b)
print(ab_score(success_a, n, success_b, n))


null_rng = np.random.default_rng(1805)
null_a = null_rng.binomial(1000, 0.63, size=R)
null_b = null_rng.binomial(1000, 0.63, size=R)
null_z = ab_score(null_a, 1000, null_b, 1000)[3]
normal_z = null_rng.standard_normal(R)
for sample in [null_z, normal_z]:
    print("At observed", estimate(np.abs(sample) >= abs(score)))
    print("At cutoff", estimate(np.abs(sample) >= zcrit))


def required_n(pa, pb):
    avg = (pa + pb) / 2
    s0 = np.sqrt(2*avg*(1-avg))
    s1 = np.sqrt(pa*(1-pa) + pb*(1-pb))
    z80 = 0.8416212335729143
    root = (zcrit*s0 + z80*s1) / (pb-pa)
    return int(np.ceil(root**2))

plan_rng = np.random.default_rng(1806)
plans = [(0.60, 1471), (0.65, 1000), (0.63, 1000)]
for pb in [0.65, 0.63]:
    plans.append((pb, required_n(0.60, pb)))

for pb, n in plans:
    a = plan_rng.binomial(n, 0.60, size=R)
    b = plan_rng.binomial(n, pb, size=R)
    z = ab_score(a, n, b, n)[3]
    print("Plan", pb, n, estimate(np.abs(z) >= zcrit))


from scipy import stats

def test_votes(k, n, side="two-sided"):
    return stats.binomtest(k, n, p=0.5,
                           alternative=side).pvalue

print("Library votes", test_votes(8, 10, "greater"),
      test_votes(8, 10))
print("Library split", test_votes(14, 16))
print("Library pairs", test_votes(10, 12))
print("Exact power", stats.binom.sf(8, 10, 0.8))
time_fit = stats.ttest_rel(a_time, b_time)
print("Paired times", time_fit.statistic, time_fit.pvalue,
      time_fit.confidence_interval())
assert np.isclose(observed_t, time_fit.statistic)


def b_minus_a(b, a):
    return b.mean() - a.mean()

exact = stats.permutation_test(
    (cards[:4], cards[4:]), b_minus_a,
    permutation_type="independent", vectorized=False,
    n_resamples=np.inf, alternative="two-sided"
)
table = [[4, 0], [0, 4]]
fisher = stats.fisher_exact(table, alternative="two-sided")
print("Exact tests", exact.statistic,
      len(exact.null_distribution),
      exact.pvalue, fisher.pvalue)
assert np.isclose(exact.pvalue, deal_p)
assert np.isclose(fisher.pvalue, deal_p)


counts = np.array([[600, 400], [660, 340]])
check = stats.chi2_contingency(counts, correction=False)
z_p = 2 * stats.norm.sf(abs(score))
print("Normal", z_p)
print("Table", check.statistic, check.pvalue)
print("Expected", check.expected_freq)
print("Conditional", stats.fisher_exact(counts).pvalue)
assert np.isclose(check.statistic, score**2)
assert np.isclose(check.pvalue, z_p)


def approx_power(n, pa, pb):
    avg = (pa + pb) / 2
    s0 = np.sqrt(2*avg*(1-avg))
    s1 = np.sqrt(pa*(1-pa) + pb*(1-pb))
    c = stats.norm.ppf(0.975)
    shift = (pb-pa) * np.sqrt(n)
    right = stats.norm.sf((c*s0 - shift)/s1)
    left = stats.norm.cdf((-c*s0 - shift)/s1)
    return right, left, right + left

for pb, n in plans:
    print("Approx", pb, n, approx_power(n, 0.60, pb))

alarm_cut = stats.norm.ppf(0.95)
print("Alarm", alarm_cut, stats.norm.cdf(alarm_cut - 3))


import numpy as np
from scipy.stats import norm

def speech_trial(seed, p_a, p_b):
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(10):
        in_b = rng.permutation(400) < 200
        chance = np.where(in_b, p_b, p_a)
        win = rng.random(400) < chance
        counts.append([win[~in_b].sum(), win[in_b].sum()])
    return np.cumsum(counts, axis=0).T

speech_n = np.arange(1, 11) * 200
speech_a, speech_b = speech_trial(1866, 0.60, 0.60)
print("Successes", speech_a, speech_b)


def speech_scores(a, b, n):
    pooled = (a + b) / (2*n)
    se = np.sqrt(pooled * (1 - pooled) * 2/n)
    gap = (b - a) / n
    z = np.divide(gap, se, out=np.zeros_like(se), where=se>0)
    return z, 2 * norm.sf(np.abs(z))

speech_z, speech_p = speech_scores(
    speech_a, speech_b, speech_n
)
print("Scores", speech_z)
print("Two-sided p", speech_p)


final_a = speech_a[-1] / speech_n[-1]
final_b = speech_b[-1] / speech_n[-1]
final_diff = final_b - final_a
final_var = final_a*(1-final_a) + final_b*(1-final_b)
final_se = np.sqrt(final_var / speech_n[-1])
speech_margin = norm.isf(0.025) * final_se
final_ci = final_diff + np.array([-1, 1]) * speech_margin
print("Effect and interval", final_diff, final_ci)


def speech_decisions(p):
    fixed = p[..., -1] <= 0.05
    peek = (p <= 0.05).any(axis=-1)
    adjusted = (p <= 0.05 / p.shape[-1]).any(axis=-1)
    return np.stack([fixed, peek, adjusted], axis=-1)

print("Decisions", speech_decisions(speech_p))


def speech_study(seed, p_b, trials):
    rng = np.random.default_rng(seed)
    shape = (trials, 10)
    a = rng.binomial(200, 0.60, size=shape).cumsum(axis=1)
    b = rng.binomial(200, p_b, size=shape).cumsum(axis=1)
    return speech_scores(a, b, speech_n)[1]

speech_R = 100_000
speech_paths = {
    "Equal": speech_study(1870, 0.60, speech_R),
    "Higher": speech_study(1871, 0.65, speech_R),
}


def speech_report(paths):
    decisions = speech_decisions(paths)
    rate = decisions.mean(axis=0)
    sim_se = np.sqrt(rate * (1-rate) / len(paths))
    print(decisions.sum(axis=0), rate, sim_se)

for speech_run in speech_paths.values():
    speech_report(speech_run)


def speech_changes(paths):
    fixed, peek, adjusted = speech_decisions(paths).T
    extra = peek.astype(int) - fixed.astype(int)
    print("Extra", extra.sum(), extra.mean(),
          extra.std(ddof=1) / np.sqrt(len(paths)))
    print("Adjusted only", (adjusted & ~fixed).sum())
    print("Fixed only", (fixed & ~adjusted).sum())

for speech_run in speech_paths.values():
    speech_changes(speech_run)


def speech_two(paths):
    two = paths[:, [4, 9]]
    reject_two = speech_decisions(two)[:, 2]
    early = two[:, 0] <= 0.025
    users = np.where(early, 2_000, 4_000)
    print(reject_two.mean(), early.mean(), users.mean())

for speech_run in speech_paths.values():
    speech_two(speech_run)
