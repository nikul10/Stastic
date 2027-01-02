"""Chapter 20 | Entropy, cross-entropy, KL divergence and mutual information."""

import numpy as np

def distribution(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Supply a nonempty list")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite probabilities")
    if not np.isclose(p.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Probabilities must sum to one")
    return p

def entropy_bits(values):
    p = distribution(values)
    use = p > 0
    return -np.sum(p[use] * np.log2(p[use]))

print("Certain", entropy_bits([0, 1]))
print("Fair", entropy_bits([0.5, 0.5]))
print("Long", entropy_bits([0.25, 0.75]))


def active_pair(truth, forecast):
    p, q = distribution(truth), distribution(forecast)
    if p.shape != q.shape:
        raise ValueError("Use the same list of labels")
    keep = p > 0
    return p[keep], q[keep]

def cross_bits(truth, forecast):
    p, q = active_pair(truth, forecast)
    if (q == 0).any():
        return np.inf
    return -np.sum(p * np.log2(q))

def kl_bits(truth, forecast):
    p, q = active_pair(truth, forecast)
    if (q == 0).any():
        return np.inf
    return np.sum(p * (np.log2(p) - np.log2(q)))

warehouse = [0.9, 0.1]
flat = [0.5, 0.5]
certain = [1., 0.]
for pair in [(warehouse, flat), (flat, warehouse),
             (warehouse, certain), (certain, warehouse)]:
    print("Direction", cross_bits(*pair), kl_bits(*pair))


def summarize(values):
    a = np.asarray(values)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))

source = np.array([0.5, 0.25, 0.125, 0.125])
words = ["0", "10", "110", "111"]
lengths = np.array([len(word) for word in words])
swapped = lengths[[3, 1, 2, 0]]
other = 2.0**(-swapped)
print("Exact lengths", source @ lengths, source @ swapped)
print("KL", kl_bits(source, other))

code_rng = np.random.default_rng(2003)
R = 200_000
symbols = code_rng.choice(4, size=R, p=source)
print("Mean and SE", summarize(lengths[symbols]))
print("Extra", summarize(swapped[symbols] - lengths[symbols]))


def joint_info(weights):
    a = np.asarray(weights, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected a nonnegative table")
    if a.sum() <= 0:
        raise ValueError("Need positive total weight")
    joint = a / a.sum()
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    independent = px[:, None] * py[None, :]
    mi = kl_bits(joint.ravel(), independent.ravel())
    within = 0.
    for mass, row in zip(px, joint):
        if mass > 0:
            within += mass * entropy_bits(row / mass)
    return entropy_bits(py), within, mi

routes = np.array([[3, 1], [1, 3]])
hy, cond, mi = joint_info(routes)
print("Route bits", hy, cond, mi)
print("Scanner", joint_info([[8, 0], [1, 1]]))
assert np.isclose(hy - cond, mi)


def observed_bits(labels, prob1):
    y = np.asarray(labels)
    q = np.asarray(prob1, dtype=float)
    if y.ndim != 1 or y.size == 0 or y.shape != q.shape:
        raise ValueError("Pair each label with one forecast")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    if not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Forecasts must be in [0, 1]")
    p = np.where(y == 1, q, 1-q)
    if (p == 0).any():
        return np.inf
    return -np.log2(p).mean()

route_x = np.repeat([0, 1], 4)
late_y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
for confidence in [0.5, 0.75, 0.9, 0.99]:
    late_p = np.where(route_x == 1, confidence, 1-confidence)
    accuracy = ((late_p > 0.5) == late_y).mean()
    cost = observed_bits(late_y, late_p)
    print("App", confidence, accuracy, cost, cost-cond, hy-cost)


trial_rng = np.random.default_rng(2004)
long_route = trial_rng.random(R) < 0.5
real_p = np.where(long_route, 0.75, 0.25)
late = trial_rng.random(R) < real_p
bits_a = -np.log2(np.where(late, real_p, 1-real_p))
app_b = np.where(long_route, 0.99, 0.01)
bits_b = -np.log2(np.where(late, app_b, 1-app_b))
print("B minus A", summarize(bits_b - bits_a))
print("Saving of A", summarize(1-bits_a))
print("Saving of B", summarize(1-bits_b))


token_q = np.array([[0.50, 0.25, 0.25],
                    [0.25, 0.25, 0.50],
                    [0.125, 0.125, 0.75]])
answer = np.array([0, 1, 2])
chosen = token_q[np.arange(len(answer)), answer]
token_cost = -np.log2(chosen)
print("Sequence", chosen.prod(), token_cost.sum())
print("Per token", token_cost.mean(), -np.log(chosen).mean())
assert np.isclose(token_cost.sum(), -np.log2(chosen.prod()))

true_pair = routes / routes.sum()
model_pair = np.array([[0.60, 0.20], [0.02, 0.18]])
pair_loss = cross_bits(true_pair.ravel(), model_pair.ravel())
pair_kl = kl_bits(true_pair.ravel(), model_pair.ravel())
print("Joint", pair_loss, pair_kl)


def table_counts(feature, labels, groups):
    counts = np.zeros((groups, 2), dtype=int)
    np.add.at(counts, (feature, labels), 1)
    return counts

sensor_rng = np.random.default_rng(2005)
sx, sz = sensor_rng.integers(0, 2, size=(2, R))
alarm = (sx != sz).astype(int)
alone_x = joint_info(table_counts(sx, alarm, 2))[2]
alone_z = joint_info(table_counts(sz, alarm, 2))[2]
both = joint_info(table_counts(2*sx + sz, alarm, 4))[2]
print("Alone", alone_x, alone_z)
print("Together and extra", both, both-alone_x)


bias_rng = np.random.default_rng(2006)
small_x, small_y = bias_rng.integers(0, 2, size=(2, R, 2))
diff_x = small_x[:, 0] != small_x[:, 1]
diff_y = small_y[:, 0] != small_y[:, 1]
print("Two rows", summarize(diff_x & diff_y))

def empirical_null(size, repeats):
    estimates = []
    for _ in range(repeats):
        counts = bias_rng.multinomial(size, [0.25]*4)
        estimates.append(joint_info(counts.reshape(2, 2))[2])
    return summarize(estimates)

for n_cases in [2, 8, 32, 128, 512]:
    print("Null", n_cases, empirical_null(n_cases, 2000))


from scipy import stats
from scipy.special import rel_entr

print("Entropy", stats.entropy(source, base=2))
print("KL", stats.entropy(source, other, base=2))
parts = rel_entr(source, other) / np.log(2)
print("Contributions", parts, parts.sum())
print("Boundary", stats.entropy(warehouse, certain, base=2))
assert np.isclose(stats.entropy(source, base=2),
                  entropy_bits(source))
assert np.isclose(parts.sum(), kl_bits(source, other))
assert np.isinf(kl_bits(warehouse, certain))


from sklearn.metrics import log_loss, mutual_info_score

mi_ref = mutual_info_score(route_x, late_y) / np.log(2)
loss_ref = log_loss(answer, token_q, labels=[0, 1, 2])
print("Route MI", mi_ref)
print("Token score", loss_ref, loss_ref / np.log(2))
print("Sensor MI",
      mutual_info_score(2*sx + sz, alarm) / np.log(2))
assert np.isclose(mi_ref, mi)
assert np.isclose(loss_ref / np.log(2), token_cost.mean())


check_rng = np.random.default_rng(2007)
largest = 0.
for _ in range(100):
    counts = check_rng.integers(0, 10, size=(3, 4))
    tab = counts / counts.sum()
    px = tab.sum(axis=1)
    py = tab.sum(axis=0)
    h_label, h_cond, info = joint_info(counts)
    direct = (entropy_bits(px) + entropy_bits(py)
              - entropy_bits(tab.ravel()))
    reference = stats.entropy(tab.ravel(),
                              np.outer(px, py).ravel(), base=2)
    errors = [abs(info - direct), abs(info - reference),
              abs(info - (h_label - h_cond))]
    largest = max(largest, *errors)
    assert info >= -1e-12
print("Largest difference", largest)
assert largest < 1e-12
print("Empty row", joint_info([[2, 1], [0, 0], [1, 2]]))


import numpy as np

def mail_draw(rng, n):
    link = (rng.random(n) < 0.20).astype(int)
    chance = np.where(link == 1, 0.80, 0.05)
    spam = (rng.random(n) < chance).astype(int)
    return link, spam, rng.permutation(n)

mail_n, mail_m = 256, 1000
mail_rng = np.random.default_rng(2001)
mail_x, mail_y, mail_id = mail_draw(mail_rng, mail_n + mail_m)
mail_train = mail_y[:mail_n]
mail_test = mail_y[mail_n:]
print("Training messages", mail_n, "Spam", mail_train.sum())


def mail_h(p):
    if p == 0 or p == 1:
        return 0.
    return -p*np.log2(p) - (1-p)*np.log2(1-p)

mail_hy = mail_h(0.20)
mail_cond = 0.8*mail_h(0.05) + 0.2*mail_h(0.80)
mail_gain = mail_hy - mail_cond
print("Population bits", mail_hy, mail_cond, mail_gain)


def mail_counts(codes, y, size):
    n = np.bincount(codes, minlength=size)
    k = np.bincount(codes, weights=y, minlength=size)
    return n, k

def mail_info(n, k):
    total = n.sum()
    within = sum(a*mail_h(b/a) for a, b in zip(n, k) if a > 0)
    return mail_h(k.sum()/total) - within/total

mail_links = mail_counts(mail_x[:mail_n], mail_train, 2)
mail_ids = mail_counts(mail_id[:mail_n], mail_train,
                       mail_n + mail_m)
print("Link counts", mail_links)
print("Training bits", mail_info(*mail_links),
      mail_info(*mail_ids))


def mail_fit(n, k):
    return (k + 1) / (n + 2)

mail_base = mail_fit(mail_n, mail_train.sum())
mail_q = mail_fit(*mail_links)
mail_qid = mail_fit(*mail_ids)
mail_new = mail_id[mail_n:]
print("Constant and link", mail_base, mail_q)
print("New IDs", np.unique(mail_qid[mail_new]))
assert np.all(mail_ids[0][mail_new] == 0)


def mail_loss(y, p):
    return -np.log2(np.where(y == 1, p, 1-p))

mail_pred = {
    "Constant": mail_base,
    "Link": mail_q[mail_x],
    "ID": mail_qid[mail_id]
}
for mail_name, mail_p in mail_pred.items():
    mail_bits = mail_loss(mail_y, mail_p)
    print(mail_name, mail_bits[:mail_n].mean(),
          mail_bits[mail_n:].mean())


def mail_cross(p, q):
    return -p*np.log2(q) - (1-p)*np.log2(1-q)

def mail_risk(q, fraction):
    without = mail_cross(0.05, q[0])
    linked = mail_cross(0.80, q[1])
    return (1-fraction)*without + fraction*linked

mail_r0 = mail_cross(0.20, mail_base)
mail_r1 = mail_risk(mail_q, 0.20)
print("Risks", mail_r0, mail_r1)
print("Penalties", mail_r0 - mail_hy, mail_r1 - mail_cond)
print("Expected saving", mail_r0 - mail_r1)


def mail_repeat(rng, n, m, repeats):
    rows = []
    for _ in range(repeats):
        x, y, ids = mail_draw(rng, n+m)
        group = mail_counts(x[:n], y[:n], 2)
        q = mail_fit(*group)
        base = mail_fit(n, y[:n].sum())
        new = y[n:]
        rows.append([mail_h(y[:n].mean()), mail_info(*group),
                     mail_loss(new, base).mean(),
                     mail_loss(new, q[x[n:]]).mean()])
    return np.array(rows)

mail_sizes = [4, 8, 16, 32, 64, 128, 256, 512]
mail_runs = {}
mail_more = np.random.default_rng(2002)
for mail_size in mail_sizes:
    mail_runs[mail_size] = mail_repeat(mail_more, mail_size,
                                      mail_m, 1000)


mail_means = np.array([mail_runs[n].mean(axis=0)
                       for n in mail_sizes])
for mail_size, mail_row in zip(mail_sizes, mail_means):
    print(mail_size, mail_row.round(5))


mail_trials = mail_runs[256]
mail_delta = mail_trials[:, 2] - mail_trials[:, 3]
mail_sd = mail_delta.std(ddof=1)
mail_se = mail_sd / np.sqrt(len(mail_delta))
print("Saving, SD, SE", mail_delta.mean(), mail_sd, mail_se)
print("Central 90%", np.quantile(mail_delta, [0.05, 0.95]))
print("Interval for mean",
      mail_delta.mean() + np.array([-1, 1])*1.96*mail_se)


def mail_change(fraction):
    p = (1-fraction)*0.05 + fraction*0.80
    lower = (1-fraction)*mail_h(0.05) + fraction*mail_h(0.80)
    return (p, lower, mail_h(p)-lower,
            mail_cross(p, mail_base), mail_risk(mail_q, fraction))

print("Fewer links", mail_change(0.05))
