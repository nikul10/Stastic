"""Chapter 5 | Bayes’ theorem."""

import numpy as np

def update(prior, likelihood):
    p = np.asarray(prior, dtype=float)
    lhood = np.asarray(likelihood, dtype=float)
    if p.ndim != 1 or p.size == 0 or p.shape != lhood.shape:
        raise ValueError("Use two matching nonempty lists.")
    for values in (p, lhood):
        if not np.isfinite(values).all():
            raise ValueError("All entries must be finite.")
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Use probabilities from 0 to 1.")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Prior probabilities must sum to 1.")
    joint = p * lhood
    evidence = joint.sum()
    if evidence == 0:
        raise ValueError("Evidence has zero computed weight.")
    return joint / evidence, evidence

after, flag_rate = update([0.01, 0.99], [0.90, 0.05])
print(after, flag_rate)


rng = np.random.default_rng(2026)
n = 1_000_000
defect = rng.random(n) < 0.01
rate = np.where(defect, 0.90, 0.05)
flag = rng.random(n) < rate

def fraction_defective(mask):
    if not mask.any():
        raise ValueError("No matching parts.")
    return defect[mask].mean()

print(int(defect.sum()), int(flag.sum()))
print(int((defect & flag).sum()), fraction_defective(flag))
print(int((defect & ~flag).sum()), fraction_defective(~flag))


second = rng.random(n) < rate
duplicate = flag.copy()
two = flag & second
copied = flag & duplicate
print(int(two.sum()), int((two & defect).sum()))
print(fraction_defective(two), fraction_defective(copied))
assert np.array_equal(copied, flag)


twice, next_rate = update(after, [0.90, 0.05])
same, copy_rate = update(after, [1.0, 1.0])
negative, no_flag_rate = update([0.01, 0.99], [0.10, 0.95])

np.testing.assert_allclose(after[0], 2 / 13)
np.testing.assert_allclose(twice[0], 36 / 47)
np.testing.assert_allclose(same, after)
np.testing.assert_allclose(copy_rate, 1.0)
np.testing.assert_allclose(negative[0], 10 / 9415)
np.testing.assert_allclose(flag_rate + no_flag_rate, 1.0)
np.testing.assert_allclose(flag_rate * next_rate, 0.010575)


prior = np.array([0.60, 0.30, 0.10])
clue = np.array([0.02, 0.40, 0.60])
language, z = update(prior, clue)
np.testing.assert_allclose(language, [1/16, 10/16, 5/16])
np.testing.assert_allclose(z, 0.192)
print(language)


text_rng = np.random.default_rng(88)
labels = text_rng.choice(3, size=100_000, p=prior)
seen = text_rng.random(labels.size) < clue[labels]
counts = np.bincount(labels[seen], minlength=3)
print(counts, counts / counts.sum())


spam, word_rate = update([0.20, 0.80], [0.30, 0.05])
limit, _ = update([0.01, 0.99], [0.90, 30 / 9900])
above, _ = update([0.01, 0.99], [0.90, 31 / 9900])
np.testing.assert_allclose([spam[0], word_rate], [0.60, 0.10])
np.testing.assert_allclose(limit[0], 0.75)
assert above[0] < 0.75


from sklearn.naive_bayes import BernoulliNB

sizes = [90, 10, 495, 9405]
y = np.repeat([1, 1, 0, 0], sizes)
X = np.repeat([1, 0, 1, 0], sizes).reshape(-1, 1)

model = BernoulliNB(alpha=0.0, force_alpha=True)
model.fit(X, y)
result = model.predict_proba([[1], [0]])
print(model.classes_)
print(result)

np.testing.assert_array_equal(model.classes_, [0, 1])
np.testing.assert_allclose(result[:, 1], [2/13, 10/9415])


from sklearn.datasets import load_digits

data = load_digits()
images = data.images
digit = data.target
edge = images[:, :, [0, 7]].max(axis=(1, 2)) >= 5
heavy = images.sum(axis=(1, 2)) >= 360

all_counts = np.bincount(digit, minlength=10)
edge_counts = np.bincount(digit[edge], minlength=10)
class_prior = all_counts / len(digit)
edge_likelihood = edge_counts / all_counts
posterior, p_edge = update(class_prior, edge_likelihood)
print(all_counts, edge_counts)
print(posterior.round(4))
np.testing.assert_allclose(posterior, edge_counts / edge.sum())
np.testing.assert_allclose(p_edge, edge.mean())


two = digit == 2
other = ~two
q = posterior[2]
first_update = [q, 1 - q]

u = heavy[two & edge].mean()
v = heavy[other & edge].mean()
both_result, p_heavy_given_edge = update(first_update, [u, v])
print(u, v, both_result)
print(int((edge & heavy).sum()))

np.testing.assert_allclose(both_result[0],
                           two[edge & heavy].mean())
np.testing.assert_allclose(p_edge * p_heavy_given_edge,
                           (edge & heavy).mean())


unrestricted = [heavy[two].mean(), heavy[other].mean()]
shortcut, _ = update(first_update, unrestricted)
print("Using both clues correctly:", both_result[0])
print("Assuming independence in each group:", shortcut[0])
