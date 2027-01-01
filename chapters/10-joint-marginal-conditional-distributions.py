"""Chapter 10 | Joint, marginal and conditional distributions."""

import numpy as np

rng = np.random.default_rng(1010)
n = 300_000
desk = np.array([[48, 9, 3],
                 [12, 16, 12]])
p = desk / desk.sum()
row = p.sum(axis=1)
col = p.sum(axis=0)

def divide_rows(table):
    result = np.full(table.shape, np.nan)
    for i in range(len(table)):
        total = table[i].sum()
        if total > 0:
            result[i] = table[i] / total
    return result

by_format = divide_rows(desk)
by_action = divide_rows(desk.T).T
print(p, row, col, sep="\n")
print(by_format[1], by_action[:, 1])
print(divide_rows(np.array([[2, 3], [0, 0]])))


def forms(hand_share, size):
    x = (rng.random(size) < hand_share).astype(int)
    u = rng.random(size)
    probs = by_format[x]
    edge1 = probs[:, 0]
    edge2 = edge1 + probs[:, 1]
    y = np.zeros(size, dtype=int)
    y[u >= edge1] = 1
    y[u >= edge2] = 2
    return x, y

def tally(x, y, shape):
    table = np.zeros(shape, dtype=int)
    for a, b in zip(x, y, strict=True):
        table[a, b] += 1
    return table

form, action = forms(0.4, n)
seen = tally(form, action, (2, 3))
print(seen)
print(seen / n)
print(divide_rows(seen)[1, 1])
print(divide_rows(seen.T)[1, 1])


def fraction(event, given):
    if given.sum() == 0:
        raise ValueError("Empty conditioning group")
    return event[given].mean()

new_form, new_action = forms(0.8, n)
review = new_action == 1
print("Review", review.mean())
print("Handwritten", fraction(new_form == 1, review))
loads = review.reshape(300, 1000).sum(axis=1)
print("Reviews per batch", loads.mean(), loads.std())
print("Minutes per batch", 4 * loads.mean())

a = rng.integers(1, 4, n)
b = rng.integers(1, 4, n)
largest = np.maximum(a, b)
spins = tally(a - 1, largest - 1, (3, 3))
print(spins / n)
print("First is 2", fraction(a == 2, largest == 3))
print("Box", ((a > 1) & (largest > 2)).mean())


def clip_report(start, finish):
    late = finish > 0.75
    band = (0.2 < start) & (start <= 0.4)
    print("Start by halfway", (start <= 0.5).mean())
    print("Late", late.mean())
    print("Given band", fraction(late, band))

u = rng.random(n)
v = rng.random(n)
start = np.minimum(u, v)
finish = np.maximum(u, v)
clip_report(start, finish)

s = 1 - np.sqrt(1 - rng.random(n))
t = s + (1 - s) * rng.random(n)
clip_report(s, t)

fixed = 0.25 + 0.75 * rng.random(n)
print("Fixed start", fixed.mean(), (fixed > 0.75).mean())


for h in [0.20, 0.05, 0.01, 0.001]:
    group = (0.25 < start) & (start <= 0.25 + h)
    estimate = fraction(finish > 0.75, group)
    target = 0.5 / (1.5 - h)
    print(h, group.sum(), estimate, target)


def surface(x, y):
    return x + y

def area(x0, x1, y0, y1, strips=500):
    dx = (x1 - x0) / strips
    dy = (y1 - y0) / strips
    y = y0 + (np.arange(strips) + 0.5) * dy
    total = 0.0
    for i in range(strips):
        x = x0 + (i + 0.5) * dx
        total += surface(x, y).sum() * dx * dy
    return total

print("Square", area(0, 1, 0, 1))
print("Upper half", area(0, 1, 0.5, 1))
candidates = rng.random(n)
height = surface(0.25, candidates)
kept = candidates[rng.random(n) < height / 1.25]
print("Given x", len(kept), (kept > 0.5).mean())


is_b = rng.random(n) < 0.2
u = rng.random(n)
time = np.where(is_b, 1 + 4 * u, 2 * u)
wide = (1.5 < time) & (time <= 2.5)
near = (1.4 < time) & (time <= 1.6)
print("Wide band", wide.mean(), fraction(is_b, wide))
print("Near 1.5", near.mean(), fraction(is_b, near))


from scipy.stats.contingency import crosstab
from scipy.stats import uniform

levels = [[0, 1], [0, 1, 2]]
result = crosstab(form, action, levels=levels)
np.testing.assert_array_equal(result.count, seen)

def cdf(x, y):
    return (spins[:x, :y] / n).sum()

box = cdf(3, 3) - cdf(1, 3) - cdf(3, 2) + cdf(1, 2)
np.testing.assert_allclose(box, spins[1:, 2].sum() / n)

server_a = uniform(loc=0, scale=2)
server_b = uniform(loc=1, scale=4)
part_a = 0.8 * server_a.pdf(1.5)
part_b = 0.2 * server_b.pdf(1.5)
print("Server B", part_b / (part_a + part_b))


from scipy.integrate import quad, dblquad

def triangle(y, x):
    return 2.0

band_mass, err1 = dblquad(triangle, 0.2, 0.4,
                          lambda x: x, lambda x: 1)
late_mass, err2 = dblquad(triangle, 0.2, 0.4,
                          lambda x: 0.75, lambda x: 1)
print("Band", band_mass, late_mass / band_mass)

def slice_height(y):
    return surface(0.25, y)

whole, err3 = quad(slice_height, 0, 1)
top, err4 = quad(slice_height, 0.5, 1)
answers = [band_mass, late_mass / band_mass, top / whole]
np.testing.assert_allclose(answers, [0.28, 5/14, 2/3])
print("Checks passed", answers)


import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
actual = labels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

scores = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
guess = scores.argmin(axis=1)
print(len(test), (actual == guess).sum())


n = len(test)
counts = np.zeros((10, 10), dtype=int)
for x, y in zip(actual, guess):
    counts[x, y] += 1

joint = counts / n
px = joint.sum(axis=1)
py = joint.sum(axis=0)
rows = counts.sum(axis=1)
cols = counts.sum(axis=0)
print(rows, cols)
print(joint[1, 9], px[1], py[9])
np.testing.assert_allclose(joint.sum(), 1)

from sklearn.metrics import confusion_matrix

check = confusion_matrix(actual, guess, labels=range(10))
np.testing.assert_array_equal(counts, check)


assert (rows > 0).all() and (cols > 0).all()
given_x = np.zeros((10, 10))
given_y = np.zeros((10, 10))
for d in range(10):
    given_x[d, :] = counts[d, :] / rows[d]
    given_y[:, d] = counts[:, d] / cols[d]

np.testing.assert_allclose(given_x.sum(axis=1), 1)
np.testing.assert_allclose(given_y.sum(axis=0), 1)
for x, y in [(9, 9), (1, 9)]:
    print(x, y, given_x[x, y], given_y[x, y])


correct = counts.diagonal()
errors = cols - correct
print(errors)
assert errors.sum() == (actual != guess).sum()

def choose(limit):
    options = np.flatnonzero(cols <= limit)
    if len(options) == 0:
        return None
    best = errors[options].argmax()
    return options[best]

for cap in [80, 60]:
    d = choose(cap)
    if d is not None:
        caught = errors[d]
        left = errors.sum() - caught
        print(d, cols[d], caught, left, caught / errors.sum())
