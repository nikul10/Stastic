"""Chapter 9 | Uniform, Gaussian, exponential and Poisson distributions."""

import numpy as np

rng = np.random.default_rng(909)
n = 300_000

def uniform_draw(a, b, size):
    if b <= a:
        raise ValueError("Require a < b")
    return a + (b - a) * rng.random(size)

def report(name, values):
    print(name, values.mean(), values.var())

starts = uniform_draw(0, 500, n)
report("Crop start", starts)
crop_ok = ((starts <= 550) & (starts + 500 >= 820))
print("Whole sign", crop_ok.mean())


def waits(rate, size):
    if rate <= 0:
        raise ValueError("Rate must be positive")
    u = rng.random(size)
    return -np.log1p(-u) / rate

bird = waits(0.4, n)
report("First bird", bird)
print("By 11 and 12", (bird <= 11).mean(),
      (bird <= 12).mean())

still_waiting = bird[bird > 2]
print("Past 3 given past 2", (still_waiting > 3).mean())
print("Past 1", (bird > 1).mean())


def arrivals(rate, duration, size):
    if duration < 0:
        raise ValueError("Negative duration")
    first = waits(rate, size)
    time = first.copy()
    count = np.zeros(size, dtype=int)
    inside = time <= duration
    while inside.any():
        count[inside] += 1
        time[inside] += waits(rate, inside.sum())
        inside = time <= duration
    return first, count

first, count = arrivals(2, 0.5, n)
report("Photons", count)
assert np.array_equal(first > 0.5, count == 0)
print("Empty", (count == 0).mean(), np.exp(-1))

solo = first[count == 1]
print("One photon", len(solo), solo.mean())
print("First half", (solo <= 0.25).mean())


def masses(m, last):
    if m < 0 or last < 0:
        raise ValueError("Need nonnegative inputs")
    p = [np.exp(-m)]
    for k in range(1, last + 1):
        p.append(p[-1] * m / k)
    return np.array(p)

_, marks = arrivals(3, 1.5, n)
report("Marks", marks)
p = masses(4.5, 3)
print("Masses", p)
print("At least 4", (marks >= 4).mean(), 1 - p.sum())


def standard_draw(size):
    z = np.empty(size)
    filled = 0
    tried = 0
    while filled < size:
        batch = size - filled
        y = waits(1, batch)
        chance = np.exp(-0.5 * (y - 1)**2)
        keep = y[rng.random(batch) < chance]
        stop = filled + len(keep)
        z[filled:stop] = keep
        filled = stop
        tried += batch
    z[rng.random(size) < 0.5] *= -1
    print("Proposals", tried, "Kept", size / tried)
    return z

z = standard_draw(n)
report("Standard normal", z)
readings = 100 + 5 * z
report("Readings", readings)
in_range = (readings >= 95) & (readings <= 110)
print("In range", in_range.mean())


def phi(z):
    return np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)

def Phi(z, strips=10_000):
    width = abs(z) / strips
    middle = (np.arange(strips) + 0.5) * width
    area = width * phi(middle).sum()
    if z < 0:
        return 0.5 - area
    return 0.5 + area

print("Gaussian area", Phi(2) - Phi(-1))
for cut in [0, 0.5, 1, 1.5, 1.645, 1.96, 2, 2.5, 3]:
    print(cut, round(Phi(cut), 5))


def busy_draw(size):
    busy = rng.random(size) < 0.25
    visits = np.zeros(size, dtype=int)
    for flag, rate in [(False, 0.5), (True, 2)]:
        mask = busy == flag
        _, counts = arrivals(rate, 2, mask.sum())
        visits[mask] = counts
    return busy, visits

busy, visits = busy_draw(n)
print("Busy given 3", busy[visits == 3].mean())
early_time, total = arrivals(2, 2, n)
both_late = (total == 2) & (early_time > 0.5)
print("Two and late", both_late.mean())
print("Late given 2", both_late[total == 2].mean())


from scipy.stats import uniform, expon, norm, poisson

crop = uniform(loc=0, scale=500)
bird_law = expon(scale=1/0.4)
sensor = norm(loc=100, scale=5)
photons = poisson(mu=1)
sound = poisson(mu=4.5)

print("Crop", crop.sf(320))
print("Deadline", bird_law.ppf(0.99))
print("Area", sensor.cdf(110) - sensor.cdf(95))
print("Empty", photons.pmf(0))
print("Marks", sound.sf(3))
print("Check heights", crop.pdf(320), sensor.pdf(100))

for law in (crop, bird_law, photons, sound, sensor):
    print(law.mean(), law.var())


ref = np.random.default_rng(919)
report("Library crop", ref.uniform(0, 500, n))
report("Library wait", ref.exponential(1/0.4, n))
report("Library count", ref.poisson(1, n))
report("Library sensor", ref.normal(100, 5, n))

grid = np.arange(4)
np.testing.assert_allclose(p, sound.pmf(grid))
cuts = [-3, -1, 0, 1.5, 2, 3]
areas = [Phi(x) for x in cuts]
np.testing.assert_allclose(areas, norm.cdf(cuts),
                           rtol=0, atol=1e-8)
print("Formula checks passed")


import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
truth = labels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

def predict(images):
    scores = np.column_stack([
        ((images-t)**2).sum(axis=1) for t in templates
    ])
    return scores.argmin(axis=1)

clean = predict(test)
print((clean == truth).sum(), len(test), test.mean())


levels = [4, 16, 64]
expected = []
for L in levels:
    photon_term = test.mean() / L
    read_term = 1 / L**2
    expected.append(photon_term + read_term)
    print(L, photon_term, read_term, expected[-1])


camera = np.random.default_rng(910)
repeats = 30
results = []
for L in levels:
    hits = 0
    squared_error = 0.0
    for rep in range(repeats):
        photons = camera.poisson(L * test)
        read = camera.standard_normal(test.shape)
        observed = (photons + read) / L
        guess = predict(observed)
        if rep == 0:
            print("First pass", L, truth[3], guess[3])
        hits += (guess == truth).sum()
        squared_error += ((observed - test)**2).sum()
    accuracy = hits / (repeats * len(test))
    mse = squared_error / (repeats * test.size)
    results.append((hits, accuracy, mse))
    print(L, hits, accuracy, mse)


eligible = []
for L, target, result in zip(levels, expected, results):
    hits, accuracy, mse = result
    print(L, abs(mse - target))
    if accuracy >= 0.85 and mse <= 0.025:
        eligible.append(L)

print("Choice", min(eligible) if eligible else "None")
