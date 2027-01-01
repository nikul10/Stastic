"""Chapter 2 | Counting, permutations and combinations."""

def check_count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Use a nonnegative Python integer.")

def perm(n, k):
    check_count(n)
    check_count(k)
    if k > n:
        return 0
    total = 1
    for used in range(k):
        total *= n - used
    return total

def factorial(n):
    return perm(n, n)

def choose(n, k):
    check_count(n)
    check_count(k)
    if k > n:
        return 0
    k = min(k, n - k)
    return perm(n, k) // factorial(k)

print(perm(8, 3), choose(8, 3), factorial(0))


def multiset_count(n, k):
    check_count(n)
    check_count(k)
    if n == 0:
        return 1 if k == 0 else 0
    return choose(n + k - 1, k)

def fixed_orders(counts):
    denominator = 1
    for count in counts:
        denominator *= factorial(count)
    return factorial(sum(counts)) // denominator

print(multiset_count(3, 2), fixed_orders([2, 2, 1]))


ordered = set()
envelopes = set()
for first in "ABC":
    for second in "ABC":
        ordered.add((first, second))
        envelopes.add(tuple(sorted((first, second))))

rankings = {pair for pair in ordered if pair[0] != pair[1]}
groups = {tuple(sorted(pair)) for pair in rankings}

assert len(ordered) == 3**2 == 9
assert len(envelopes) == multiset_count(3, 2) == 6
assert len(rankings) == perm(3, 2) == 6
assert len(groups) == choose(3, 2) == 3


import numpy as np

rng = np.random.default_rng(2026)
draws = rng.integers(0, 3, size=(90_000, 2))
counts = np.zeros((3, 3), dtype=int)
for i, j in draws:
    counts[min(i, j), max(i, j)] += 1
assert counts.sum() == 90_000
print(counts)


import math
import itertools as it

for n in range(9):
    assert factorial(n) == math.factorial(n)
    for k in range(n + 2):
        assert perm(n, k) == math.perm(n, k)
        assert choose(n, k) == math.comb(n, k)

print(math.comb(100, 50))


def how_many(results):
    return sum(1 for result in results)

for n in range(5):
    pool = range(n)
    for k in range(5):
        assert how_many(it.product(pool, repeat=k)) == n**k
        assert how_many(it.permutations(pool, k)) == perm(n, k)
        assert how_many(it.combinations(pool, k)) == choose(n, k)
        bags = it.combinations_with_replacement(pool, k)
        assert how_many(bags) == multiset_count(n, k)


from sklearn.model_selection import ParameterGrid

grid = [{"kernel": ["linear"]},
        {"kernel": ["rbf"], "gamma": [1, 10]}]
runs = list(ParameterGrid(grid))
assert len(runs) == 3
print(runs)


strings = set(it.permutations("LEVEL"))
assert len(strings) == fixed_orders([2, 2, 1]) == 30

# Images numbered 0, 1, 2 show the defect.
tests = list(it.combinations(range(10), 4))
defects = [sum(i < 3 for i in group) for group in tests]
assert len(tests) == 210
assert sum(r >= 1 for r in defects) == 175
assert sum(1 <= r <= 2 for r in defects) == 168

# Demonstrations 0 and 1 are long.
def valid_prompt(row):
    long = [i < 2 for i in row]
    adjacent = (long[0] and long[1]) or (long[1] and long[2])
    return any(long) and not adjacent

prompts = [p for p in it.permutations(range(6), 3)
           if valid_prompt(p)]
assert len(prompts) == 80
assert len({tuple(sorted(p)) for p in prompts}) == 16
print("All four worked examples agree.")


guides = ("G1", "G2", "G3")
community = ("C1", "C2", "C3", "C4", "C5")
screens = list(it.permutations(guides + community, 3))
policy_a = [s for s in screens if any(d in guides for d in s)]
policy_b = [s for s in screens if s[0] in guides]

def review_groups(rows):
    return {tuple(sorted(s)) for s in rows}

for name, rows in [("All", screens), ("A", policy_a),
                   ("B", policy_b)]:
    print(name, len(rows), len(review_groups(rows)))


def minutes(rows):
    return 0.5 * len(rows) + 2 * len(review_groups(rows))

assert review_groups(policy_a) == review_groups(policy_b)
assert (len(policy_a), len(policy_b)) == (276, 126)
assert len(review_groups(policy_a)) == 46
assert minutes(policy_a) - minutes(policy_b) == 75
