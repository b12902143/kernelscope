"""Steps until 1, for every number up to 16,384."""
from array import array

COUNT = 16384


def steps(n):
    k = 0
    while n != 1:
        n, k = (n // 2 if n % 2 == 0 else 3 * n + 1), k + 1
    return k


def data(seed=1):
    return {0: array("I", bytes(4 * COUNT))}, (COUNT // 64,), lambda out: list(out[0]) == [steps(i + 1) for i in range(COUNT)]
