"""Random 3-SAT with 100 variables, split into 4,096 parts. Every part is checked by a CPU solver.

Most seeds have 4.26 clauses per variable, where such problems are hardest and few parts have a solution.
Every third one has 3.4, so that many parts do.
"""
import pathlib
import random
import sys
from array import array

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from kernelscope.cdcl import solve  # noqa: E402

FIXED = 12


def instance(seed, variables=100, density=4.26):
    rng = random.Random(seed)
    clauses = [[2 * v + rng.randrange(2) for v in rng.sample(range(variables), 3)] for _ in range(round(variables * density))]
    return variables, clauses


def buffers(variables, clauses):
    """Renumber the variables so that the most used come first, then list where each literal is used."""
    count = [0] * variables
    for c in clauses:
        for l in c:
            count[l >> 1] += 1
    rank = {v: k for k, v in enumerate(sorted(range(variables), key=lambda v: -count[v]))}
    clauses = [[2 * rank[l >> 1] + (l & 1) for l in c] for c in clauses]
    use = [[] for _ in range(2 * variables)]
    for k, c in enumerate(clauses):
        for l in c:
            use[l].append(k)
    start = [0]
    for u in use:
        start.append(start[-1] + len(u))
    return clauses, {0: array("I", sum(clauses, [])), 1: array("I", start), 2: array("I", sum(use, [])), 3: array("I", bytes(4 << FIXED)),
                     "push": array("I", [variables, FIXED])}


def data(seed=1):
    variables, clauses = instance(seed, density=4.26 if seed % 3 else 3.4)
    clauses, b = buffers(variables, clauses)
    want = []

    def check(out):
        if not want:
            want.extend(int(solve(variables, clauses, [2 * v + (p >> v & 1) for v in range(FIXED)]) is not False) for p in range(1 << FIXED))
        return list(out[3]) == want
    return b, ((1 << FIXED) // 64,), check
