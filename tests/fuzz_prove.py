"""Checks the prover with random kernels from fuzz.py.

    python3 tests/fuzz_prove.py 0 60

1. The prover's own reading of a program has to agree with the simulator on random inputs.
2. One operator of the program is changed. If the prover says "equal", the simulator must find no difference
   on thousands of inputs; if it says "different", its example must really make the simulator's answers differ.
"""
import argparse
import pathlib
import random
import re
import sys
import time
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from fuzz import EDGE, program  # noqa: E402
from kernelscope import Kernel, Machine  # noqa: E402
from kernelscope.prove import Graph, Run, Undecided, compare, final, invocation, word  # noqa: E402

N, ROUNDS = 64, 9


def reading(k):
    """Evaluate the graph for the 256 random inputs it carries and compare with the simulator."""
    buffers = {0: array("I", bytes(8 * N)), 1: array("I", bytes(16 * N))}
    p = k.compile(buffers, (N // 8, 1, 1))
    g = Graph(False, deadline=time.monotonic() + 10)
    ids = invocation(g, p.local_size, (N // 8, 1, 1))
    r = Run(g, p, ids, Machine(), rounds=ROUNDS)
    me = g.numbers(ids[0])
    seen = [g.numbers(final(g, r.writes[1], g.add((0, 0, 0) + ids[0][:29], word(w, 32))[0])[1]) for w in range(8)]
    for pattern in range(0, 256, 16):
        data = array("H", bytes(8 * N))
        for (addr,), value in g.box.get("memory 0", []):
            a = g.numbers(addr)[pattern]
            if a < len(data):
                data[a] = g.numbers(value)[pattern]
        out = memoryview(k.simulate({0: data.tobytes(), 1: bytes(16 * N)}, (N // 8,)).buffers[1]).cast("H")
        if [out[8 * me[pattern] + w] for w in range(8)] != [s[pattern] for s in seen]:
            return False
    return True


def change(src, rng):
    head, body = src.split("void main() {")
    spots = [m for m in re.finditer(r" (\+|-|\*|&|\||\^|<|<=|>|>=|==|!=) ", body) if "k" not in body[m.start() - 3: m.start()] and "q" not in body[m.start() - 2: m.start()]]
    m = rng.choice(spots)
    other = {"+": "-|^", "-": "+^", "*": "+", "&": "|^", "|": "+^&", "^": "|+", "<": ["<=", ">"], "<=": ["<"], ">": [">="], ">=": [">"], "==": ["!="], "!=": ["=="]}[m[1]]
    return head + "void main() {" + body[: m.start()] + f" {rng.choice(other)} " + body[m.end():]


def one(seed):
    rng = random.Random(seed)
    src = program(rng)
    try:
        k = Kernel(src)
        if not reading(k):
            return seed, "WRONG reading"
        try:
            e = Kernel(change(src, rng))
        except ValueError:
            return seed, "does not compile"
        b = {0: array("I", bytes(8 * N)), 1: array("I", bytes(16 * N))}
        v = compare(k, e, b, (N // 8,), rounds=ROUNDS, budget=4000, seconds=5)
        if v.kind == "different":
            data = array("H", bytes(8 * N))
            for w, x in v.inputs.get("0", {}).items():
                data[w] = x
            b = {0: array("I", data.tobytes()), 1: array("I", b"\x5a" * (16 * N))}  # a word that is not written keeps its old value
            want = k.simulate(b, (N // 8,)).buffers
            try:
                return seed, "WRONG example" if e.simulate(b, (N // 8,)).buffers == want else "different"
            except RuntimeError:  # the edit reads outside an array
                return seed, "different"
        if v.kind == "equal":
            for _ in range(40):
                b[0] = array("I", [rng.choice(EDGE + [rng.getrandbits(32)] * 4 + [rng.randrange(100)]) for _ in range(2 * N)])
                if k.simulate(b, (N // 8,)).buffers != e.simulate(b, (N // 8,)).buffers:
                    return seed, "WRONG equal"
        return seed, v.kind
    except Undecided:
        return seed, "undecided"
    except Exception as x:
        return seed, f"WRONG {type(x).__name__}: {x}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    a = p.parse_args()
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, range(a.first, a.last)))
    print(dict(Counter(r.split(":")[0] for _, r in res)))
    for s, r in res:
        if r.startswith("WRONG"):
            print(f"seed {s}: {r}")
    sys.exit(any(r.startswith("WRONG") for _, r in res))
