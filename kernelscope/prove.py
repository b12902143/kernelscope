"""Do two versions of a shader give the same answer for every input, not just for the ones we tried?

Both programs are executed once with unknown inputs. Every bit becomes a node in a graph of AND gates, and
identical nodes are shared, so most of an edit that is right collapses to nothing. What is left goes to
the SAT solver in cdcl.cpp as the question "is there an input where the answers differ?".

Loops whose length depends on the input are followed for a limited number of rounds, and the result says so.
Long loops are proved one path of the original at a time: no entries, one entry, two entries and so on.
Multiplication and division by unknown values start out as black boxes that only promise equal results for
equal operands; if that is not enough they are opened up.

A line `//@ assume CONDITION` in the original shader states what every valid input fulfils.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

from .cdcl import solve
from .kernel import Kernel
from .machine import Machine

PATTERNS = 256  # random inputs carried along with every node; they rule out most questions without a solver
ALL = (1 << PATTERNS) - 1
NEVER = 31  # the binding that stands for a broken assumption


class Undecided(Exception):
    pass


@dataclass
class Verdict:
    kind: str  # "equal", "different" or "undecided"
    text: str
    rounds: int = None  # for "equal": how many rounds of each loop were followed, None for any number
    inputs: dict = None  # for "different": {binding: {16-bit word: value}}


class Graph:
    """Literals are 2 * node + negated. Node 0 is false, so literal 1 is true."""

    def __init__(self, exact, limit=2_000_000, deadline=float("inf")):
        self.deadline = deadline
        self.left, self.right, self.sig, self.known = [0], [0], [0], {}
        self.exact, self.limit = exact, limit
        self.box, self.rule = {}, {}  # black box applications: kind -> [(operands, results)], and how to evaluate them
        self.box_of = {}  # node of a result bit -> (kind, index)
        self.table, self.assumed = {}, []
        self.valid = ALL
        self.offset = {}  # (lower, upper) word of a 32-bit value -> (the same for its base, constant added to it)
        self.offset16 = {}
        self.decisions = []
        self.context = 1  # only inputs with this condition matter at the moment
        self.rng = random.Random(7)
        self.free, self.missed = [], []
        self.inputs = [({}, {}, self._salt()) for _ in range(PATTERNS)]  # values of free bits, memory, seed for the rest

    def _salt(self):
        return self.rng.getrandbits(62) | 1, self.rng.getrandbits(62)

    # ---- bits ----
    def var(self, sig=None):
        if sig is None:
            self.free.append(len(self.left))
            sig = self.rng.getrandbits(PATTERNS)
        self.left.append(-1), self.right.append(-1), self.sig.append(sig)
        return 2 * len(self.left) - 2

    def value(self, x):
        return self.sig[x >> 1] ^ (ALL if x & 1 else 0)

    def both(self, x, y):
        if x > y:
            x, y = y, x
        if x < 2:
            return y if x else 0
        if x == y:
            return x
        if x == y ^ 1:
            return 0
        key = x << 32 | y
        n = self.known.get(key)
        if n is None:
            n = self.known[key] = 2 * len(self.left)
            if n > 2 * self.limit:
                raise Undecided("the shader is too large for a proof")
            self.left.append(x), self.right.append(y), self.sig.append(self.value(x) & self.value(y))
        return n

    def either(self, x, y):
        return self.both(x ^ 1, y ^ 1) ^ 1

    def differ(self, x, y):
        flip = x & 1 ^ y & 1
        x, y = x & ~1, y & ~1
        if x == 0 or y == 0:
            return (x | y) ^ flip
        return self.either(self.both(x, y ^ 1), self.both(x ^ 1, y)) ^ flip

    def pick(self, c, x, y):
        if x == y:
            return x
        if c < 2:
            return x if c else y
        if x == y ^ 1:
            return self.differ(c, y)
        return self.either(self.both(c, x), self.both(c ^ 1, y))

    # ---- words, lowest bit first ----
    def pick_word(self, c, x, y):
        return x if x == y else tuple(self.pick(c, a, b) for a, b in zip(x, y))

    def any(self, x):
        r = 0
        for b in x:
            r = self.either(r, b)
        return r

    def same(self, x, y):
        r = 1
        for a, b in zip(x, y):
            r = self.both(r, self.differ(a, b) ^ 1)
        return r

    def add(self, x, y, carry=0):
        out = []
        for a, b in zip(x, y):
            h = self.differ(a, b)
            out.append(self.differ(h, carry))
            carry = self.either(self.both(a, b), self.both(h, carry))
        return tuple(out), carry

    def sub(self, x, y, borrow=0):
        out, carry = self.add(x, tuple(b ^ 1 for b in y), borrow ^ 1)
        return out, carry ^ 1

    def add_constant(self, x, c, last=None):
        """x + c, written as base + constant however many steps it took to get there. This makes the address of
        entry 5 the same node whether a loop counted up to it or an unrolled one reached it at once.
        With `last` = (lower word, constant, result, kind) x is the upper word that goes with it."""
        if last is None:
            base, off = self.offset16.get(x, (x, 0))
            off = off + c & 0xFFFF
            r = self.add(base, word(off))[0]
            self.offset16[r] = (base, off)
            return r
        low, c_low, r_low, _ = last
        (bl, bh), off = self.offset.get((low, x), ((low, x), 0))
        off = off + c_low + (c << 16) & 0xFFFFFFFF
        r = self.add(bl + bh, word(off, 32))[0][16:]
        self.offset[r_low, r] = ((bl, bh), off)
        return r

    def shift(self, x, n, kind):
        """kind: SHL, SHR or SAR; only the lowest four bits of n count."""
        fill = x[-1] if kind == "SAR" else 0
        for k in range(4):
            s = 1 << k
            moved = (0,) * s + x[:-s] if kind == "SHL" else x[s:] + (fill,) * s
            x = self.pick_word(n[k], moved, x)
        return x

    def pin(self, x):
        """Replace bits that can only have one value here by that value."""
        mask, out = self.valid & self.value(self.context), []
        for b in x:
            v = self.value(b) & mask
            out.append(0 if b > 1 and v == 0 and self.always([b ^ 1]) else 1 if b > 1 and v == mask and self.always([b]) else b)
        return tuple(out)

    def multiply(self, x, y):
        """16 x 16 -> 32 bits."""
        x, y = self.pin(x), self.pin(y)
        cx, cy = constant(x), constant(y)
        if cx is None and cy is None and not self.exact:
            return self.apply("product", tuple(sorted((x, y))), 32, lambda a: a[0] * a[1])
        if cx is not None:
            x, y = y, x
        total = (0,) * 32
        for k, b in enumerate(y):
            if b:
                part = (0,) * k + tuple(self.both(a, b) for a in x) + (0,) * (16 - k)
                total = self.add(total, part)[0]
        return total

    def divide(self, x, y):
        """Quotient and remainder of 32-bit values; dividing by zero gives zero, as in sim.cpp."""
        x, y = self.pin(x), self.pin(y)
        cx, cy = constant(x), constant(y)
        if cy is not None and cx is not None or cy == 0:
            return word(cx // cy if cy else 0, 32), word(cx % cy if cy else 0, 32)
        if not self.exact:
            q = self.apply("quotient", (x, y), 64, lambda a: (a[0] // a[1] | a[0] % a[1] << 32) if a[1] else 0)
            return q[:32], q[32:]
        rest, out = (0,) * 32, [0] * 32
        for k in range(31, -1, -1):
            top, rest = rest[31], (x[k],) + rest[:31]
            less, borrow = self.sub(rest, y)
            fits = self.either(top, borrow ^ 1)
            out[k], rest = fits, self.pick_word(fits, less, rest)
        some = self.any(y)
        return tuple(self.both(some, b) for b in out), tuple(self.both(some, b) for b in rest)

    # ---- black boxes: memory, and arithmetic that is not opened up ----
    def numbers(self, x):
        """The value of a word in each random pattern."""
        rows = [format(self.value(b), f"0{PATTERNS}b") for b in reversed(x)]
        return [int("".join(c), 2) for c in zip(*rows)][::-1]

    def apply(self, kind, operands, bits, f):
        """Results of an unknown function. Equal operands give the same nodes, also when only the solver can see that they are equal."""
        key, here = (kind, operands), (kind, operands, self.context)
        for k in (key, here):
            if k in self.table:
                return self.table[k]
        calls = self.box.setdefault(kind, [])
        mine = tuple(self.value(b) for o in operands for b in o)
        mask = self.valid & self.value(self.context)
        for other, result in calls:
            if all((a ^ self.value(b)) & mask == 0 for a, b in zip(mine, (b for o in other for b in o))) and self.always([self.same(a, b) for a, b in zip(operands, other)]):
                self.table[here] = result  # equal under the present condition, perhaps not under another one
                return result
        result = tuple(self.var(0) for _ in range(bits))
        for b in result:
            self.box_of[b >> 1] = (kind, len(calls))
        calls.append((operands, result))
        self.rule[kind] = f
        self._fill(kind, len(calls) - 1)
        self.table[key] = result
        return result

    def _fill(self, kind, k):
        """Work out the results of one application for every random input."""
        operands, result = self.box[kind][k]
        args = zip(*(self.numbers(o) for o in operands))
        got = [self._content(kind, a[0], i) for a, i in zip(args, self.inputs)] if kind.startswith("memory") else map(self.rule[kind], args)
        rows = [format(v, f"0{len(result)}b") for v in reversed(list(got))]
        for b, c in zip(result, reversed(list(zip(*rows)))):
            self.sig[b >> 1] = int("".join(c), 2)

    def _content(self, name, address, given):
        """Small numbers come up more often, because those are the ones that lead somewhere."""
        _, cells, (m, c) = given
        if (name, address) in cells:
            return cells[name, address]
        h = ((address + 1) * m ^ hash_text(name) * c) * 0x9E3779B97F4A7C15 & (1 << 64) - 1
        h ^= h >> 29
        h = h * 0xBF58476D1CE4E5B9 & (1 << 64) - 1
        return (h >> 40) % (1 << (h >> 20) % 17)

    def memory(self, name, address):
        return self.apply("memory " + name, (address,), 16, None)

    def use(self, models):
        """Replace the random inputs by variations of inputs that the solver found, which fulfil the assumptions."""
        self.inputs = []
        for k in range(PATTERNS):
            bits, cells = models[k % len(models)]
            if k >= len(models):
                cells = {a: v if self.rng.random() < .75 else self.rng.getrandbits(16) >> self.rng.randrange(17) for a, v in cells.items()}
            self.inputs.append((bits, cells, self._salt()))
        free, done, left, right, sig = set(self.free), set(), self.left, self.right, self.sig
        for n in range(1, len(left)):
            if left[n] >= 0:
                x, y = left[n], right[n]
                sig[n] = (sig[x >> 1] ^ (ALL if x & 1 else 0)) & (sig[y >> 1] ^ (ALL if y & 1 else 0))
            elif n in free:
                sig[n] = int("".join(str(i[0][n]) if n in i[0] else str(self.rng.getrandbits(1)) for i in reversed(self.inputs)), 2)
            elif self.box_of[n] not in done:
                done.add(self.box_of[n])
                self._fill(*self.box_of[n])
        self.valid = ALL
        for x in self.assumed:
            self.valid &= self.value(x)

    # ---- questions ----
    def hurry(self):
        if time.monotonic() > self.deadline:
            raise Undecided("it took too long")

    def suppose(self, x):
        self.assumed.append(x)
        self.valid &= self.value(x)

    def always(self, lits, budget=3000):
        """True if every literal holds whenever the assumptions and the context do. A 'no' may also mean 'could not tell'."""
        bad = 0
        for l in lits:
            bad = self.either(bad, l ^ 1)
        bad = self.both(bad, self.context)
        if bad == 0:
            return True
        if self.value(bad) & self.valid:
            return False
        answer = self.ask(bad, budget, 1)
        if answer:  # the random inputs missed this difference, so learn from it
            self.missed.append(self.model)
            if len(self.missed) % 8 == 0:
                self.use(self.missed[-64:])
        return answer is False

    def decision(self, x):
        """The same condition written in another way gets the same node, so that both programs take the same paths."""
        if x < 2:
            return x
        mask = self.valid & self.value(self.context)
        for y in (0, *self.decisions):
            for z in (y, y ^ 1):
                if x == z or (self.value(x) ^ self.value(z)) & mask == 0 and self.always([self.differ(x, z) ^ 1]):
                    return z
        self.decisions.append(x)
        return x

    def ask(self, goal, budget, seconds=1e9):
        """Is there an input with `goal` and all assumptions? Returns False, or the value of every node that matters."""
        facts = [goal, *self.assumed]
        if 0 in facts:
            return False
        lucky = self.value(goal)
        for x in self.assumed:
            lucky &= self.value(x)
        if lucky:
            return self._from_random_input(goal, lucky.bit_length() - 1)
        for _ in range(200):
            self.hurry()
            number, clauses, todo, calls = {}, [], [f >> 1 for f in facts], set()
            while todo:
                n = todo.pop()
                if n in number or n == 0:
                    continue
                number[n] = len(number)
                if self.left[n] >= 0:
                    todo += (self.left[n] >> 1, self.right[n] >> 1)
                elif n in self.box_of and self.box_of[n] not in calls:
                    calls.add(self.box_of[n])
                    kind, k = self.box_of[n]
                    args, result = self.box[kind][k]
                    todo += [b >> 1 for a in (*args, result) for b in a]
            lit = lambda x: 2 * number[x >> 1] + (x & 1)
            for n in number:
                if self.left[n] >= 0:
                    a, b, me = lit(self.left[n]), lit(self.right[n]), 2 * number[n]
                    clauses += ([me + 1, a], [me + 1, b], [me, a ^ 1, b ^ 1])
            clauses += [[lit(f)] for f in facts if f != 1]
            if len(number) > 400_000:
                raise Undecided("the question is too large for the solver")
            m = solve(len(number), clauses, budget=budget, seconds=min(seconds, max(.1, self.deadline - time.monotonic())))
            if m is None:
                return None
            if m is False:
                return False
            true = lambda x: x & 1 if x < 2 else m[number[x >> 1]] ^ (x & 1)
            num = lambda w: sum(int(true(b)) << k for k, b in enumerate(w))
            more = self._broken_promises(calls, num)
            if not more:
                self.model = {n: int(m[k]) for n, k in number.items() if self.left[n] < 0}, {(kind, num(self.box[kind][k][0][0])): num(self.box[kind][k][1]) for kind, k in calls if kind.startswith("memory")}
                return true, num, calls
            facts += more
        return None

    def _from_random_input(self, goal, k):
        """One of the random inputs is already an answer."""
        seen, calls, todo = set(), set(), [x >> 1 for x in (goal, *self.assumed)]
        while todo:
            n = todo.pop()
            if n in seen or n == 0:
                continue
            seen.add(n)
            if self.left[n] >= 0:
                todo += (self.left[n] >> 1, self.right[n] >> 1)
            elif n in self.box_of and self.box_of[n] not in calls:
                calls.add(self.box_of[n])
                kind, j = self.box_of[n]
                todo += [b >> 1 for a in (*self.box[kind][j][0], self.box[kind][j][1]) for b in a]
        true = lambda x: self.value(x) >> k & 1
        num = lambda w: sum(true(b) << i for i, b in enumerate(w))
        self.model = {n: true(2 * n) for n in self.free}, {(kind, num(self.box[kind][j][0][0])): num(self.box[kind][j][1]) for kind in self.box if kind.startswith("memory") for j in range(len(self.box[kind]))}
        return true, num, calls

    def _broken_promises(self, calls, num):
        """The solver may give a black box any value. Add the facts that this answer ignored."""
        more, seen = [], {}
        for kind, k in calls:
            args, result = self.box[kind][k]
            a, r = tuple(num(x) for x in args), num(result)
            if kind in ("product", "quotient"):
                real = a[0] * a[1] if kind == "product" else (a[0] // a[1] | a[0] % a[1] << 32) if a[1] else 0
                if r != real:
                    here = 1
                    for x, v in zip(args, a):
                        here = self.both(here, self.same(x, word(v, len(x))))
                    more.append(self.either(here ^ 1, self.same(result, word(real, len(result)))))
            other = seen.setdefault((kind, a), (args, result, r))
            if other[2] != r:
                here = 1
                for x, y in zip(args, other[0]):
                    here = self.both(here, self.same(x, y))
                more.append(self.either(here ^ 1, self.same(result, other[1])))
        return more


def hash_text(s):
    h = 1469598103934665603
    for c in s.encode():
        h = (h ^ c) * 1099511628211 & (1 << 64) - 1
    return h | 1


def word(v, bits=16):
    return tuple(v >> k & 1 for k in range(bits))


def constant(x):
    return sum(b << k for k, b in enumerate(x)) if max(x) < 2 else None


class State:
    def __init__(self, guard, regs, flag, stack, rounds):
        self.guard, self.regs, self.flag, self.stack, self.rounds = guard, regs, flag, stack, rounds
        self.last = None  # the addition that set the flag


class Run:
    """One program with unknown inputs, for one unknown invocation."""

    def __init__(self, g: Graph, program, ids, machine, narrowed=(), rounds=3, path=None):
        """path: {number of the branch: side to take}; after that any side that is possible. `forks` lists the sides not taken."""
        self.g, self.p, self.ids, self.machine, self.narrowed, self.max = g, program, ids, machine, narrowed, rounds
        self.path, self.forks, self.turns, self.branches, self.dead = path, [], {}, 0, False
        self.writes = {}  # binding -> [(guard, address, value)]
        self.outside = self.unfinished = 0  # conditions under which it reads too far, or a loop goes on
        for s in program.segments:
            if s.kind == "shared" or s.kind == "buffer" and s.written and any(i.op in ("LD", "ATOM") and program.segments[i.seg] is s for i in program.code):
                raise Undecided("invocations exchange data")
        self.rank, self.heads = self._order()
        self._go()

    def _order(self):
        """Visit instructions so that branches meet again before the program goes on, and loops finish before what follows them."""
        code = self.p.code
        succ = [[] if i.op == "RET" else [i.target] if i.op == "BR" else [i.target, k + 1] if i.target is not None else [k + 1] for k, i in enumerate(code)]
        starts = sorted({0} | {t for k, i in enumerate(code) if i.target is not None for t in (i.target, k + 1) if t < len(code)} | {k + 1 for k, i in enumerate(code) if i.op == "RET" and k + 1 < len(code)})
        end = {s: (starts[n + 1] if n + 1 < len(starts) else len(code)) - 1 for n, s in enumerate(starts)}
        out = {s: list(dict.fromkeys(succ[end[s]])) for s in starts}
        pred = {s: [p for p in starts if s in out[p]] for s in starts}
        dom = {s: set(starts) for s in starts}
        dom[0], changed = {0}, True
        while changed:
            changed = False
            for s in starts[1:]:
                new = set.intersection(*(dom[p] for p in pred[s])) | {s} if pred[s] else {s}
                if new != dom[s]:
                    dom[s], changed = new, True
        loops = {}
        for s in starts:
            for h in out[s]:
                if h in dom[s]:
                    body, todo = loops.setdefault(h, {h}), [s]
                    while todo:
                        b = todo.pop()
                        if b not in body:
                            body.add(b)
                            todo += pred[b]
        depth = {s: sum(s in b for b in loops.values()) for s in starts}
        seen, post = {0}, []
        stack = [(0, iter(sorted(out[0], key=lambda t: depth[t])))]
        while stack:
            s, it = stack[-1]
            t = next((t for t in it if t not in seen), None)
            if t is None:
                post.append(s)
                stack.pop()
            else:
                seen.add(t)
                stack.append((t, iter(sorted(out[t], key=lambda t: depth[t]))))
        rank, n = {}, 0
        for s in reversed(post):
            for k in range(s, end[s] + 1):
                rank[k] = n
                n += 1
        return rank, loops

    def _go(self):
        g, zero = self.g, word(0)
        at = {0: State(1, [zero] * self.machine.registers, 0, [zero] * self.p.segments[0].words, {})}
        while at:
            pc = min(at, key=self.rank.get)
            s = at.pop(pc)
            g.hurry()
            g.context = s.guard
            for to, guard in self._step(pc, s):
                if guard == 0:
                    continue
                n = State(guard, list(s.regs), s.flag, s.stack, s.rounds)
                n.last = s.last
                if to in self.heads and self.rank[to] <= self.rank[pc]:
                    count, before = s.rounds.get(to, (0, None))
                    now = guard, len(self.turns)
                    if now != before:
                        count += 1
                    if count > self.max:
                        self.unfinished = g.either(self.unfinished, guard)
                        continue
                    n.rounds = {**s.rounds, to: (count, now)}
                elif to in self.heads:
                    n.rounds = {**s.rounds, to: (0, (guard, len(self.turns)))}
                if to in at:
                    o = at[to]
                    n.regs = [g.pick_word(guard, a, b) for a, b in zip(n.regs, o.regs)]
                    n.flag, n.last = g.pick(guard, n.flag, o.flag), None
                    if n.stack is not o.stack:
                        n.stack = [g.pick_word(guard, a, b) for a, b in zip(n.stack, o.stack)]
                    n.guard = g.either(guard, o.guard)
                    n.rounds = {h: max(n.rounds.get(h, (0, None)), o.rounds.get(h, (0, None)), key=lambda r: r[0]) for h in n.rounds.keys() | o.rounds.keys()}
                at[to] = n
        g.context = 1

    def _turn(self, c):
        """Follow one side of a branch and remember the other one."""
        g, k = self.g, self.branches
        if k in self.path:
            take = self.path[k]
        elif c < 2:
            return c
        elif k < max(self.path, default=0):
            raise Undecided("a path could not be followed again")
        else:
            take = None
            for side in (1, 0):
                m = g.ask(c if side else c ^ 1, 5000)
                if m is False:
                    continue
                if take is None:
                    take = side
                else:
                    self.forks.append({**self.turns, k: side})
            if take is None:
                self.dead, take = True, 0
        self.turns[k] = take
        if c < 2:
            self.dead |= c != take
            return c
        g.suppose(c if take else c ^ 1)
        return take

    def _step(self, pc, s):
        g, i = self.g, self.p.code[pc]
        a = [s.regs[v] if reg else word(v) for reg, v in i.src]
        op, r, r2 = i.op, None, None
        last, s.last = s.last, None
        if op in ("ADD", "SUB", "ADC", "SBB"):
            up = op in ("ADC", "SBB")
            r, s.flag = (g.add if op[0] == "A" else g.sub)(a[0], a[1], s.flag if up else 0)
            c = constant(a[1])
            if c is not None and (not up or last) and constant(a[0]) is None:
                c = c if op[0] == "A" else -c
                if not up:
                    r = g.add_constant(a[0], c)
                    s.last = (a[0], c, r, op[0])
                elif last[3] == op[0]:
                    r = g.add_constant(a[0], c, last)
        elif op == "GETB":
            r = (s.flag,) + word(0)[1:]
        elif op in ("AND", "OR", "XOR"):
            f = {"AND": g.both, "OR": g.either, "XOR": g.differ}[op]
            r = tuple(f(x, y) for x, y in zip(a[0], a[1]))
        elif op in ("SHL", "SHR", "SAR"):
            r = g.shift(a[0], a[1], op)
        elif op in ("MULLO", "MULHI"):
            p = g.multiply(a[0], a[1])
            r = p[:16] if op == "MULLO" else p[16:]
        elif op.startswith("SET"):
            x, y = a
            if op.endswith("S"):
                x, y = x[:15] + (x[15] ^ 1,), y[:15] + (y[15] ^ 1,)
            b = g.same(x, y) if op == "SETEQ" else g.same(x, y) ^ 1 if op == "SETNE" else g.sub(x, y)[1] if "LT" in op else g.sub(y, x)[1] ^ 1
            r = (b,) + word(0)[1:]
        elif op == "MOV":
            r = a[0]
        elif op == "SEL":
            r = g.pick_word(g.any(a[0]), a[1], a[2])
        elif op == "POPC":
            r = word(0)
            for b in a[0]:
                r = g.add(r, word(0), b)[0]
        elif op in ("CTZ", "CLZ"):
            r = word(16)
            for k, b in reversed(list(enumerate(a[0] if op == "CTZ" else a[0][::-1]))):
                r = g.pick_word(b, word(k), r)
        elif op == "SR":
            r = self.ids[i.imm // 2][16 * (i.imm & 1):][:16]
        elif op in ("UDIV", "UREM"):
            d = g.divide(a[0] + a[1], a[2] + a[3])[op == "UREM"]
            r, r2 = d[:16], d[16:]
        elif op == "LD":
            r = self._load(i, s, a)
        elif op == "ST":
            self._store(i, s, a)
        elif op in ("BR", "RET"):
            return [(i.target, s.guard)] if op == "BR" else []
        elif op in ("BNZ", "BZ"):
            c = g.any(a[0]) ^ (op == "BZ")
            if self.path is None:
                c = g.decision(c)
            else:
                c = self._turn(c)
                self.branches += 1
            return [(i.target, g.both(s.guard, c)), (pc + 1, g.both(s.guard, c ^ 1))]
        else:
            raise Undecided("invocations exchange data")
        for d, v in zip(i.dst, (r, r2)):
            s.regs[d] = v
        return [(pc + 1, s.guard)]

    def _address(self, i, s, a):
        g = self.g
        (low, high), off = g.offset.get((a[0], a[1]), ((a[0], a[1]), 0))
        addr = g.add(low + high, word(off + i.imm & 0xFFFFFFFF, 32))[0]
        over = g.add(a[0] + a[1], word(i.imm & 0xFFFFFFFF, 32))[1]
        words = self.p.segments[i.seg].words
        over = g.either(over, g.sub(addr, word(words, 32))[1] ^ 1) if i.imm >= 0 else g.sub(addr, word(words, 32))[1] ^ 1
        self.outside = g.either(self.outside, g.both(s.guard, over))
        if self.path is not None and over > 1:
            g.suppose(over ^ 1)
        return addr

    def _load(self, i, s, a):
        g, seg, addr = self.g, self.p.segments[i.seg], self._address(i, s, a)
        k = constant(addr)
        if seg.kind == "stack":
            if k is not None:
                return s.stack[k] if k < len(s.stack) else word(0)
            layer = list(s.stack)
            for b in range(len(layer).bit_length()):  # a tree of choices over the address bits
                if len(layer) == 1:
                    break
                layer = [g.pick_word(addr[b], layer[j + 1], layer[j]) if j + 1 < len(layer) else layer[j] for j in range(0, len(layer), 2)]
            return layer[0]
        b = "push" if seg.kind == "push" else seg.binding
        if b in self.narrowed:  # the other version stores these values in 16 bits, so the upper halves are zero
            if addr[0] > 1:
                raise Undecided("a 16-bit buffer is read in an unusual way")
            if addr[0]:
                return word(0)
            addr = addr[1:] + (0,)
        return g.memory(str(b), addr)

    def _store(self, i, s, a):
        g, seg, addr = self.g, self.p.segments[i.seg], self._address(i, s, a)
        if seg.kind != "stack":
            self.dead |= seg.binding == NEVER and self.path is not None
            return self.writes.setdefault(seg.binding, []).append((s.guard, addr, a[2]))
        k = constant(addr)
        new = list(s.stack)
        if k is not None:
            if k < len(new):
                new[k] = a[2]
        else:
            for j in range(len(new)):
                new[j] = g.pick_word(g.same(addr, word(j, 32)), a[2], new[j])
        s.stack = new


def final(g, writes, at):
    """Whether the word at address `at` was written, and what it holds in the end."""
    hit, value = 0, word(0)
    for guard, addr, v in writes:
        here = g.both(guard, g.same(addr, at))
        hit, value = g.either(hit, here), g.pick_word(here, v, value)
    return hit, value


def with_assumptions(source, assume=""):
    """Turn `//@ assume X` into code that writes to a buffer of its own if X does not hold. `assume` adds one at the start of main."""
    if assume:
        source = re.sub(r"(?m)^(void main\b[^{]*\{)", lambda m: f"{m[1]} if (!({assume})) assumption_broken = 1u;", source, count=1)
    if "//@ assume" not in source and not assume:
        return source, False
    out = re.sub(r"//@ assume (.*)", r"if (!(\1)) assumption_broken = 1u;", source)
    return re.sub(r"(?m)^(void main\b)", f"layout(set = 0, binding = {NEVER}) writeonly buffer AssumptionBroken {{ uint assumption_broken; }}; \\1", out, count=1), True


def invocation(g, local, groups):
    """An unknown invocation: bits for its place in the group and for the group."""
    fresh = lambda n: tuple(g.var() for _ in range(n))
    if any(x & (x - 1) for x in local):
        raise Undecided("local_size is not a power of two")
    parts, group, whole = [], [], []
    for l, n in zip(local, groups):
        lo, hi = fresh(l.bit_length() - 1), fresh((n - 1).bit_length())
        parts.append(lo + word(0, 32 - len(lo)))
        group.append(hi + word(0, 32 - len(hi)))
        whole.append((lo + group[-1])[:32])
        if n & (n - 1):
            g.suppose(g.sub(group[-1], word(n, 32))[1])
    index = sum((p[: l.bit_length() - 1] for p, l in zip(parts, local)), ())
    return whole + parts + group + [index + word(0, 32 - len(index))]


def compare(original: Kernel, edit: Kernel, buffers, groups, small_buffers=None, narrowed=(), rounds=33, assume="", machine=Machine(), budget=60_000, seconds=30) -> Verdict:
    """Tries to prove that both shaders write the same answer for every input of this size."""
    source, assumes = with_assumptions(original.source, assume)
    first = Kernel(source) if assumes else original
    sizes = {**buffers, NEVER: bytes(4)} if assumes else buffers
    try:
        start = time.monotonic()
        q = _Question(first.compile(sizes, groups, machine), edit.compile(small_buffers or buffers, groups, machine), tuple(groups) + (1,) * (3 - len(groups)),
                      narrowed, machine, min(budget, 3000), buffers, start + seconds / 8)
        v, _ = q.at_once(min(2, rounds), True)  # a quick look for a mistake, with real multipliers
        if v.kind == "different":
            return v
        q.budget, q.deadline = budget, start + seconds
        v, limited = q.at_once(min(2, rounds), False)
        if v.kind == "different" or v.kind == "equal" and not limited:
            return v
        best = v
        for n in [k for k in (2, 4, 9, 17, 33) if k <= rounds] if limited or v.kind == "undecided" else ():
            v = q.by_path(n)
            if v.kind == "different":
                return v
            if v.kind == "undecided":
                break
            best = v
            if not q.limited:
                return v
        if best.kind == "undecided":
            return q.at_once(2, True)[0]
        return best
    except Undecided as e:
        return Verdict("undecided", str(e))


class _Question:
    def __init__(self, a, b, groups, narrowed, machine, budget, buffers, deadline):
        self.a, self.b, self.groups, self.narrowed, self.machine, self.budget, self.buffers, self.deadline = a, b, groups, narrowed, machine, budget, buffers, deadline
        self.limited = False

    def _start(self, exact, rounds, path):
        g = Graph(exact, deadline=self.deadline)
        ids = invocation(g, self.a.local_size, self.groups)
        return g, ids, Run(g, self.a, ids, self.machine, self.narrowed, rounds, path)

    def at_once(self, rounds, exact):
        """All paths together."""
        try:
            g, ids, x = self._start(exact, rounds, None)
            for guard, _, _ in x.writes.pop(NEVER, []):
                g.suppose(guard ^ 1)
            g.suppose(x.outside ^ 1)  # valid inputs keep the original inside its buffers
            g.suppose(x.unfinished ^ 1)
            limited = x.unfinished != 0
            if bin(g.valid).count("1") < 8 and g.ask(1, 5000):  # random inputs rarely fulfil the assumptions
                g.use([g.model])
            return self._finish(g, ids, x, rounds if limited else None), limited
        except Undecided as e:
            return Verdict("undecided", str(e)), True

    def by_path(self, rounds):
        """One path of the original after the other. On a single path most of the edit's branches are decided too."""
        todo, done = [{}], 0
        self.limited = False
        try:
            while todo:
                g, ids, x = self._start(False, rounds, todo.pop())
                todo += x.forks
                if x.dead:
                    continue
                if x.unfinished:
                    self.limited = True
                    continue
                m = g.ask(1, 20_000)
                if m is False:
                    continue
                if m:
                    g.missed = [g.model]
                    g.use(g.missed)
                v = self._finish(g, ids, x, rounds)
                if v.kind != "equal":
                    return v
                done += 1
                if done + len(todo) > 200:
                    return Verdict("undecided", "there are too many paths")
        except Undecided as e:
            return Verdict("undecided", str(e))
        return self._equal(rounds if self.limited else None)

    @staticmethod
    def _equal(rounds):
        return Verdict("equal", "same answer for every input of this size" + (f" with up to {rounds} rounds of each loop in the original" if rounds else ""), rounds)

    def _finish(self, g, ids, x, rounds):
        y = Run(g, self.b, ids, self.machine, rounds=2 * (rounds or 33) + 2)
        goals = [("reads or writes outside a buffer", y.outside), ("needs more rounds of a loop", y.unfinished)]
        for binding in x.writes.keys() | y.writes.keys():
            wx, wy = ([w for w in r.writes.get(binding, []) if w[0]] for r in (x, y))
            if wx == wy:
                continue
            at = tuple(g.var() for _ in range(32))
            for j, (_, addr, _) in enumerate(wx + wy):  # random inputs should look at words that are written
                some = sum(1 << k for k in range(j, PATTERNS, len(wx + wy)))
                for a, b in zip(at, addr):
                    g.sig[a >> 1] = g.sig[a >> 1] & ~some | g.value(b) & some
            (hx, vx), (hy, vy) = final(g, wx, at), final(g, wy, at)
            goals.append((binding, g.either(g.differ(hx, hy), g.both(hx, g.same(vx, vy) ^ 1))))
        for what, goal in goals:
            if goal == 0:
                continue
            m = g.ask(goal, self.budget)
            if m is None:
                return Verdict("undecided", "the solver gave up")
            if m and what == "needs more rounds of a loop":
                return Verdict("undecided", "the loops of the edit run longer than the original's")
            if m:
                text, words = example(g, m, ids, what, x, y, self.buffers, self.a)
                return Verdict("different", text, inputs=words)
        return self._equal(rounds)


def example(g, m, ids, what, x, y, buffers, program):
    """The input the solver found, in words and as {binding: {16-bit word: value}}."""
    _, num, calls = m
    where = []
    for i in ids[:3]:
        try:
            where.append(num(i))
        except KeyError:  # the question does not depend on it
            where.append(0)
    names = {str(s.binding) if s.kind == "buffer" else "push": s.name for s in program.segments}
    cells, words = {}, {}
    for kind, k in calls:
        if kind.startswith("memory "):
            (addr,), result = g.box[kind][k]
            b, e, v = kind[7:], num(addr), num(result)
            wide = 1 if b in map(str, x.narrowed) else max(1, getattr(buffers.get(int(b) if b != "push" else b), "itemsize", 2) // 2)
            cells[b, e // wide] = cells.get((b, e // wide), 0) | v << 16 * (e % wide)
            words.setdefault(b, {})[e] = v
    text = ", ".join(f"{names.get(b, b)}[{e}] = {v}" for (b, e), v in sorted(cells.items())[:12])
    how = f"gives another answer in binding {what}" if isinstance(what, int) else what
    return f"invocation {','.join(map(str, where))} {how} with {text or 'any input'}", words
