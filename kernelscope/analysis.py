"""Control flow and value ranges.

The arithmetic unit is 16 bits wide, so a 32-bit value costs about twice as much. Proving that a value
stays below 65,536 lets the compiler drop its upper half.
"""
from __future__ import annotations

from .spirv import BUILTINS, Module

FULL = 0xFFFFFFFF
INT_MAX = 0x7FFFFFFF


class Flow:
    def __init__(self, m: Module):
        self.block = {b.id: b for b in m.blocks}
        self.succ = {b.id: self._targets(b.insts[-1]) for b in m.blocks}
        entry, seen, post = m.blocks[0].id, set(), []
        stack = [(entry, iter(self.succ[entry]))]
        seen.add(entry)
        while stack:
            b, it = stack[-1]
            nxt = next((s for s in it if s not in seen), None)
            if nxt is None:
                post.append(b)
                stack.pop()
            else:
                seen.add(nxt)
                stack.append((nxt, iter(self.succ[nxt])))
        self.order = post[::-1]
        self.pred = {b: [] for b in self.order}
        for b in self.order:
            for s in dict.fromkeys(self.succ[b]):
                self.pred[s].append(b)
        rank = {b: i for i, b in enumerate(self.order)}
        self.idom = {entry: entry}
        changed = True
        while changed:
            changed = False
            for b in self.order[1:]:
                new = None
                for p in self.pred[b]:
                    if p not in self.idom:
                        continue
                    if new is None:
                        new = p
                        continue
                    x = p
                    while x != new:
                        while rank[x] > rank[new]:
                            x = self.idom[x]
                        while rank[new] > rank[x]:
                            new = self.idom[new]
                if self.idom.get(b) != new:
                    self.idom[b] = new
                    changed = True

    @staticmethod
    def _targets(t):
        if t.op == "Branch":
            return [t.args[0]]
        if t.op == "BranchConditional":
            return t.args[1:3]
        if t.op == "Switch":
            return [t.args[1]] + t.args[3::2]
        return []

    def dominates(self, a, b):
        while True:
            if a == b:
                return True
            if self.idom[b] == b:
                return False
            b = self.idom[b]


def full(t):
    if t is None or t.kind in ("struct", "array", "ptr", "void"):
        return None
    if t.kind == "vec":
        return [full(t.elem)] * t.count
    return 1 if t.kind == "bool" else (1 << t.width) - 1


class Ranges:
    """Largest unsigned value each id can hold."""

    def __init__(self, m: Module, flow: Flow, groups):
        self.m, self.flow, self.max, self.defs = m, flow, {}, {}
        n, l = groups, m.local_size
        self.ids = {
            "NumWorkgroups": list(n), "WorkgroupSize": list(l), "WorkgroupId": [x - 1 for x in n], "LocalInvocationId": [x - 1 for x in l],
            "GlobalInvocationId": [a * b - 1 for a, b in zip(n, l)], "LocalInvocationIndex": l[0] * l[1] * l[2] - 1,
        }
        for b in flow.order:
            for i in flow.block[b].insts:
                if i.id:
                    self.defs[i.id] = (i, b)
        for rnd in range(40):
            changed = False
            for b in flow.order:
                for i in flow.block[b].insts:
                    if not i.id or i.type is None:
                        continue
                    new = self._phi(i, b) if i.op == "Phi" else self._step(i)
                    old = self.max.get(i.id)
                    if new != old:
                        if rnd >= 3 and i.op == "Phi" and old is not None:
                            new = full(i.type)
                        if new != old:
                            self.max[i.id] = new
                            changed = True
            if not changed:
                break
        else:
            self.max = {i: full(d.type) for i, (d, _) in self.defs.items()}

    def const(self, i):
        c = self.m.consts.get(i)
        return c[1] if c and not isinstance(c[1], list) else None

    def of(self, i):
        if i in self.m.consts:
            t, v = self.m.consts[i]
            if isinstance(v, list):
                return [x[1] & full(t.elem) for x in v] if t.kind == "vec" and t.elem.kind in ("int", "bool") else v
            return v & full(t) if t.kind in ("int", "bool") else v
        return self.max.get(i)

    def _phi(self, i, b):
        top, seen = full(i.type), []
        for v, p in zip(i.args[::2], i.args[1::2]):
            r = self.of(v)
            if p in self.flow.pred[b] and self.flow.dominates(b, p):
                bound = self._loop_bound(i.id, v, b, p)
                if bound is not None and bound <= top:
                    r = bound
            if r is not None:
                seen.append(r)
        if not seen or isinstance(top, list):
            return top if isinstance(top, list) else None
        return max(seen)

    def _loop_bound(self, phi, nxt, header, latch):
        """`for (i = a; i < N; i += k)` keeps i at or below N - 1 + k."""
        d = self.defs.get(nxt, (None,))[0]
        if d is None or d.op != "IAdd" or phi not in d.args:
            return None
        k = self.const(d.args[1] if d.args[0] == phi else d.args[0])
        if k is None or k > 1 << 20:
            return None
        b = latch
        while True:
            t = self.flow.block[b].insts[-1]
            if t.op == "BranchConditional" and t.args[1] != t.args[2] and self.flow.pred[t.args[1]] == [b] and self.flow.dominates(t.args[1], latch):
                c = self.defs.get(t.args[0], (None,))[0]
                if c is not None and c.op in ("ULessThan", "SLessThan") and c.args[0] == phi:
                    n = self.of(c.args[1])
                    if n is not None and (c.op[0] == "U" or n <= INT_MAX):
                        return max(n, 1) - 1 + k
            if b == header:
                return None
            b = self.flow.idom[b]

    def _step(self, i):
        t, a = i.type, i.args
        top = full(t)
        if i.op == "Load":
            var = BUILTINS.get(self.m.deco.get(a[0], {}).get(11, [0])[0])
            if var:
                return self.ids[var]
            d = self.defs.get(a[0], (None,))[0]
            if d is not None and d.op == "AccessChain":
                var = BUILTINS.get(self.m.deco.get(d.args[0], {}).get(11, [0])[0])
                k = self.const(d.args[1])
                if var and k is not None:
                    return self.ids[var][k]
            return top
        if i.op == "CompositeExtract":
            r = self.of(a[0])
            return r[a[1]] if isinstance(r, list) and len(a) == 2 and r[a[1]] is not None else top
        if i.op == "CompositeConstruct" and t.kind == "vec":
            r = [self.of(x) for x in a]
            return [top[0] if x is None else x for x in r] if len(r) == t.count and not any(isinstance(x, list) for x in r) else top
        if top is None or isinstance(top, list) or t.kind == "bool":
            return top
        r = [self.of(x) for x in a] if i.op != "ExtInst" else [self.of(x) for x in a[2:]]
        r = [FULL if x is None or isinstance(x, list) else x for x in r]
        cap = lambda v: v if v <= top else top
        largest = top >> 1  # the largest positive signed value of this type
        pos = len(r) > 1 and max(r[0], r[1]) <= largest
        if i.op == "IAdd":
            return cap(r[0] + r[1])
        if i.op == "IMul":
            return cap(r[0] * r[1])
        if i.op == "BitwiseAnd":
            return min(r[0], r[1])
        if i.op in ("BitwiseOr", "BitwiseXor"):
            return (1 << max(r[0].bit_length(), r[1].bit_length())) - 1
        if i.op == "ShiftRightLogical":
            k = self.const(a[1])
            return r[0] >> k if k is not None else r[0]
        if i.op == "ShiftLeftLogical":
            k = self.const(a[1])
            return cap(r[0] << k) if k is not None else top
        if i.op == "UDiv" or i.op == "SDiv" and pos:
            k = self.const(a[1])
            return r[0] // k if k else r[0]
        if i.op == "UMod" or i.op == "SRem" and pos:
            return min(r[0], max(r[1], 1) - 1)
        if i.op == "Select":
            return max(r[1], r[2])
        if i.op in ("UConvert", "Bitcast", "CopyObject"):
            return cap(r[0])
        if i.op == "SConvert":
            return r[0] if r[0] <= 0x7FFF else top
        if i.op == "BitCount":
            return t.width
        if i.op == "BitFieldUExtract":
            k = self.const(a[2])
            return cap((1 << k) - 1) if k is not None else top
        if i.op == "ExtInst":
            f = a[1]
            if f == 38 or f == 39 and pos:
                return min(r[0], r[1])
            if f == 41 or f == 42 and pos:
                return max(r[0], r[1])
            if f == 44 or f == 45 and max(r[1], r[2]) <= largest:
                return r[2]
            if f == 5 and r[0] <= largest:
                return r[0]
        return top
