"""SPIR-V to 16-bit machine code for the simulated processor.

32-bit values live in two 16-bit registers. Every machine instruction takes one cycle, so the cost of a
source line is simply the number of instructions it turns into, times how often they run, plus waiting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .analysis import FULL, INT_MAX, Flow, Ranges
from .machine import Machine
from .spirv import BUILTINS, FLOAT, Inst, Module, Type, Unsupported

M16 = 0xFFFF
ALU = ["ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "SAR", "MULLO", "MULHI", "SETEQ", "SETNE", "SETLTU", "SETLEU", "SETLTS", "SETLES",
       "MOV", "SEL", "POPC", "CTZ", "CLZ", "ADC", "SBB", "GETB"]
OTHER = ["SR", "LD", "ST", "UDIV", "UREM", "ATOM", "BAR", "BR", "BNZ", "BZ", "RET"]
OPCODE = {n: i for i, n in enumerate(ALU + OTHER)}
ATOMIC = {n: i for i, n in enumerate(["IAdd", "ISub", "UMin", "UMax", "SMin", "SMax", "And", "Or", "Xor", "Exchange", "CompareExchange"])}
PURE = set(ALU) | {"SR", "LD", "UDIV", "UREM"}
SPECIAL = {"GlobalInvocationId": 0, "LocalInvocationId": 6, "WorkgroupId": 12, "LocalInvocationIndex": 18}


class V(int):
    """A virtual 16-bit register. Plain ints in operand position are immediates."""


@dataclass
class Ins:
    op: str
    dst: list = field(default_factory=list)
    src: list = field(default_factory=list)
    line: int = 0
    group: int = 0  # SPIR-V id this came from
    wide: int = 0  # 1: upper-half result, 2: upper-half operands, 3: only needed because an upper half exists
    seg: int = 0
    imm: int = 0
    sub: int = 0
    target: object = None
    spill: bool = False


@dataclass
class Segment:
    name: str
    kind: str  # buffer, push, shared, stack
    words: int
    binding: int = -1
    written: bool = False


@dataclass
class Ptr:
    seg: int
    off: int
    dyn: tuple | None
    type: Type


@dataclass
class Program:
    code: list
    segments: list
    registers: int
    spills: int
    local_size: tuple
    barriers: bool


def s16(x):
    return x - 0x10000 if x & 0x8000 else x


FOLD = {
    "ADD": lambda a, b: a + b, "SUB": lambda a, b: a - b, "AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b,
    "SHL": lambda a, b: a << (b & 15), "SHR": lambda a, b: a >> (b & 15), "SAR": lambda a, b: s16(a) >> (b & 15),
    "MULLO": lambda a, b: a * b, "MULHI": lambda a, b: a * b >> 16, "SETEQ": lambda a, b: a == b, "SETNE": lambda a, b: a != b,
    "SETLTU": lambda a, b: a < b, "SETLEU": lambda a, b: a <= b, "SETLTS": lambda a, b: s16(a) < s16(b), "SETLES": lambda a, b: s16(a) <= s16(b),
}


class Compiler:
    def __init__(self, m: Module, buffers: dict, groups, machine: Machine = Machine()):
        """buffers: binding -> size in bytes. Sizes are fixed at compile time so that small buffers get 16-bit addresses."""
        self.m, self.machine = m, machine
        self.flow = Flow(m)
        self.r = Ranges(m, self.flow, groups)
        self.groups = groups
        self.segments, self.ptrs, self.vals = [], {}, {}
        self.nv, self.line, self.gid, self.wm, self.cur = 0, 0, 0, 0, None
        self.barriers = False
        self._segments(buffers)
        self.code = {}  # label -> list of Ins, last ones are branches
        self.labels = []
        self._generate()
        self._phis()
        self._dead_code()
        self.spills = 0
        regs = self._allocate()
        self.program = Program(self._layout(regs), self.segments, machine.registers, self.spills, m.local_size, self.barriers)

    # ---- memory ----
    def _segments(self, buffers):
        stack = 0
        self.segments.append(Segment("stack", "stack", 0))
        for i, t in self.m.variables.items():
            d, pt = self.m.deco.get(i, {}), t.elem
            name = self.m.names.get(i) or self.m.names.get(pt.id, "")
            if t.storage in ("StorageBuffer", "Uniform"):
                if d.get(34, [0])[0] != 0:
                    raise Unsupported("only descriptor set 0 is supported")
                b = d[33][0]
                if b not in buffers:
                    raise Unsupported(f"no data given for binding {b} ({name})")
                self.segments.append(Segment(name, "buffer", buffers[b] // 2, b))
            elif t.storage == "PushConstant":
                self.segments.append(Segment(name, "push", buffers.get("push", 0) // 2))
            elif t.storage == "Workgroup":
                self.segments.append(Segment(name, "shared", self.m.size(pt)))
            elif t.storage == "Private":
                self.ptrs[i] = Ptr(0, stack, None, pt)
                stack += self.m.size(pt)
                continue
            else:
                continue
            self.ptrs[i] = Ptr(len(self.segments) - 1, 0, None, pt)
        for b in self.flow.order:
            for i in self.flow.block[b].insts:
                if i.op == "Variable":
                    self.ptrs[i.id] = Ptr(0, stack, None, i.type.elem)
                    stack += self.m.size(i.type.elem)
        self.segments[0].words = stack

    def _chain(self, i: Inst):
        base = self.ptrs[i.args[0]]
        t, off, dyn = base.type, base.off, base.dyn
        small = self.segments[base.seg].words <= 0x10000
        for x in i.args[1:]:
            k = self.r.const(x)
            if t.kind == "struct":
                off += self.m.offset(t, k)
                t = t.members[k]
                continue
            s = self.m.stride(t)
            if k is not None:
                off += k * s
            else:
                v = self.val(x)
                if small:
                    step = (self.mul((v[0],), (s,))[0], 0)
                else:
                    top = self.r.of(x)
                    step = self.mul(v if len(v) == 2 else (v[0], 0), (s & M16, s >> 16))
                    if top is not None and top * s <= M16:
                        step = (step[0], 0)
                if dyn is None:
                    dyn = step
                elif small:
                    dyn = (self.alu("ADD", dyn[0], step[0]), 0)
                else:
                    dyn = self.add(dyn, step)
            t = t.elem
        self.ptrs[i.id] = Ptr(base.seg, off, dyn, t)

    def _load(self, seg, off, dyn, t):
        if t.kind in ("vec", "array"):
            return [self._load(seg, off + k * self.m.stride(t), dyn, t.elem) for k in range(t.count)]
        if t.kind == "struct":
            return [self._load(seg, off + self.m.offset(t, k), dyn, x) for k, x in enumerate(t.members)]
        out = []
        for w in range(self.m.size(t)):
            self.wm = w
            out.append(self.e("LD", *(dyn or (0, 0)), seg=seg, imm=off + w))
        self.wm = 0
        return tuple(out)

    def _store(self, seg, off, dyn, t, v):
        if t.kind in ("vec", "array"):
            for k in range(t.count):
                self._store(seg, off + k * self.m.stride(t), dyn, t.elem, v[k])
        elif t.kind == "struct":
            for k, x in enumerate(t.members):
                self._store(seg, off + self.m.offset(t, k), dyn, x, v[k])
        else:
            self.segments[seg].written = True
            for w in range(self.m.size(t)):
                self.wm = 2 * w
                self.e("ST", *(dyn or (0, 0)), v[w], dst=0, seg=seg, imm=off + w)
            self.wm = 0

    # ---- emitting ----
    def new(self):
        self.nv += 1
        return V(self.nv)

    def e(self, op, *src, dst=1, seg=0, imm=0, sub=0, target=None):
        d = [self.new() for _ in range(dst)]
        self.cur.append(Ins(op, d, list(src), self.line, self.gid, self.wm, seg, imm, sub, target))
        return d[0] if dst == 1 else tuple(d)

    def alu(self, op, a, b=0):
        ka, kb = not isinstance(a, V), not isinstance(b, V)
        if ka and kb:
            return int(FOLD[op](a & M16, b & M16)) & M16
        if ka and op in ("ADD", "AND", "OR", "XOR", "MULLO", "MULHI", "SETEQ", "SETNE"):
            a, b, ka, kb = b, a, kb, ka
        if kb:
            if b == 0:
                if op in ("ADD", "SUB", "OR", "XOR", "SHL", "SHR", "SAR"):
                    return a
                if op in ("AND", "MULLO", "MULHI", "SETLTU"):
                    return 0
            if b == M16 and op == "AND":
                return a
            if op == "MULLO" and b & (b - 1) == 0:
                return self.alu("SHL", a, b.bit_length() - 1)
            if op == "MULHI" and b & (b - 1) == 0:
                return self.alu("SHR", a, 17 - b.bit_length()) if b > 1 else 0
        if ka and a == 0 and op in ("SHL", "SHR", "SAR"):
            return 0
        if not ka and not kb and a == b and op in ("XOR", "SUB"):
            return 0
        key = (op, ka, a, kb, b, self.wm)
        if key not in self.known:  # reuse a result already computed in this block
            self.known[key] = self.e(op, a, b)
        return self.known[key]

    def sel(self, c, a, b):
        if not isinstance(c, V):
            return a if c else b
        if type(a) is type(b) and a == b:
            return a
        if not isinstance(a, V) and not isinstance(b, V) and (a, b) == (1, 0):
            return c
        return self.e("SEL", c, a, b)

    def up(self, f, *a):
        """Run f while marking what it emits as work on an upper half."""
        old, self.wm = self.wm, 1
        r = f(*a)
        self.wm = old
        return r

    # ---- integer arithmetic on one or two words ----
    def add(self, a, b):
        if len(a) == 1:
            return (self.alu("ADD", a[0], b[0]),)
        for x, y in ((a, b), (b, a)):
            if not isinstance(x[0], V) and x[0] == 0:
                return y[0], self.up(self.alu, "ADD", a[1], b[1])
        lo = self.e("ADD", a[0], b[0])
        return lo, self.up(self.e, "ADC", a[1], b[1])

    def sub(self, a, b):
        if len(a) == 1:
            return (self.alu("SUB", a[0], b[0]),)
        if not isinstance(b[0], V) and b[0] == 0:
            return a[0], self.up(self.alu, "SUB", a[1], b[1])
        lo = self.e("SUB", a[0], b[0])
        return lo, self.up(self.e, "SBB", a[1], b[1])

    def mul(self, a, b):
        if len(a) == 1:
            return (self.alu("MULLO", a[0], b[0]),)
        for x, y in ((a, b), (b, a)):
            if not isinstance(y[0], V) and not isinstance(y[1], V):
                k = y[0] | y[1] << 16
                if k and k & (k - 1) == 0:
                    return self.shift("SHL", x, k.bit_length() - 1)
        lo = self.alu("MULLO", a[0], b[0])
        cross = lambda: self.alu("ADD", self.alu("ADD", self.alu("MULHI", a[0], b[0]), self.alu("MULLO", a[1], b[0])), self.alu("MULLO", a[0], b[1]))
        return lo, self.up(cross)

    def shift(self, op, a, k):
        """Shift by a constant."""
        if len(a) == 1:
            return (self.alu(op, a[0], k),)
        k &= 31
        if k == 0:
            return a
        lo, hi = a
        if op == "SHL":
            if k >= 16:
                return 0, self.up(self.alu, "SHL", lo, k - 16)
            return self.alu("SHL", lo, k), self.up(lambda: self.alu("OR", self.alu("SHL", hi, k), self.alu("SHR", lo, 16 - k)))
        if k >= 16:
            return self.alu(op, hi, k - 16), self.up(self.alu, "SAR", hi, 15) if op == "SAR" else 0
        part = self.up(self.alu, "SHL", hi, 16 - k)
        return self.alu("OR", self.alu("SHR", lo, k), part), self.up(self.alu, op, hi, k)

    def shift_var(self, op, a, n, top):
        if len(a) == 1:
            return (self.alu(op, a[0], n),)
        lo, hi = a
        r = self.alu("AND", n, 15)
        big = 0 if top <= 15 else self.alu("AND", self.alu("SHR", n, 4), 1)
        inv = self.alu("XOR", r, 15)
        if op == "SHL":
            l1 = self.alu("SHL", lo, r)
            h1 = self.up(lambda: self.alu("OR", self.alu("SHL", hi, r), self.alu("SHR", self.alu("SHR", lo, 1), inv)))
            return self.sel(big, 0, l1), self.up(self.sel, big, l1, h1)
        h1 = self.up(self.alu, op, hi, r)
        part = self.up(lambda: self.alu("SHL", self.alu("SHL", hi, 1), inv))
        l1 = self.alu("OR", self.alu("SHR", lo, r), part)
        return self.sel(big, h1, l1), self.up(self.sel, big, self.alu("SAR", hi, 15) if op == "SAR" else 0, h1)

    def eq(self, a, b, op="SETEQ"):
        if len(a) == 1 or not isinstance(a[1], V) and not isinstance(b[1], V) and a[1] == b[1]:
            return (self.alu(op, a[0], b[0]),)
        self.wm = 2
        hi = self.alu("XOR", a[1], b[1])
        self.wm = 3
        x = self.alu("OR", self.alu("XOR", a[0], b[0]), hi)
        self.wm = 0
        return (self.alu(op, x, 0),)

    def lt(self, a, b, signed=False, positive=False):
        """a < b"""
        if len(a) == 1:
            return (self.alu("SETLTS" if signed and not positive else "SETLTU", a[0], b[0]),)
        flip = signed and not positive
        if flip:
            self.wm = 2
            a, b = (a[0], self.alu("XOR", a[1], 0x8000)), (b[0], self.alu("XOR", b[1], 0x8000))
            self.wm = 0
        if not isinstance(a[1], V) and not isinstance(b[1], V) and a[1] == b[1]:
            return (self.alu("SETLTU", a[0], b[0]),)
        self.e("SUB", a[0], b[0], dst=0)
        self.wm = 3 if flip else 2
        self.e("SBB", a[1], b[1], dst=0)
        self.wm = 3
        r = self.e("GETB")
        self.wm = 0
        return (r,)

    def no(self, c):
        return (self.alu("XOR", c[0], 1),)

    def pick(self, c, a, b):
        if isinstance(a, list):
            return [self.pick(c, x, y) for x, y in zip(a, b)]
        out = [self.sel(c, a[0], b[0])]
        if len(a) == 2:
            out.append(self.up(self.sel, c, a[1], b[1]))
        return tuple(out)

    def div(self, op, a, b, n_const):
        if n_const and n_const & (n_const - 1) == 0:
            k = n_const.bit_length() - 1
            if op == "UDIV":
                return self.shift("SHR", a, k)
            mask = n_const - 1
            return tuple(self.alu("AND", w, mask >> 16 * i & M16) for i, w in enumerate(a))
        w = len(a)
        r = self.e(op, a[0], a[1] if w == 2 else 0, b[0], b[1] if w == 2 else 0, dst=2)
        return r[:w]

    def neg_if(self, c, v):
        return self.pick(c, self.sub(tuple(0 for _ in v), v), v)

    # ---- one SPIR-V instruction ----
    def val(self, i):
        if i in self.m.consts:
            return self._const(*self.m.consts[i])
        if i not in self.vals:
            raise Unsupported(f"line {self.line}: value %{i} has no supported definition")
        return self.vals[i]

    def _const(self, t, v):
        if isinstance(v, list):
            return [self._const(*x) for x in v]
        if t.kind == "float":
            raise Unsupported(f"line {self.line}: {FLOAT}")
        if t.kind == "bool":
            return (v,)
        return (v & M16,) if t.width == 16 else (v & M16, v >> 16 & M16)

    def _narrow(self, v, top):
        if isinstance(v, list):
            return [self._narrow(x, t) for x, t in zip(v, top)] if isinstance(top, list) else v
        return (v[0], 0) if len(v) == 2 and top is not None and top <= M16 else v

    def _inst(self, i: Inst):
        op, a, t = i.op, i.args, i.type
        if op in ("SelectionMerge", "LoopMerge", "Phi", "MemoryBarrier"):
            return
        if op == "Variable":
            if len(a) > 1:
                p = self.ptrs[i.id]
                self._store(p.seg, p.off, None, p.type, self.val(a[1]))
            return
        if op == "AccessChain":
            if BUILTINS.get(self.m.deco.get(a[0], {}).get(11, [0])[0]) is None:
                self._chain(i)
            return
        if op == "Store":
            p = self.ptrs[a[0]]
            return self._store(p.seg, p.off, p.dyn, p.type, self.val(a[1]))
        if op == "ControlBarrier":
            self.barriers = True
            return self.e("BAR", dst=0)
        if op == "AtomicStore":
            return self._atomic(i, a[0], "Exchange", self.val(a[3]))
        self.vals[i.id] = self._narrow(self._value(i, op, a, t), self.r.of(i.id))

    def _each(self, t, f, *vals):
        """Apply f to every component of a vector, or once to a scalar."""
        if t.kind == "vec":
            return [f(*(v[k] for v in vals)) for k in range(t.count)]
        return f(*vals)

    def _atomic(self, i, ptr, sub, v, cmp=(0, 0)):
        p = self.ptrs[ptr]
        if len(v) != 2:
            raise Unsupported(f"line {self.line}: only 32-bit atomics are supported")
        self.segments[p.seg].written = True
        return self.e("ATOM", *(p.dyn or (0, 0)), *v, *cmp, dst=2, seg=p.seg, imm=p.off, sub=ATOMIC[sub])

    def _is_short(self, i):
        v = self.val(i) if i in self.m.consts or i in self.vals else ()
        return isinstance(v, tuple) and len(v) == 1

    def _value(self, i, op, a, t):
        r = [self.r.of(x) for x in a]
        pos = len(r) > 1 and all(isinstance(x, int) for x in r[:2]) and max(r[:2]) <= (0x7FFF if self._is_short(a[0]) else INT_MAX)
        if op == "Undef":
            return self._const(*self.m._null(t))
        if op == "Load":
            return self._builtin(a[0], t) or self._load((p := self.ptrs[a[0]]).seg, p.off, p.dyn, p.type)
        if op == "ArrayLength":
            p = self.ptrs[a[0]]
            n = (self.segments[p.seg].words - self.m.offset(p.type, a[1])) // self.m.stride(p.type.members[a[1]])
            return n & M16, n >> 16
        if op.startswith("Atomic"):
            kind = op[6:]
            if kind == "Load":
                return self._atomic(i, a[0], "Or", (0, 0))
            if kind in ("IIncrement", "IDecrement"):
                return self._atomic(i, a[0], "IAdd" if kind[1] == "I" else "ISub", (1, 0))
            if kind == "CompareExchange":
                return self._atomic(i, a[0], kind, self.val(a[4]), self.val(a[5]))
            return self._atomic(i, a[0], kind, self.val(a[3]))
        if op == "CompositeConstruct":
            out = []
            for x in a:
                v = self.val(x)
                out += v if isinstance(v, list) and t.kind == "vec" else [v]
            return out
        if op == "CompositeExtract":
            v = self.val(a[0])
            for k in a[1:]:
                v = v[k]
            return v
        if op == "CompositeInsert":
            def put(v, path):
                return self.val(a[0]) if not path else [put(x, path[1:]) if k == path[0] else x for k, x in enumerate(v)]
            return put(self.val(a[1]), a[2:])
        if op == "VectorShuffle":
            both = self.val(a[0]) + self.val(a[1])
            return [both[k] if k < len(both) else both[0] for k in a[2:]]
        if op == "ExtInst":
            return self._ext(a, t, r)
        v = [self.val(x) for x in a]
        if op == "CopyObject":
            return v[0]
        if op == "Select":
            if isinstance(v[0], list):
                return [self.pick(c[0], x, y) for c, x, y in zip(*v)]
            return self.pick(v[0][0], v[1], v[2])
        signed = op[0] == "S"
        two = {
            "IAdd": self.add, "ISub": self.sub, "IMul": self.mul, "IEqual": self.eq, "INotEqual": lambda x, y: self.eq(x, y, "SETNE"),
            "LogicalEqual": self.eq, "LogicalNotEqual": lambda x, y: self.eq(x, y, "SETNE"),
            "LogicalAnd": lambda x, y: (self.alu("AND", x[0], y[0]),), "LogicalOr": lambda x, y: (self.alu("OR", x[0], y[0]),),
        }
        for n, k in (("BitwiseAnd", "AND"), ("BitwiseOr", "OR"), ("BitwiseXor", "XOR")):
            two[n] = lambda x, y, k=k: (self.alu(k, x[0], y[0]),) + ((self.up(self.alu, k, x[1], y[1]),) if len(x) == 2 else ())
        if op in two:
            return self._each(t, two[op], *v)
        if op[1:] in ("LessThan", "GreaterThan", "LessThanEqual", "GreaterThanEqual"):
            def cmp(x, y):
                if "Greater" in op:
                    x, y = y, x
                return self.no(self.lt(y, x, signed, pos)) if op.endswith("Equal") else self.lt(x, y, signed, pos)
            return self._each(t, cmp, *v)
        if op == "LogicalNot":
            return self._each(t, self.no, v[0])
        if op == "Not":
            return self._each(t, lambda x: (self.alu("XOR", x[0], M16),) + ((self.up(self.alu, "XOR", x[1], M16),) if len(x) == 2 else ()), v[0])
        if op == "SNegate":
            return self._each(t, lambda x: self.sub(tuple(0 for _ in x), x), v[0])
        if op in ("UConvert", "SConvert", "Bitcast"):
            n = (t.elem if t.kind == "vec" else t).width // 16
            if op == "Bitcast" and n != len(v[0][0] if t.kind == "vec" else v[0]):
                raise Unsupported(f"line {self.line}: bit casts must keep the component width")
            ext = lambda x: x[:n] if len(x) >= n else (x[0], self.up(self.alu, "SAR", x[0], 15) if signed else 0)
            return self._each(t, ext, v[0])
        if op.startswith("Shift"):
            kind = {"ShiftLeftLogical": "SHL", "ShiftRightLogical": "SHR", "ShiftRightArithmetic": "SAR"}[op]
            def sh(x, y):
                if not isinstance(y[0], V):
                    return self.shift(kind, x, y[0])
                return self.shift_var(kind, x, y[0], r[1] if isinstance(r[1], int) else FULL)
            return self._each(t, sh, *v)
        if op in ("UDiv", "UMod"):
            return self._each(t, lambda x, y: self.div("UDIV" if op == "UDiv" else "UREM", x, y, self.r.const(a[1])), *v)
        if op in ("SDiv", "SRem"):
            kind = "UDIV" if op == "SDiv" else "UREM"
            def sd(x, y):
                if pos:
                    return self.div(kind, x, y, self.r.const(a[1]))
                zero = tuple(0 for _ in x)
                sx, sy = self.lt(x, zero, True)[0], self.lt(y, zero, True)[0]
                q = self.div(kind, self.neg_if(sx, x), self.neg_if(sy, y), None)
                return self.neg_if(self.alu("XOR", sx, sy) if op == "SDiv" else sx, q)
            return self._each(t, sd, *v)
        if op == "BitCount":
            pop = lambda w: self.e("POPC", w) if isinstance(w, V) else bin(w).count("1")
            def count(x):
                n = pop(x[0]) if len(x) == 1 else self.alu("ADD", pop(x[0]), self.up(pop, x[1]))
                return (n, 0) if (t.elem if t.kind == "vec" else t).width == 32 else (n,)
            return self._each(t, count, v[0])
        if op == "BitFieldUExtract" and self.r.const(a[1]) is not None and self.r.const(a[2]) is not None:
            mask = (1 << self.r.const(a[2])) - 1
            x = self.shift("SHR", v[0], self.r.const(a[1]))
            return tuple(self.alu("AND", w, mask >> 16 * k & M16) for k, w in enumerate(x))
        raise Unsupported(f"line {self.line}: {op} is not supported")

    def _ext(self, a, t, r):
        f, v = a[1], [self.val(x) for x in a[2:]]
        top = [x if isinstance(x, int) else FULL for x in r[2:]]
        pos = all(x <= (INT_MAX if t.kind == "int" and t.width == 32 else 0x7FFF) for x in top)
        lo = lambda s: lambda x, y: self.pick(self.lt(y, x, s, pos)[0], y, x)
        hi = lambda s: lambda x, y: self.pick(self.lt(x, y, s, pos)[0], y, x)
        two = {38: lo(False), 39: lo(True), 41: hi(False), 42: hi(True)}
        if f in two:
            return self._each(t, two[f], *v)
        if f in (44, 45):
            return self._each(t, lambda x, l, h: lo(f == 45)(hi(f == 45)(x, l), h), *v)
        if f == 5:
            return self._each(t, lambda x: self.neg_if(self.lt(x, tuple(0 for _ in x), True)[0], x), v[0])
        if f in (73, 75) and t.kind == "int" and t.width == 32:
            x, op = v[0], "CTZ" if f == 73 else "CLZ"
            def scan(w):
                if isinstance(w, V):
                    return self.e(op, w)
                return 16 if not w else (w & -w).bit_length() - 1 if f == 73 else 16 - w.bit_length()
            first, second = (x[0], x[1]) if f == 73 else (x[1], x[0])
            if f == 73:
                n1, n2 = scan(first), self.up(lambda: self.alu("ADD", scan(second), 16))
            else:
                n1, n2 = self.up(lambda: self.alu("SUB", 31, scan(first))), self.alu("SUB", 15, scan(second))
            n = self.sel(self.alu("SETNE", first, 0), n1, n2)
            none = self.eq(x, (0, 0))[0]
            return self.sel(none, M16, n), self.sel(none, M16, 0)
        raise Unsupported(f"line {self.line}: GLSL built-in {f} is not supported")

    def _builtin(self, var, t):
        part = None
        d = self.r.defs.get(var, (None,))[0]
        if d is not None and d.op == "AccessChain":
            var, part = d.args[0], self.r.const(d.args[1])
        name = BUILTINS.get(self.m.deco.get(var, {}).get(11, [0])[0])
        if name is None:
            return None
        if name in ("NumWorkgroups", "WorkgroupSize"):
            v = [(x & M16, x >> 16) for x in (self.groups if name[0] == "N" else self.m.local_size)]
        elif name == "LocalInvocationIndex":
            return self.e("SR", imm=18), self.up(lambda: self.e("SR", imm=19))
        else:
            v = []
            for k in range(3) if part is None else [part]:
                top, base = self.r.ids[name][k], SPECIAL[name] + 2 * k
                v.append((0, 0) if top == 0 else (self.e("SR", imm=base), 0 if top <= M16 else self.up(lambda: self.e("SR", imm=base + 1))))
            return v if part is None else v[0]
        return v if part is None else v[part]

    # ---- blocks ----
    def _generate(self):
        for b in self.flow.order:
            self.cur = self.code[b] = []
            self.labels.append(b)
            for i in self.flow.block[b].insts:
                if i.op == "Phi":
                    self.vals[i.id] = self._fresh(i.type, self.r.of(i.id))
        for b in self.flow.order:
            self.cur, self.known = self.code[b], {}
            for i in self.flow.block[b].insts:
                self.line, self.gid = i.line or self.line, i.id
                if i.op in ("Branch", "BranchConditional", "Switch", "Return", "Unreachable"):
                    self._end(i, b)
                else:
                    self._inst(i)

    def _fresh(self, t, top):
        if t.kind == "vec":
            return [self._fresh(t.elem, top[k] if isinstance(top, list) else None) for k in range(t.count)]
        if t.kind not in ("bool", "int"):
            raise Unsupported(f"line {self.line}: a {t.kind} cannot change inside a loop or branch")
        if t.kind == "bool" or t.width == 16:
            return (self.new(),)
        return self.new(), 0 if top is not None and top <= M16 else self.new()

    def _edge(self, b, to):
        return (b, to) if any(i.op == "Phi" for i in self.flow.block[to].insts) else to

    def _end(self, i, b):
        if i.op in ("Return", "Unreachable"):
            return self.e("RET", dst=0)
        if i.op == "BranchConditional":
            c, (yes, no) = self.val(i.args[0])[0], i.args[1:3]
            if isinstance(c, V):
                self.e("BNZ", c, dst=0, target=self._edge(b, yes))
                return self.e("BR", dst=0, target=self._edge(b, no))
            return self.e("BR", dst=0, target=self._edge(b, yes if c else no))
        if i.op == "Switch":
            s = self.val(i.args[0])
            for k, to in zip(i.args[2::2], i.args[3::2]):
                c = self.eq(s, (k & M16, k >> 16)[:len(s)])[0]
                self.e("BNZ", c, dst=0, target=self._edge(b, to))
            return self.e("BR", dst=0, target=self._edge(b, i.args[1]))
        self.e("BR", dst=0, target=self._edge(b, i.args[0]))

    def _phis(self):
        """Each edge into a block with phis gets its own block of parallel copies."""
        place = {}
        for b in self.flow.order:
            phis = [i for i in self.flow.block[b].insts if i.op == "Phi"]
            for p in self.flow.pred[b] if phis else []:
                self.cur, copies = [], []
                self.line = next((x.line for x in reversed(self.code[p]) if x.line), 0)
                for i in phis:
                    dst, src = self.vals[i.id], self.val(i.args[i.args.index(p, 1) - 1])
                    for x, y in zip(dst, src) if isinstance(dst, list) else [(dst, src)]:
                        for w, (d, s) in enumerate(zip(x, y)):
                            if isinstance(d, V) and not (isinstance(s, V) and s == d):
                                copies.append((d, s, w, i.id))
                while copies:
                    k = next((k for k, c in enumerate(copies) if not any(isinstance(o[1], V) and o[1] == c[0] for o in copies if o is not c)), None)
                    if k is None:  # a cycle: park one value
                        d = copies[0][0]
                        t = self.new()
                        self.cur.append(Ins("MOV", [t], [d], self.line))
                        copies = [(a, t if isinstance(s, V) and s == d else s, w, g) for a, s, w, g in copies]
                        continue
                    d, s, w, g = copies.pop(k)
                    self.cur.append(Ins("MOV", [d], [s], self.line, g, w))
                self.cur.append(Ins("BR", [], [], self.line, target=b))
                self.code[(p, b)] = self.cur
                place.setdefault(p, []).append((p, b))
        self.labels = [x for b in self.flow.order for x in [b] + place.get(b, [])]

    # ---- liveness, dead code, registers ----
    def _liveness(self):
        use, dfn, succ = {}, {}, {}
        for l in self.labels:
            u, d = set(), set()
            for i in self.code[l]:
                u |= {x for x in i.src if isinstance(x, V) and x not in d}
                d |= set(i.dst)
            use[l], dfn[l], succ[l] = u, d, [i.target for i in self.code[l] if i.target is not None]
        out, inn = {l: set() for l in self.labels}, {l: set(use[l]) for l in self.labels}
        changed = True
        while changed:
            changed = False
            for l in reversed(self.labels):
                o = set().union(*(inn[s] for s in succ[l])) if succ[l] else set()
                if o != out[l]:
                    out[l], changed = o, True
                    inn[l] = use[l] | (o - dfn[l])
        return inn, out

    def _dead_code(self):
        while True:
            _, out = self._liveness()
            removed = 0
            for l in self.labels:
                live, flag, keep = set(out[l]), False, []
                for i in reversed(self.code[l]):
                    sets = i.op in ("ADD", "SUB", "ADC", "SBB")
                    if i.op in PURE and not any(d in live for d in i.dst) and not (sets and flag):
                        removed += 1
                        continue
                    if sets:
                        flag = False
                    if i.op in ("ADC", "SBB", "GETB"):
                        flag = True
                    live -= set(i.dst)
                    live |= {x for x in i.src if isinstance(x, V)}
                    keep.append(i)
                self.code[l] = keep[::-1]
            if not removed:
                return

    def _depths(self):
        depth = {b: 0 for b in self.flow.order}
        for latch in self.flow.order:
            for head in self.flow.succ[latch]:
                if self.flow.dominates(head, latch):
                    body, todo = {head}, [latch]
                    while todo:
                        b = todo.pop()
                        if b not in body:
                            body.add(b)
                            todo += self.flow.pred[b]
                    for b in body:
                        depth[b] += 1
        return {l: min(depth[l[0]], depth[l[1]]) if isinstance(l, tuple) else depth[l] for l in self.labels}

    def _interference(self):
        _, out = self._liveness()
        adj = {}
        for l in self.labels:
            live = set(out[l])
            for i in reversed(self.code[l]):
                same = i.src[0] if i.op == "MOV" else None
                for d in i.dst:
                    near = adj.setdefault(d, set())
                    for x in live | set(i.dst):
                        if x != d and not (isinstance(same, V) and x == same):
                            near.add(x)
                            adj.setdefault(x, set()).add(d)
                live -= set(i.dst)
                for x in i.src:
                    if isinstance(x, V):
                        live.add(x)
                        adj.setdefault(x, set())
        return adj

    def _coalesce(self):
        """Give both sides of a copy the same register when their lifetimes allow it."""
        adj, parent = self._interference(), {}

        def find(x):
            while x in parent:
                x = parent[x]
            return x
        for l in sorted(self.labels, key=lambda l: -self.depth[l]):
            for i in self.code[l]:
                if i.op == "MOV" and isinstance(i.src[0], V):
                    d, s = find(i.dst[0]), find(i.src[0])
                    if d != s and s not in adj[d]:
                        for x in adj.pop(s):
                            adj[x].discard(s)
                            adj[x].add(d)
                            adj[d].add(x)
                        parent[s] = d
        for l in self.labels:
            for i in self.code[l]:
                i.src = [find(x) if isinstance(x, V) else x for x in i.src]
                i.dst = [find(d) for d in i.dst]
            self.code[l] = [i for i in self.code[l] if not (i.op == "MOV" and isinstance(i.src[0], V) and i.src[0] == i.dst[0])]

    def _allocate(self):
        """Graph colouring. Whatever does not fit goes to the stack."""
        self.depth = self._depths()
        self._coalesce()
        short, k = set(), self.machine.registers
        while True:
            adj, cost = self._interference(), {}
            for l in self.labels:
                for i in self.code[l]:
                    for x in [x for x in i.src if isinstance(x, V)] + i.dst:
                        cost[x] = cost.get(x, 0) + 10 ** self.depth[l]
            degree, left, order = {v: len(n) for v, n in adj.items()}, set(adj), []
            while left:
                v = min((x for x in left if degree[x] < k), default=None)
                if v is None:
                    v = min(left, key=lambda x: (x in short, cost[x] / degree[x], x))
                left.remove(v)
                order.append(v)
                for x in adj[v]:
                    degree[x] -= 1
            regs, spill = {}, []
            for v in reversed(order):
                used = {regs[x] for x in adj[v] if x in regs}
                c = next((c for c in range(k) if c not in used), None)
                if c is None:
                    spill.append(v)
                else:
                    regs[v] = c
            if not spill:
                return regs
            if all(v in short for v in spill):
                raise Unsupported("not enough registers")
            for v in spill:
                if v not in short:
                    self._spill(v, short)

    def _spill(self, v, short):
        slot = self.segments[0].words
        self.segments[0].words += 1
        self.spills += 1
        for l in self.labels:
            new = []
            for i in self.code[l]:
                if any(isinstance(x, V) and x == v for x in i.src):
                    t = self.new()
                    short.add(t)
                    new.append(Ins("LD", [t], [0, 0], i.line, imm=slot, spill=True))
                    i.src = [t if isinstance(x, V) and x == v else x for x in i.src]
                new.append(i)
                if v in i.dst:
                    t = self.new()
                    short.add(t)
                    i.dst = [t if d == v else d for d in i.dst]
                    new.append(Ins("ST", [], [0, 0, t], i.line, imm=slot, spill=True))
            self.code[l] = new

    def _layout(self, regs):
        for l in self.labels:
            for i in self.code[l]:
                i.src = [(True, regs[x]) if isinstance(x, V) else (False, x & M16) for x in i.src]
                i.dst = [regs[d] for d in i.dst]
            self.code[l] = [i for i in self.code[l] if not (i.op == "MOV" and i.src[0] == (True, i.dst[0]))]
        alias = {}
        for l in self.labels:  # an edge block whose copies all vanished is just a jump
            if len(self.code[l]) == 1 and self.code[l][0].op == "BR" and l != self.labels[0]:
                alias[l] = self.code[l][0].target
        def final(l):
            seen = set()
            while l in alias and l not in seen:
                seen.add(l)
                l = alias[l]
            return l
        for l in self.labels:
            for i in self.code[l]:
                if i.target is not None:
                    i.target = final(i.target)
        todo, order, placed = [self.labels[0]], [], set()
        while todo:
            l = todo.pop()
            while l is not None and l not in placed:
                placed.add(l)
                order.append(l)
                code = self.code[l]
                nxt = code[-1].target if code[-1].op == "BR" else None
                if nxt in placed and len(code) > 1 and code[-2].op == "BNZ" and code[-2].target not in placed:
                    code[-2].op, code[-2].target, nxt = "BZ", nxt, code[-2].target
                    code[-1].target = nxt
                todo += [i.target for i in code if i.target is not None and i.target not in placed]
                l = nxt
        out, start = [], {}
        for k, l in enumerate(order):
            start[l] = len(out)
            code = self.code[l]
            if code[-1].op == "BR" and k + 1 < len(order) and code[-1].target == order[k + 1]:
                code = code[:-1]
            out += code
        for i in out:
            if i.target is not None:
                i.target = start[i.target]
        return out
