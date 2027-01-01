"""Reads the part of SPIR-V that integer compute kernels use."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

# opcode -> (name, has result type, has result id)
OPS = {
    1: ("Undef", 1, 1), 12: ("ExtInst", 1, 1), 54: ("Function", 1, 1), 55: ("FunctionParameter", 1, 1), 56: ("FunctionEnd", 0, 0),
    57: ("FunctionCall", 1, 1), 59: ("Variable", 1, 1), 61: ("Load", 1, 1), 62: ("Store", 0, 0), 65: ("AccessChain", 1, 1),
    66: ("AccessChain", 1, 1), 68: ("ArrayLength", 1, 1), 79: ("VectorShuffle", 1, 1), 80: ("CompositeConstruct", 1, 1),
    77: ("VectorExtractDynamic", 1, 1), 81: ("CompositeExtract", 1, 1), 82: ("CompositeInsert", 1, 1), 83: ("CopyObject", 1, 1),
    113: ("UConvert", 1, 1), 114: ("SConvert", 1, 1), 124: ("Bitcast", 1, 1), 126: ("SNegate", 1, 1), 128: ("IAdd", 1, 1),
    130: ("ISub", 1, 1), 132: ("IMul", 1, 1), 134: ("UDiv", 1, 1), 135: ("SDiv", 1, 1), 137: ("UMod", 1, 1), 138: ("SRem", 1, 1),
    139: ("SMod", 1, 1), 164: ("LogicalEqual", 1, 1), 165: ("LogicalNotEqual", 1, 1), 166: ("LogicalOr", 1, 1),
    167: ("LogicalAnd", 1, 1), 168: ("LogicalNot", 1, 1), 169: ("Select", 1, 1), 170: ("IEqual", 1, 1), 171: ("INotEqual", 1, 1),
    172: ("UGreaterThan", 1, 1), 173: ("SGreaterThan", 1, 1), 174: ("UGreaterThanEqual", 1, 1), 175: ("SGreaterThanEqual", 1, 1),
    176: ("ULessThan", 1, 1), 177: ("SLessThan", 1, 1), 178: ("ULessThanEqual", 1, 1), 179: ("SLessThanEqual", 1, 1),
    194: ("ShiftRightLogical", 1, 1), 195: ("ShiftRightArithmetic", 1, 1), 196: ("ShiftLeftLogical", 1, 1),
    197: ("BitwiseOr", 1, 1), 198: ("BitwiseXor", 1, 1), 199: ("BitwiseAnd", 1, 1), 200: ("Not", 1, 1),
    203: ("BitFieldUExtract", 1, 1), 205: ("BitCount", 1, 1), 224: ("ControlBarrier", 0, 0), 225: ("MemoryBarrier", 0, 0),
    227: ("AtomicLoad", 1, 1), 228: ("AtomicStore", 0, 0), 229: ("AtomicExchange", 1, 1), 230: ("AtomicCompareExchange", 1, 1),
    232: ("AtomicIIncrement", 1, 1), 233: ("AtomicIDecrement", 1, 1), 234: ("AtomicIAdd", 1, 1), 235: ("AtomicISub", 1, 1),
    236: ("AtomicSMin", 1, 1), 237: ("AtomicUMin", 1, 1), 238: ("AtomicSMax", 1, 1), 239: ("AtomicUMax", 1, 1),
    240: ("AtomicAnd", 1, 1), 241: ("AtomicOr", 1, 1), 242: ("AtomicXor", 1, 1), 245: ("Phi", 1, 1), 246: ("LoopMerge", 0, 0),
    247: ("SelectionMerge", 0, 0), 248: ("Label", 0, 1), 249: ("Branch", 0, 0), 250: ("BranchConditional", 0, 0),
    251: ("Switch", 0, 0), 253: ("Return", 0, 0), 255: ("Unreachable", 0, 0),
}
BUILTINS = {24: "NumWorkgroups", 25: "WorkgroupSize", 26: "WorkgroupId", 27: "LocalInvocationId", 28: "GlobalInvocationId", 29: "LocalInvocationIndex"}
STORAGE = {1: "Input", 2: "Uniform", 4: "Workgroup", 6: "Private", 7: "Function", 9: "PushConstant", 12: "StorageBuffer"}
FLOAT = "floating point is not supported: the paper rules out IEEE 754 units on this chip (II.B)"


class Unsupported(Exception):
    pass


@dataclass
class Type:
    kind: str  # void bool int float vec array struct ptr func
    width: int = 0
    signed: bool = False
    elem: "Type | None" = None
    count: int = 0  # 0 for runtime arrays
    members: list = field(default_factory=list)
    storage: str = ""
    id: int = 0


@dataclass
class Inst:
    op: str
    type: "Type | None"
    id: int
    args: list
    line: int


@dataclass
class Block:
    id: int
    insts: list


class Module:
    def __init__(self, data: bytes):
        words = struct.unpack(f"<{len(data) // 4}I", data)
        if words[0] != 0x07230203:
            raise Unsupported("not a little-endian SPIR-V module")
        self.types, self.consts, self.names, self.variables = {}, {}, {}, {}
        self.deco, self.member_deco, self.strings, self.inits = {}, {}, {}, {}
        self.local_size, self.source, self.ext_sets = (1, 1, 1), "", {}
        self.blocks: list[Block] = []
        line, i, entry, func, seen_entry = 0, 5, None, None, False
        while i < len(words):
            n, op = words[i] >> 16, words[i] & 0xFFFF
            a = list(words[i + 1: i + n])
            i += n
            if op == 8:
                line = a[1]
            elif op == 317:
                line = 0
            elif func is None and op != 54:
                self._global(op, a)
                if op == 15 and a[0] == 5:
                    entry = a[1]
            elif op == 54:
                func = a[1]
                seen_entry |= func == entry
            elif op == 56:
                func = -1
            elif func == entry:
                self._body(op, a, line)
        if not seen_entry:
            raise Unsupported("no compute entry point")

    @staticmethod
    def _string(a):
        return struct.pack(f"<{len(a)}I", *a).split(b"\0")[0].decode("utf-8", "replace")

    def _global(self, op, a):
        T = self.types
        if op == 5:
            self.names[a[0]] = self._string(a[1:])
        elif op == 7:
            self.strings[a[0]] = self._string(a[1:])
        elif op == 3 and len(a) > 3:
            self.source = self._string(a[3:])
        elif op == 2:
            self.source += self._string(a)
        elif op == 11:
            self.ext_sets[a[0]] = self._string(a[1:])
        elif op == 16 and a[1] == 17:
            self.local_size = tuple(a[2:5])
        elif op == 71:
            self.deco.setdefault(a[0], {})[a[1]] = a[2:] or [1]
        elif op == 72:
            self.member_deco.setdefault((a[0], a[1]), {})[a[2]] = a[3:] or [1]
        elif op == 19:
            T[a[0]] = Type("void", id=a[0])
        elif op == 20:
            T[a[0]] = Type("bool", id=a[0])
        elif op == 21:
            T[a[0]] = Type("int", a[1], bool(a[2]), id=a[0])
        elif op == 22:
            T[a[0]] = Type("float", a[1], id=a[0])
        elif op == 23:
            T[a[0]] = Type("vec", elem=T[a[1]], count=a[2], id=a[0])
        elif op == 28:
            T[a[0]] = Type("array", elem=T[a[1]], count=self.consts[a[2]][1], id=a[0])
        elif op == 29:
            T[a[0]] = Type("array", elem=T[a[1]], id=a[0])
        elif op == 30:
            T[a[0]] = Type("struct", members=[T[x] for x in a[1:]], id=a[0])
        elif op == 32:
            T[a[0]] = Type("ptr", elem=T[a[2]], storage=STORAGE.get(a[1], f"storage class {a[1]}"), id=a[0])
        elif op == 33:
            T[a[0]] = Type("func", id=a[0])
        elif op in (41, 48):
            self.consts[a[1]] = (T[a[0]], 1)
        elif op in (42, 49):
            self.consts[a[1]] = (T[a[0]], 0)
        elif op in (43, 50):
            self.consts[a[1]] = (T[a[0]], a[2] if len(a) == 3 else a[2] | a[3] << 32)
        elif op in (44, 51):
            self.consts[a[1]] = (T[a[0]], [self.consts[x] for x in a[2:]])
        elif op in (46, 1):
            self.consts[a[1]] = self._null(T[a[0]])
        elif op == 59:
            self.variables[a[1]] = T[a[0]]
            if len(a) > 3:
                self.inits[a[1]] = a[3]

    def _null(self, t):
        if t.kind in ("vec", "array"):
            return t, [self._null(t.elem)] * t.count
        if t.kind == "struct":
            return t, [self._null(m) for m in t.members]
        return t, 0

    def _body(self, op, a, line):
        if op not in OPS:
            t = self.types.get(a[0]) if a else None
            if t and "float" in (t.kind, t.elem.kind if t.elem else ""):
                raise Unsupported(f"line {line}: {FLOAT}")
            raise Unsupported(f"line {line}: SPIR-V opcode {op} is not supported")
        name, has_type, has_id = OPS[op]
        t = self.types[a.pop(0)] if has_type else None
        rid = a.pop(0) if has_id else 0
        if name == "Label":
            self.blocks.append(Block(rid, []))
        elif self.blocks:
            self.blocks[-1].insts.append(Inst(name, t, rid, a, line))

    # ---- memory layout, in 16-bit words ----
    def stride(self, t: Type) -> int:
        """Words between two elements of an array or vector type."""
        if t.kind == "vec":
            return self.size(t.elem)
        d = self.deco.get(t.id, {}).get(6)
        return d[0] // 2 if d else self.size(t.elem)

    def offset(self, t: Type, i: int) -> int:
        d = self.member_deco.get((t.id, i), {}).get(35)
        return d[0] // 2 if d else sum(self.size(m) for m in t.members[:i])

    def size(self, t: Type) -> int:
        if t.kind == "bool":
            return 1
        if t.kind == "int":
            if t.width not in (16, 32):
                raise Unsupported(f"{t.width}-bit integers are not supported")
            return t.width // 16
        if t.kind == "float":
            raise Unsupported(FLOAT)
        if t.kind in ("vec", "array"):
            return self.stride(t) * t.count
        if t.kind == "struct":
            return max((self.offset(t, i) + self.size(m) for i, m in enumerate(t.members)), default=0)
        raise Unsupported(f"no memory layout for {t.kind}")
