"""Adds per-line timing to a SPIR-V compute shader with VK_KHR_shader_clock.

Every time the source line changes, the shader reads the clock and adds the elapsed ticks to a counter for
the line it just left. At the end each invocation adds its counters to an extra storage buffer.

GPU threads run in lockstep groups. A thread that leaves a loop or a branch early waits for the others where
the paths meet again; that time is counted separately, on the line of the loop or branch.
"""
from __future__ import annotations

import struct

from .spirv import OPS, Unsupported

UINT, STORAGE_BUFFER, FUNCTION = (21, [32, 0]), 12, 7
TERMINATORS = {"Branch", "BranchConditional", "Switch", "Return", "Unreachable"}


def add_clock(spirv: bytes, binding: int):
    """Returns (new SPIR-V, list of (line, waiting)). The buffer holds a 64-bit tick count per entry."""
    words = list(struct.unpack(f"<{len(spirv) // 4}I", spirv))
    ins, i = [], 5
    while i < len(words):
        n = words[i] >> 16
        ins.append((words[i] & 0xFFFF, words[i + 1: i + n]))
        i += n
    bound = words[3]

    def new():
        nonlocal bound
        bound += 1
        return bound - 1

    functions = [k for k, (op, _) in enumerate(ins) if op == 54]
    if len(functions) != 1:
        raise Unsupported("line timing needs a shader with every function inlined")
    head, body = ins[: functions[0]], ins[functions[0]:]
    extra, deco = [], []

    def shared(op, args):  # scalar, vector and pointer types may exist only once
        for o, a in head + extra:
            if o == op and a[1:] == args:
                return a[0]
        extra.append((op, [new()] + args))
        return extra[-1][1][0]

    uint = shared(*UINT)
    uvec2, boolean = shared(23, [uint, 2]), shared(20, [])

    def const(v):
        extra.append((43, [uint, new(), v]))
        return extra[-1][1][1]

    zero, one = const(0), const(1)
    array, block = new(), new()
    extra += [(29, [array, uint]), (30, [block, array])]
    deco += [(71, [array, 6, 4]), (71, [block, 2]), (72, [block, 0, 35, 0])]
    var = new()
    extra.append((59, [shared(32, [STORAGE_BUFFER, block]), var, STORAGE_BUFFER]))
    deco += [(71, [var, 34, 0]), (71, [var, 33, binding])]
    cell, local = shared(32, [STORAGE_BUFFER, uint]), shared(32, [FUNCTION, uint])
    subgroup = const(3)
    last, counters, out = new(), {}, []

    def tick():
        c, t = new(), new()
        out.extend([(5056, [uvec2, c, subgroup]), (81, [uint, t, c, 0])])
        return t

    def charge(line, waiting=False):
        """Give the time since the last reading to `line`."""
        v = counters.setdefault((line, waiting), new())
        now, before, spent, old, total = tick(), new(), new(), new(), new()
        out.extend([(61, [uint, before, last]), (130, [uint, spent, now, before]), (61, [uint, old, v]), (128, [uint, total, old, spent]),
                    (62, [v, total]), (62, [last, now])])

    line, open_line, entry, entry_at, meets, meet = 0, 0, True, 0, {}, 0
    for op, a in body:
        if op == 8:
            line = a[1]
        elif op in (246, 247):  # the line of a loop or branch whose paths meet in block a[0]
            meets[a[0]] = line
    for op, a in body:
        name = OPS.get(op, ("",))[0]
        if op == 8:
            line = a[1]
        if op in (8, 317):
            out.append((op, a))
            continue
        if name in ("Function", "FunctionParameter", "FunctionEnd", "Phi", "Variable"):
            out.append((op, a))
            continue
        if name == "Label":
            out.append((op, a))
            if entry:
                entry_at = len(out)
            open_line, meet = 0, meets.get(a[0], 0)
            continue
        if entry:
            out.append((62, [last, tick()]))
            entry = False
        if meet:
            charge(meet, True)
            meet = 0
        if name in TERMINATORS or name in ("LoopMerge", "SelectionMerge"):
            if open_line:
                charge(open_line)
                open_line = 0
            if name == "Return":
                out.append(None)
        else:
            if open_line and line != open_line:
                charge(open_line)
            open_line = line
        out.append((op, a))

    lines = sorted(counters)
    # every invocation adds its counters to the buffer: 64-bit sums from two 32-bit atomics
    ends = [k for k, x in enumerate(out) if x is None]
    for at in reversed(ends):
        tail = []
        for k, l in enumerate(lines):
            lo, hi, v, old, free, full, carry, x = (new() for _ in range(8))
            tail += [(61, [uint, v, counters[l]]), (65, [cell, lo, var, zero, const(2 * k)]), (65, [cell, hi, var, zero, const(2 * k + 1)]),
                     (234, [uint, old, lo, one, zero, v]), (200, [uint, free, v]), (172, [boolean, full, old, free]),
                     (169, [uint, carry, full, one, zero]), (234, [uint, x, hi, one, zero, carry])]
        out[at: at + 1] = tail
    out[entry_at:entry_at] = [(59, [local, v, FUNCTION, zero]) for v in [last] + [counters[l] for l in lines]]

    caps = max(k for k, (op, _) in enumerate(head) if op == 17) + 1
    first_type = next(k for k, (op, _) in enumerate(head) if 19 <= op <= 33 or 41 <= op <= 52 or op == 59)
    while head[first_type - 1][0] in (8, 317):
        first_type -= 1
    name = b"SPV_KHR_shader_clock\0"
    name += b"\0" * (-len(name) % 4)
    extension = (10, list(struct.unpack(f"<{len(name) // 4}I", name)))
    module = head[:caps] + [(17, [5055]), extension] + head[caps:first_type] + deco + head[first_type:] + extra + out
    words = words[:3] + [bound, 0]
    for op, a in module:
        words += [(len(a) + 1) << 16 | op] + list(a)
    return struct.pack(f"<{len(words)}I", *words), lines
