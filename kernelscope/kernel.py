"""The Python interface: compile a kernel, run it on the simulated processor, read a line-by-line profile."""
from __future__ import annotations

import ctypes as C
import functools
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass, field

from .compiler import OPCODE, Compiler, Program
from .machine import Machine
from .spirv import Module

HERE = pathlib.Path(__file__).parent
CACHE = pathlib.Path(os.environ.get("KERNELSCOPE_CACHE") or pathlib.Path.home() / ".cache/kernelscope")
KIND = {"stack": 0, "buffer": 1, "push": 1, "shared": 2}


def tool(name):
    path = os.environ.get(name.upper().replace("-", "_")) or shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} was not found. Install glslang and spirv-tools.")
    return path


def build(source: str, *flags) -> pathlib.Path:
    """Compile a C++ file next to this one, once per version of the file."""
    src = HERE / source
    key = hashlib.sha256(src.read_bytes() + " ".join(flags).encode() + sys.platform.encode()).hexdigest()[:16]
    out = CACHE / f"{src.stem}-{key}"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(f".{os.getpid()}")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(src), "-o", str(part), *flags], check=True)
        part.rename(out)
    return out


def compile_glsl(text: str, optimize=True) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        src, raw, opt = (os.path.join(d, n) for n in ("k.comp", "raw.spv", "opt.spv"))
        pathlib.Path(src).write_text(text)
        p = subprocess.run([tool("glslangValidator"), "-g", "--target-env", "vulkan1.1", src, "-o", raw], capture_output=True, text=True)
        if p.returncode:
            text = p.stdout + p.stderr
            raise ValueError("\n".join(l.replace(src, "shader") for l in text.splitlines() if "ERROR: " in l) or text)
        if not optimize:
            return pathlib.Path(raw).read_bytes()
        subprocess.run([tool("spirv-opt"), "-O", raw, "-o", opt], check=True)
        return pathlib.Path(opt).read_bytes()


class _Ins(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("op", "sub", "seg", "imm", "target", "wide")] + [("dst", C.c_int32 * 2), ("src", C.c_int32 * 6), ("is_reg", C.c_int32)]


class _Config(C.Structure):
    _fields_ = [("groups", C.c_uint32 * 3), ("local", C.c_uint32 * 3)] + [(n, C.c_int32) for n in ("threads", "write_cycles", "div_cycles", "registers", "barriers")] + [("max_cycles", C.c_uint64)]


class _Totals(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("cycles", "instructions", "writes", "rewrites", "invocations", "bucket_cycles")]


@functools.cache
def _sim():
    return C.CDLL(str(build("sim.cpp", "-shared", "-fPIC")))


CLASS = {"LD": "read", "ST": "write", "ATOM": "write", "BR": "branch", "BNZ": "branch", "BZ": "branch", "RET": "branch", "BAR": "sync"}


@dataclass
class Line:
    number: int
    text: str
    cycles: int = 0  # thread-cycles spent executing
    wait: int = 0  # thread-cycles spent waiting for a written word or a barrier
    instructions: int = 0  # machine instructions this line compiled to
    upper_half: int = 0  # cycles on upper halves that were zero for the whole run
    by_class: dict = field(default_factory=dict)

    @property
    def total(self):
        return self.cycles + self.wait


@dataclass
class Result:
    buffers: dict
    cycles: int
    ns: float
    instructions: int
    invocations: int
    writes: int
    rewrites: int
    lines: list
    timeline: list  # mean resident threads per slice of time
    cost: array  # cycles each invocation took, x first
    rounds: array  # the most rounds any loop of that invocation ran
    writers: dict  # binding -> for every 16-bit word, the number of the invocation that wrote it last, from 1
    machine: Machine
    program: Program

    @property
    def thread_cycles(self):
        return sum(l.total for l in self.lines)

    def hottest(self, n=5):
        return sorted((l for l in self.lines if l.total), key=lambda l: -l.total)[:n]

    def listing(self):
        """Machine code as text, for reading."""
        out = []
        for k, i in enumerate(self.program.code):
            ops = [f"r{v}" if reg else str(v) for reg, v in i.src]
            if i.op in ("LD", "ST", "ATOM"):
                ops = [f"{self.program.segments[i.seg].name}[{'+'.join([o for o in reversed(ops[:2]) if o != '0'] + [str(i.imm)])}]"] + ops[2:]
            out.append(f"{k:4}  line {i.line:<4} {i.op:7}{', '.join([f'r{d}' for d in i.dst] + ops)}{f' -> {i.target}' if i.target is not None else ''}")
        return "\n".join(out)


class Kernel:
    def __init__(self, source, spirv: bytes | None = None):
        """source: a path to a GLSL compute shader, or the GLSL text itself."""
        path = pathlib.Path(source) if "\n" not in str(source) else None
        self.name = path.name if path else "kernel"
        self.source = path.read_text() if path else source
        self.spirv = spirv or compile_glsl(self.source)
        self.module = Module(self.spirv)

    def compile(self, buffers: dict, groups=(1, 1, 1), machine=Machine()) -> Program:
        sizes = {k: len(memoryview(v).cast("B")) for k, v in buffers.items()}
        return Compiler(self.module, sizes, tuple(groups) + (1,) * (3 - len(groups)), machine).program

    def simulate(self, buffers: dict, groups=(1, 1, 1), machine=Machine(), max_cycles=10**9) -> Result:
        """buffers: binding -> array.array or bytes. They are copied, never changed."""
        groups = tuple(groups) + (1,) * (3 - len(groups))
        prog = self.compile(buffers, groups, machine)
        local = prog.local_size[0] * prog.local_size[1] * prog.local_size[2]
        if prog.barriers and local > machine.threads:
            raise ValueError(f"a workgroup of {local} with barriers does not fit in {machine.threads} threads")
        code = (_Ins * len(prog.code))()
        for c, i in zip(code, prog.code):
            c.op, c.sub, c.seg, c.imm, c.wide = OPCODE[i.op], i.sub, i.seg, i.imm, i.wide
            c.target = -1 if i.target is None else i.target
            c.dst[:] = (i.dst + [-1, -1])[:2]
            c.src[:] = ([v for _, v in i.src] + [0] * 6)[:6]
            c.is_reg = sum(1 << k for k, (reg, _) in enumerate(i.src) if reg)
        segs, n = prog.segments, len(prog.segments)
        data = {}
        mem = (C.POINTER(C.c_uint16) * n)()
        for k, s in enumerate(segs):
            if s.kind in ("buffer", "push"):
                raw = bytes(memoryview(buffers[s.binding if s.kind == "buffer" else "push"]).cast("B"))
                data[k] = (C.c_uint16 * max(1, len(raw) // 2)).from_buffer_copy(raw.ljust(2, b"\0"))
                mem[k] = C.cast(data[k], C.POINTER(C.c_uint16))
        owner = {k: (C.c_uint32 * max(1, s.words))() for k, s in enumerate(segs) if s.kind == "buffer" and s.written}
        owners = (C.POINTER(C.c_uint32) * n)(*(C.cast(owner[k], C.POINTER(C.c_uint32)) if k in owner else None for k in range(n)))
        cfg = _Config((C.c_uint32 * 3)(*groups), (C.c_uint32 * 3)(*prog.local_size), machine.threads, machine.write_cycles, machine.div_cycles,
                      machine.registers, prog.barriers, max_cycles)
        m = len(code)
        count, busy, wait, probe = (C.c_uint64 * m)(), (C.c_uint64 * m)(), (C.c_uint64 * m)(), (C.c_uint32 * m)()
        timeline, totals, err = (C.c_double * 240)(), _Totals(), C.create_string_buffer(256)
        cost, rounds = ((C.c_uint32 * (local * groups[0] * groups[1] * groups[2]))() for _ in range(2))
        rc = _sim().ks_run(code, m, n, mem, (C.c_uint64 * n)(*(s.words for s in segs)), (C.c_int32 * n)(*(KIND[s.kind] for s in segs)),
                           (C.c_int32 * n)(*(s.written for s in segs)), C.byref(cfg), count, busy, wait, probe, timeline, cost, rounds, owners, C.byref(totals), err)
        if rc:
            raise RuntimeError(err.value.decode())
        out = {}
        for k, s in enumerate(segs):
            if s.kind == "buffer":
                src = buffers[s.binding]
                raw = bytes(data[k])[: len(memoryview(src).cast("B"))]
                out[s.binding] = array(src.typecode, raw) if isinstance(src, array) else raw
        slices = -(-totals.cycles // totals.bucket_cycles)
        size = [totals.bucket_cycles] * (slices - 1) + [totals.cycles - totals.bucket_cycles * (slices - 1)]
        return Result(out, totals.cycles, totals.cycles * machine.cycle_ns, totals.instructions, totals.invocations, totals.writes, totals.rewrites,
                      self._lines(prog, count, busy, wait, probe), [t / z for t, z in zip(timeline, size)], array("I", bytes(cost)), array("I", bytes(rounds)), {segs[k].binding: bytes(v) for k, v in owner.items()}, machine, prog)

    def _lines(self, prog, count, busy, wait, probe):
        lines = [Line(k + 1, t) for k, t in enumerate(self.source.splitlines())]
        groups = {}
        for k, i in enumerate(prog.code):
            l = lines[max(0, min(i.line, len(lines)) - 1)]
            l.cycles += busy[k]
            l.wait += wait[k]
            l.instructions += 1
            c = "spill" if i.spill else CLASS.get(i.op, "compute")
            l.by_class[c] = l.by_class.get(c, 0) + busy[k]
            if i.wide:
                groups.setdefault((i.group, l.number), []).append(k)
        for (_, number), ks in groups.items():
            if not any(probe[k] for k in ks):
                lines[number - 1].upper_half += sum(busy[k] for k in ks)
        return lines
