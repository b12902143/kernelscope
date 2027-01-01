"""Keeps an optimisation honest: an edit stays only if every answer is unchanged and it is really faster.

"Unchanged" is tested on several inputs and then put to prove.py, which either proves it for all inputs,
finds an input where the answers differ, or says that it cannot tell.

Whoever writes the edits, a person or an AI, never gets to skip a check. mcp.py offers this to AI agents.
"""
from __future__ import annotations

import difflib
import json
import pathlib
import re
import runpy
import statistics
from array import array
from concurrent.futures import ThreadPoolExecutor

from . import gpu, report
from .kernel import Kernel
from .machine import Machine
from .prove import NEVER, Verdict, compare, with_assumptions
from .spirv import Unsupported

SEEDS = (1, 2, 3)  # inputs; the time on the processor is the sum over all of them
GAIN = {"processor": 1.005, "gpu": 1.03}  # the simulation is exact, GPU timings are noisy


def narrow(buffers, bindings):
    """Store 32-bit values as 16-bit ones, if they all fit."""
    out = dict(buffers)
    for b in bindings:
        if not isinstance(buffers.get(b), array) or buffers[b].typecode not in "IL":
            raise ValueError(f"binding {b} is not a buffer of 32-bit unsigned values")
        if max(buffers[b], default=0) > 0xFFFF:
            raise ValueError(f"binding {b} holds values above 65,535")
        out[b] = array("H", buffers[b])
    return out


class Session:
    def __init__(self, shader, folder=None, target="processor", use_gpu=True, host=None, device=0, machine=Machine(), seconds=30):
        self.seconds = seconds  # for one proof
        self.shader, self.target, self.host, self.device, self.machine = pathlib.Path(shader), target, host, device, machine
        if target not in GAIN:
            raise ValueError("target is 'processor' or 'gpu'")
        data = self.shader.with_suffix(".py")
        if not data.exists():
            raise ValueError(f"{data.name} is missing. It has to provide data(seed), which returns (buffers, workgroups, check).")
        load = runpy.run_path(str(data))["data"]
        self.inputs = [load(s) for s in SEEDS]
        self.folder = pathlib.Path(folder) if folder else None
        self.original = Kernel(self.shader)
        self.steps, self.best, self.best_narrow = [], self.original, ()
        runs = self._simulate(self.original, (), 10**9)
        for r, (_, _, check) in zip(runs, self.inputs):
            if check and not check(r.buffers):
                raise ValueError("the original shader already gives a wrong answer")
        self.want = [r.buffers for r in runs]
        self.writers = runs[0].writers
        self.rounds = [n for r in runs for n in r.rounds]
        self.limit = 4 * max(r.cycles for r in runs)
        self.profile_run = runs[0]
        self.gpu_name = None
        if use_gpu:
            g = self._gpu(self.original, (), 40)
            self.gpu_name, self.gpu_clock = g.device, g.clock
            self._same(0, g.buffers, (), "on the GPU ")
        self._record("the original", self.original, (), "start", "", sum(r.ns for r in runs), g.ns if use_gpu else None)

    # ---- running ----
    def _simulate(self, kernel, small, limit):
        with ThreadPoolExecutor(len(SEEDS)) as ex:
            return list(ex.map(lambda i: kernel.simulate(narrow(i[0], small), i[1], self.machine, limit), self.inputs))

    def _gpu(self, kernel, small, repeat):
        b, groups, _ = self.inputs[0]
        return gpu.run(kernel.spirv, narrow(b, small), groups, repeat, self.device, self.host)

    def _race(self, kernel, small):
        """Time the candidate and the current best in turns, so that a busy or throttled GPU hurts both."""
        b, groups, _ = self.inputs[0]
        new, old = (kernel.spirv, narrow(b, small), groups, 30), (self.best.spirv, narrow(b, self.best_narrow), groups, 30)
        runs = gpu.run_all([(*new, True), (*old, False)] + [(*new, False), (*old, False)] * 2, self.device, self.host)
        return runs[0], statistics.median(r.ns for r in runs[::2]), statistics.median(r.ns for r in runs[1::2])

    def _same(self, k, out, small, where=""):
        written = {s.binding for s in self.profile_run.program.segments if s.kind == "buffer" and s.written}
        for b in written:
            want, got = self.want[k][b], out[b]
            if got != want:
                at = next(i for i, (x, y) in enumerate(zip(want, got)) if x != y)
                n = sum(x != y for x, y in zip(want, got))
                raise AssertionError(f"wrong answer {where}for input {SEEDS[k]}: {n:,} of {len(want):,} values in binding {b} differ; "
                                     f"the first is element {at}, expected {want[at]}, got {got[at]}")

    def _judge(self, kernel, small, k, r):
        """A wrong answer is the edit's fault only if the GPU gets the same wrong answer."""
        try:
            self._same(k, r.buffers, small)
        except AssertionError as e:
            if self.gpu_name:
                b, groups, _ = self.inputs[k]
                g = gpu.run(kernel.spirv, narrow(b, small), groups, 1, self.device, self.host)
                if any(g.buffers[k] != v for k, v in r.buffers.items()):
                    raise AssertionError(f"kernelscope contradicts itself, please report this: the {self.gpu_name} disagrees with the simulated processor, which says: {e}")
            raise

    def _interface(self, kernel):
        def shape(k):
            return k.module.local_size, {k.module.deco[i][33][0] for i, t in k.module.variables.items() if t.storage in ("StorageBuffer", "Uniform")}
        (size, have), (new_size, new) = shape(self.original), shape(kernel)
        if size != new_size:
            raise AssertionError(f"local_size has to stay {size}")
        if new - have:
            raise AssertionError(f"binding {min(new - have)} does not exist")

    # ---- the one way to change the best version ----
    def try_edit(self, source: str, why: str, small=(), assume=""):
        small = tuple(sorted(set(small)))
        kernel = ns = gpu_ns = None
        try:
            kernel = Kernel(source if source.endswith("\n") else source + "\n")
            kernel.name = self.shader.name
            self._interface(kernel)
            runs = self._simulate(kernel, small, self.limit)
            ns = sum(r.ns for r in runs)
            for k, r in enumerate(runs):
                self._judge(kernel, small, k, r)
        except (ValueError, Unsupported, RuntimeError, AssertionError) as e:
            return self._record(why, kernel or source, small, "rejected", str(e), None, None)
        best, old_gpu = self.current(), None
        if self.gpu_name and (self.target == "gpu" or ns * GAIN["processor"] <= best["processor_ns"]):
            g, gpu_ns, old_gpu = self._race(kernel, small)
            try:
                self._same(0, g.buffers, small, "on the GPU ")
            except AssertionError as e:
                return self._record(why, kernel, small, "rejected", str(e), None, None)
        new, old = (ns, best["processor_ns"]) if self.target == "processor" else (gpu_ns, old_gpu)
        if new * GAIN[self.target] > old:
            return self._record(why, kernel, small, "rejected", f"right answer, but {'slower' if new > old else 'no faster'}: {report.duration(new)} against {report.duration(old)}", ns, gpu_ns)
        try:
            self._holds(assume)
            b, groups, _ = self.inputs[0]
            v = Verdict("undecided", "the work is divided among the invocations in another way") if runs[0].writers != self.writers else compare(self.original, kernel, b, groups, narrow(b, small), small, assume=assume, machine=self.machine, seconds=self.seconds)
        except (ValueError, AssertionError) as e:
            return self._record(why, kernel, small, "rejected", f"the assumption: {e}", ns, gpu_ns)
        if v.kind == "different":
            return self._record(why, kernel, small, "rejected", f"passes the tests, but {v.text}{self._replay(kernel, small, v.inputs)}", ns, gpu_ns)
        self.best, self.best_narrow, self.profile_run = kernel, small, runs[0]
        proof = f"tested on {len(SEEDS)} inputs, no proof: {v.text}"
        if v.kind == "equal":
            covered = 1 if v.rounds is None else sum(n <= v.rounds for n in self.rounds) / len(self.rounds)
            if covered:
                proof = f"proved: {v.text}" + (f", which covers {covered:.0%} of the invocations in the tests" if covered < 1 else "")
            else:
                proof = f"tested on {len(SEEDS)} inputs, no proof: the loops run for more rounds than the prover can follow"
        return self._record(why, kernel, small, "kept", f"{old / new:.2f} times as fast as before; {proof}", ns, gpu_ns, assume)

    def _replay(self, kernel, small, words):
        """Run both versions on the input the prover came up with."""
        buffers, groups, _ = self.inputs[0]
        b = {}
        for k, v in narrow(buffers, small).items():
            b[k] = array("H", bytes(v)) if k not in self.writers else b"\x5a" * len(memoryview(v).cast("B"))  # shows words that are not written
            for at, value in (words or {}).get(str(k), {}).items():
                b[k][at] = value
        wide = {k: array("I", v) if k in small else v for k, v in b.items()}
        try:
            one, two = (x.simulate(y, groups, self.machine, self.limit).buffers for x, y in ((self.original, wide), (kernel, b)))
        except RuntimeError:  # the rest of this input is zero, which may be nonsense for the other invocations
            return ""
        return " (confirmed by the simulator)" if one != two else ""

    def _holds(self, assume):
        """An assumption has to be true for every test input, otherwise it is not one."""
        source, used = with_assumptions(self.original.source, assume)
        if used:
            k = Kernel(source)
            for seed, (b, groups, _) in zip(SEEDS, self.inputs):
                if any(k.simulate({**b, NEVER: array("I", [0])}, groups, self.machine, 2 * self.limit).buffers[NEVER]):
                    raise AssertionError(f"it does not hold for input {seed}")

    def current(self):
        return next(s for s in reversed(self.steps) if s["verdict"] in ("start", "kept"))

    def _record(self, why, kernel, small, verdict, reason, ns, gpu_ns, assume=""):
        source = kernel.source if isinstance(kernel, Kernel) else kernel
        s = {"step": len(self.steps), "why": why, "verdict": verdict, "reason": reason, "processor_ns": ns, "gpu_ns": gpu_ns, "narrow": list(small)}
        if assume:
            s["assume"] = assume
        self.steps.append(s)
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{s['step']:02}.comp").write_text(source)
            (self.folder / "best.comp").write_text(self.best.source)
            log = {"shader": self.shader.name, "target": self.target, "gpu": self.gpu_name, "steps": self.steps}
            (self.folder / "steps.json").write_text(json.dumps(log, indent=1) + "\n")
            (self.folder / "report.html").write_text(report.history(log, self.diff()))
        return s

    def replay(self, folder):
        """Judge the recorded edits of an earlier run again, for example after the model of the processor has changed."""
        folder = pathlib.Path(folder)
        for s in json.loads((folder / "steps.json").read_text())["steps"][1:]:
            r = self.try_edit((folder / f"{s['step']:02}.comp").read_text(), s["why"], s["narrow"], s.get("assume", ""))
            print(f"{r['step']:2} {r['verdict']:8} {r['why']} ({r['reason'].splitlines()[0]})", flush=True)

    # ---- text for the agent ----
    def describe(self):
        b, groups, _ = self.inputs[0]
        m = self.machine
        size = ", ".join(f"binding {k}: {len(v):,} x {v.itemsize * 8} bit" + (f", largest value {max(v):,}" if v.typecode in 'IH' and max(v, default=0) else "") if k != "push" else f"push constants: {list(v)}"
                         for k, v in b.items())
        return (f"{self.shader.name}, optimised for the {self.target}. " + (f"The {self.gpu_name} is a real GPU and its times are measured. " if self.gpu_name else "") + f"Inputs of the first data set: {size}; {groups} workgroups.\n"
                f"Processor: every instruction takes one cycle of {m.cycle_ns:g} ns, memory reads included; {m.threads} independent threads; arithmetic, registers and memory words are "
                f"16 bits, so 32-bit work costs about double; {m.registers} registers per thread, more are spilled to memory; a division takes {m.div_cycles} cycles; "
                f"there are no vector instructions and threads never wait for each other.\n\n{self.best.source}")

    def profile(self, top=14):
        r, ticks = self.profile_run, None
        if self.gpu_name:
            b, groups, _ = self.inputs[0]
            if self.gpu_clock:
                ticks, _ = gpu.line_ticks(self.best, narrow(b, self.best_narrow), groups, self.device, self.host)
        chip = {l.number: l.total / r.thread_cycles for l in r.lines if l.total}
        work, wait = report.shares(ticks)
        now = self.current()
        out = [f"Best version: step {now['step']}, {report.duration(now['processor_ns'])} on the processor" + (f", {report.duration(now['gpu_ns'])} on the {self.gpu_name}" if now["gpu_ns"] else ""),
               f"{r.instructions / r.invocations:,.0f} instructions per invocation, {len(r.program.code)} machine instructions, {r.program.spills} values spilled", "",
               "line  processor  instructions  " + ("GPU work  GPU wait  " if ticks else "") + "source"]
        lines = sorted((l for l in r.lines if l.total or l.number in work), key=lambda l: -(chip.get(l.number, 0) if self.target == "processor" else work.get(l.number, 0) + wait.get(l.number, 0)))
        for l in lines[:top]:
            g = f"{work.get(l.number, 0):8.1%}  {wait.get(l.number, 0):8.1%}  " if ticks else ""
            out.append(f"{l.number:4}  {chip.get(l.number, 0):9.1%}  {l.instructions:12}  {g}{l.text.strip()}")
        on_gpu = {n: work.get(n, 0) + wait.get(n, 0) for n in set(work) | set(wait)}
        return "\n".join(out + [""] + ["- " + re.sub("<[^>]*>", "", n) for n in report.notes(r, on_gpu, chip, wait)])

    def machine_code(self, line):
        rows = [l for l in self.profile_run.listing().splitlines() if f"line {line:<4}" in l]
        return "\n".join(rows[:120]) or f"line {line} produces no machine instructions"

    def history(self):
        out = []
        for s in self.steps:
            t = ", ".join(f"{report.duration(s[k])} {n}" for k, n in (("processor_ns", "processor"), ("gpu_ns", "GPU")) if s[k])
            out.append(f"{s['step']:2} {s['verdict']:8} {s['why']}" + (f" [{t}]" if t else "") + (f" ({s['reason']})" if s["reason"] else ""))
        return "\n".join(out)

    def diff(self):
        return "".join(difflib.unified_diff(self.original.source.splitlines(True), self.best.source.splitlines(True), "original", "best"))


def main():
    import argparse
    p = argparse.ArgumentParser(prog="kernelscope.optimize", description="Judge the edits of a recorded run again.")
    p.add_argument("shader")
    p.add_argument("run", help="folder with steps.json and the numbered shaders")
    p.add_argument("out", help="folder for the new verdicts")
    p.add_argument("--target", default="processor", choices=list(GAIN))
    p.add_argument("--host")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--seconds", type=float, default=30, help="time for one proof")
    a = p.parse_args()
    Session(a.shader, a.out, a.target, not a.no_gpu, a.host, a.device, seconds=a.seconds).replay(a.run)


if __name__ == "__main__":
    main()
