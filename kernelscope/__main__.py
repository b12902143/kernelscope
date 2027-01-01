"""python3 -m kernelscope examples/spmv.comp"""
import argparse
import pathlib
import runpy
import sys
from array import array

from . import gpu, report
from .kernel import Kernel
from .machine import Machine


def main():
    p = argparse.ArgumentParser(prog="kernelscope", description="Profile a GLSL compute shader line by line, on a GPU and on a simulated optical processor.")
    p.add_argument("shader", type=pathlib.Path)
    p.add_argument("--buffer", action="append", default=[], metavar="BINDING=COUNT", help="a zero-filled buffer of COUNT 32-bit words")
    p.add_argument("--groups", type=int, nargs="+", default=[1], help="workgroups to dispatch")
    p.add_argument("--threads", type=int, default=Machine.threads, help="threads on the simulated processor (paper: 40, up to 1000)")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--device", type=int, default=0, help="which Vulkan device")
    p.add_argument("--host", help="run the GPU part on this machine over ssh")
    p.add_argument("--listing", action="store_true", help="print the machine code")
    p.add_argument("-o", "--output", type=pathlib.Path, help="where to write the HTML report")
    a = p.parse_args()

    data = a.shader.with_suffix(".py")
    if a.buffer or not data.exists():
        buffers, groups, check = {int(b.split("=")[0]): array("I", bytes(4 * int(b.split("=")[1]))) for b in a.buffer}, a.groups, None
    else:  # NAME.py next to NAME.comp supplies inputs and the expected answer
        buffers, groups, check = runpy.run_path(str(data))["data"]()
    k = Kernel(a.shader)
    r = k.simulate(buffers, groups, Machine(threads=a.threads))
    if a.listing:
        print(r.listing())
    g = ticks = None
    if not a.no_gpu:
        g = gpu.run(k.spirv, buffers, groups, device=a.device, host=a.host)
        if g.buffers != r.buffers:
            sys.exit("the GPU and the simulated processor disagree; this is a bug")
        if g.clock:
            ticks, _ = gpu.line_ticks(k, buffers, groups, a.device, a.host)
    if check and not check(r.buffers):
        sys.exit("the answer is wrong")
    print(f"{k.name}: {r.invocations:,} invocations" + (", answer checked" if check else ""))
    print(f"  simulated processor  {report.duration(r.ns):>9}  ({r.cycles:,} cycles, one core, {r.machine.threads} threads)")
    if g:
        print(f"  {g.device:<19}  {report.duration(g.ns):>9}")
    for l in r.hottest():
        print(f"  {l.total / r.thread_cycles:6.1%}  line {l.number:<3} {l.text.strip()}")
    out = a.output or pathlib.Path(f"{a.shader.stem}.html")
    out.write_text(report.html(k.name, r, g, ticks))
    print(f"report: {out}")


main()
