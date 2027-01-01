"""Runs a kernel on a real GPU, on this machine or over ssh."""
from __future__ import annotations

import io
import json
import os
import pathlib
import statistics
import subprocess
import tarfile
import tempfile
from array import array
from dataclasses import dataclass

from .instrument import add_clock
from .kernel import HERE, Kernel, build

# Runs on the remote machine. ~/kernelscope/env.sh may set CPATH, LIBRARY_PATH and LD_LIBRARY_PATH for Vulkan.
REMOTE = r"""set -e
[ -f ~/kernelscope/env.sh ] && . ~/kernelscope/env.sh
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
tar xzf - -C "$d"
mkdir -p ~/.cache/kernelscope
bin=~/.cache/kernelscope/vkrun-$(sha256sum "$d/vkrun.cpp" | cut -c1-16)
[ -x "$bin" ] || { c++ -std=c++17 -O2 "$d/vkrun.cpp" -o "$bin.$$" -lvulkan; mv "$bin.$$" "$bin"; }
cd "$d"
for j in JOBS; do "$bin" $j DEVICE > $j/out.json; [ -f $j/keep ] || rm -f $j/out.[0-9]*; done
tar czf - */out.*
"""


@dataclass
class GpuRun:
    device: str
    ns: float  # median, leaving out the first eighth of the runs while the GPU speeds up
    all_ns: list
    timer: str  # "gpu" for timestamps, "host" if the driver has none
    clock: bool  # whether the GPU can time single lines
    buffers: dict


def run(spirv: bytes, buffers: dict, groups, repeat=40, device=0, host=None) -> GpuRun:
    return run_all([(spirv, buffers, groups, repeat, True)], device, host)[0]


def run_all(jobs, device=0, host=None) -> list:
    """Run several jobs (spirv, buffers, groups, repeat, whether to fetch the buffers) one after the other."""
    files = {}
    for n, (spirv, buffers, groups, repeat, keep) in enumerate(jobs):
        groups = tuple(groups) + (1,) * (3 - len(groups))
        job = [f"groups {groups[0]} {groups[1]} {groups[2]}", f"repeat {repeat}"]
        files[f"{n}/k.spv"] = spirv
        for b, v in buffers.items():
            job.append("push" if b == "push" else f"buffer {b}")
            files[f"{n}/push" if b == "push" else f"{n}/in.{b}"] = bytes(memoryview(v).cast("B"))
        files[f"{n}/job.txt"] = "\n".join(job).encode() + b"\n"
        if keep:
            files[f"{n}/keep"] = b""
    out = (_remote if host else _local)(files, len(jobs), device, host)
    runs = []
    for n, (_, buffers, _, _, keep) in enumerate(jobs):
        info, res = json.loads(out[f"{n}/out.json"]), {}
        for b, v in buffers.items() if keep else ():
            if b != "push":
                raw = out[f"{n}/out.{b}"]
                res[b] = array(v.typecode, raw) if isinstance(v, array) else raw
        ns = info["ns"][len(info["ns"]) // 8:]
        runs.append(GpuRun(info["device"], statistics.median(ns), ns, info["timer"], info["clock"], res))
    return runs


def _local(files, jobs, device, _):
    brew = pathlib.Path("/opt/homebrew")
    flags = [f"-I{brew}/include", f"-L{brew}/lib", f"-Wl,-rpath,{brew}/lib"] if (brew / "include/vulkan").exists() else []
    exe = build("vkrun.cpp", *flags, "-lvulkan")
    with tempfile.TemporaryDirectory() as d:
        for n, data in files.items():
            pathlib.Path(d, n).parent.mkdir(exist_ok=True)
            pathlib.Path(d, n).write_bytes(data)
        out = {}
        for j in range(jobs):
            p = subprocess.run([str(exe), f"{d}/{j}", str(device)], capture_output=True, text=True, timeout=300, env={**os.environ, "MVK_CONFIG_LOG_LEVEL": "1"})
            if p.returncode:
                raise RuntimeError(p.stderr.strip() or f"vkrun exited with {p.returncode}")
            out[f"{j}/out.json"] = p.stdout.encode()
            out |= {f"{j}/{f.name}": f.read_bytes() for f in pathlib.Path(d, str(j)).glob("out.*")}
        return out


def _remote(files, jobs, device, host):
    pack, sent = io.BytesIO(), {}
    with tarfile.open(fileobj=pack, mode="w:gz", compresslevel=1) as t:
        for n, data in {**files, "vkrun.cpp": (HERE / "vkrun.cpp").read_bytes()}.items():
            i = tarfile.TarInfo(n)
            if len(data) > 1000 and data in sent:  # the same input again: send a link
                i.type, i.linkname = tarfile.LNKTYPE, sent[data]
                t.addfile(i)
                continue
            i.size, sent[data] = len(data), n
            t.addfile(i, io.BytesIO(data))
    script = REMOTE.replace("DEVICE", str(int(device))).replace("JOBS", " ".join(map(str, range(jobs))))
    p = subprocess.run(["ssh", "-T", host, script], input=pack.getvalue(), capture_output=True, timeout=300)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace").strip())
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def line_ticks(kernel: Kernel, buffers: dict, groups, device=0, host=None):
    """{(line, waiting): clock ticks summed over all invocations}, and the run itself."""
    binding = max([b for b in buffers if b != "push"], default=-1) + 1
    spirv, lines = add_clock(kernel.spirv, binding)
    r = run(spirv, {**buffers, binding: array("I", bytes(8 * max(1, len(lines))))}, groups, 1, device, host)
    t = r.buffers.pop(binding)
    return {l: t[2 * k] | t[2 * k + 1] << 32 for k, l in enumerate(lines)}, r
