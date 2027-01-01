"""One self-contained HTML page: every source line with its cost on the GPU and on the simulated processor."""
from __future__ import annotations

import json
from html import escape

from .kernel import Result
from .machine import PAPER

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--axis:#c2c2c2;--gpu:#257de0;--chip:#f47230;--hover:#f2f2f2}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--axis:#474747;--gpu:#338ced;--chip:#e76624;--hover:#232323}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:0 0 4px}p{margin:0 0 12px}.soft{color:var(--soft)}
section{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:20px;margin-top:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin-top:20px}.tiles section{margin:0;padding:16px 20px}.tiles b{display:block;font-size:26px;font-weight:600;line-height:1.3}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin:8px 0 12px;color:var(--soft);font-size:13px}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}th{font-weight:500;color:var(--soft);font-size:13px;text-align:left;padding:4px 8px;border-bottom:1px solid var(--axis);white-space:nowrap}
.src td{padding:1px 8px;height:25px;white-space:pre}.src .c{width:100%}.src tr:hover td,.src tr:focus td{background:var(--hover)}.src tr:focus{outline:none}.src .n{color:var(--soft);text-align:right;font-variant-numeric:tabular-nums}
code,.src td.c{font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}.bar{display:inline-flex;gap:2px;width:150px;height:12px;vertical-align:-1px}.bar i{height:12px}.bar i:last-child{border-radius:0 4px 4px 0}
.gpu i{background:var(--gpu)}.chip i{background:var(--chip)}.w{opacity:.45}.v{display:inline-block;width:46px;text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
ul{margin:8px 0 0;padding-left:20px}li{margin:4px 0}.facts td{padding:5px 8px;border-bottom:1px solid var(--grid)}svg{display:block;width:100%;height:auto}svg text{fill:var(--soft);font-size:12px}
#tip{position:fixed;display:none;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:8px;padding:8px 12px;font-size:13px;max-width:340px;white-space:pre-line;box-shadow:0 4px 16px rgba(0,0,0,.18);z-index:9}
"""

JS = """
const tip=document.getElementById('tip');
function show(text,x,y){tip.textContent=text;tip.style.display='block';const r=tip.getBoundingClientRect();tip.style.left=Math.max(8,Math.min(x+14,innerWidth-r.width-8))+'px';tip.style.top=Math.max(8,y+r.height+20>innerHeight?y-r.height-12:y+16)+'px'}
const hide=()=>tip.style.display='none';
document.querySelectorAll('tr[data-tip]').forEach(t=>{t.onmousemove=e=>show(t.dataset.tip,e.clientX,e.clientY);t.onmouseleave=hide;t.onfocus=()=>{const r=t.getBoundingClientRect();show(t.dataset.tip,r.left+220,r.top+8)};t.onblur=hide});
const svg=document.querySelector('svg[data-threads]');
if(svg){const d=JSON.parse(svg.dataset.threads),hit=svg.querySelector('.hit'),line=svg.querySelector('.cross');
hit.onmousemove=e=>{const r=hit.getBoundingClientRect(),k=Math.min(d.v.length-1,Math.floor((e.clientX-r.left)/r.width*d.v.length)),x=d.x0+(k+.5)/d.v.length*d.w;
line.setAttribute('x1',x);line.setAttribute('x2',x);line.style.display='';show(d.v[k].toFixed(1)+' threads running\\n'+(k/d.v.length*d.us).toFixed(2)+' \\u00b5s after the start',e.clientX,e.clientY)};
hit.onmouseleave=()=>{line.style.display='none';hide()}}
"""

FIELDS = [
    ("cycle_ns", "Length of one cycle", "{} ns"), ("threads", "Threads sharing the pipeline", "{}"),
    ("write_cycles", "Cycles until a written word can be read", "{}"), ("registers", "16-bit registers per thread", "{}"),
    ("div_cycles", "Cycles for one division", "{}"),
]


def duration(ns):
    return f"{ns:.0f} ns" if ns < 1e3 else f"{ns / 1e3:.1f} µs" if ns < 1e6 else f"{ns / 1e6:.2f} ms"


def shares(ticks):
    """Share of GPU time per line, split into working and waiting for other threads."""
    work, wait, total = {}, {}, sum(ticks.values()) if ticks else 0
    for (n, waiting), t in (ticks or {}).items():
        d = wait if waiting else work
        d[n] = d.get(n, 0) + t / total
    return work, wait


def notes(r: Result, gpu_share: dict, chip_share: dict, waits: dict):
    """What stands out, worked out from the numbers."""
    out = []
    half = [l for l in sorted(r.lines, key=lambda l: -l.upper_half) if l.upper_half > 0.01 * r.thread_cycles]
    if half:
        where = ", ".join(str(l.number) for l in half[:4])
        out.append(f"{sum(l.upper_half for l in half) / r.thread_cycles:.0%} of the processor's time goes to upper halves of 32-bit values that stayed zero in this run, "
                   f"mostly on line{'s' if len(half) > 1 else ''} {where}. Where a value always fits in 16 bits, <code>uint16_t</code> removes that work.")
    for l in r.hottest(3):
        if l.wait > 0.25 * l.total:
            out.append(f"Line {l.number} waits for {l.wait / l.total:.0%} of its time, either for a word that was just written or at a barrier.")
    if gpu_share:
        gap = {n: gpu_share.get(n, 0) - chip_share.get(n, 0) for n in set(gpu_share) | set(chip_share)}
        a, b = max(gap, key=gap.get), min(gap, key=gap.get)
        for n, t in waits.items():
            if t > 0.1:
                out.append(f"On the GPU, {t:.0%} of the time is threads waiting at line {n} for the slowest one in their group. "
                           "The processor's threads are independent and never wait for that.")
        if gap[a] > 0.05:
            out.append(f"Line {a} weighs more on the GPU ({gpu_share.get(a, 0):.0%}) than on the processor ({chip_share.get(a, 0):.0%}).")
        if gap[b] < -0.05:
            out.append(f"Line {b} weighs more on the processor ({chip_share.get(b, 0):.0%}) than on the GPU ({gpu_share.get(b, 0):.0%}).")
    return out


def _threads(r: Result):
    w, h, x0, top = 1120, 110, 34, 10
    v, peak = r.timeline, r.machine.threads
    pts = [(x0 + (k + 0.5) / len(v) * (w - x0), top + h * (1 - t / peak)) for k, t in enumerate(v)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    grid = "".join(f'<line x1="{x0}" x2="{w}" y1="{top + h * (1 - f)}" y2="{top + h * (1 - f)}" stroke="var({"--grid" if f else "--axis"})"/>'
                   f'<text x="{x0 - 8}" y="{top + h * (1 - f) + 4}" text-anchor="end">{peak * f:g}</text>' for f in (0, 0.5, 1))
    data = escape(json.dumps({"v": [round(t, 2) for t in v], "us": r.ns / 1e3, "x0": x0, "w": w - x0}))
    return (f'<svg viewBox="0 0 {w} {h + 36}" role="img" aria-label="Threads running over time" data-threads="{data}">{grid}'
            f'<polygon points="{pts[0][0]:.1f},{top + h} {path} {pts[-1][0]:.1f},{top + h}" fill="var(--chip)" opacity=".1"/>'
            f'<polyline points="{path}" fill="none" stroke="var(--chip)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<line class="cross" y1="{top}" y2="{top + h}" stroke="var(--soft)" style="display:none"/>'
            f'<text x="{x0}" y="{top + h + 20}">0</text><text x="{w}" y="{top + h + 20}" text-anchor="end">{duration(r.ns)}</text>'
            f'<rect class="hit" x="{x0}" y="{top}" width="{w - x0}" height="{h}" fill="transparent"/></svg>')


def html(name: str, r: Result, gpu=None, ticks=None) -> str:
    """gpu: a gpu.GpuRun. ticks: what gpu.line_ticks returned, if that GPU can time lines."""
    total = r.thread_cycles
    chip = {l.number: l.total / total for l in r.lines if l.total}
    work, wait = shares(ticks)
    on_gpu = {n: work.get(n, 0) + wait.get(n, 0) for n in set(work) | set(wait)}
    top = max([*chip.values(), *on_gpu.values()])

    def bar(kind, busy, idle):
        if busy + idle < 0.0005:
            return f'<span class="bar {kind}"></span><span class="v"></span>'
        part = lambda x, c: f'<i{c} style="width:{max(1, 148 * x / top):.1f}px"></i>' if x > 0.0005 else ""
        return f'<span class="bar {kind}">{part(busy, "")}{part(idle, " class=w")}</span><span class="v">{busy + idle:.1%}</span>'

    rows = []
    for l in r.lines:
        tip = []
        if l.total:
            tip.append(f"Processor: {l.cycles:,} thread-cycles working, {l.wait:,} waiting")
            tip.append(", ".join(f"{k} {v:,}" for k, v in sorted(l.by_class.items(), key=lambda x: -x[1]) if v))
            tip.append(f"{l.instructions} machine instructions")
            if l.upper_half:
                tip.append(f"{l.upper_half:,} cycles on upper halves that stayed zero")
        if l.number in on_gpu:
            tip.append(f"GPU: {work.get(l.number, 0):.1%} working, {wait.get(l.number, 0):.1%} waiting for other threads")
        attr = f' tabindex="0" data-tip="{escape(chr(10).join(tip))}"' if tip else ""
        cells = f'<td>{bar("gpu", work.get(l.number, 0), wait.get(l.number, 0))}</td>' if ticks else ""
        cells += f'<td>{bar("chip", l.cycles / total, l.wait / total)}</td>'
        rows.append(f'<tr{attr}>{cells}<td class="n">{l.number}</td><td class="c">{escape(l.text)}</td></tr>')

    tiles = [("Simulated processor", duration(r.ns), f"{r.cycles:,} cycles, one core, {r.machine.threads} threads"),
             ("Instructions per invocation", f"{r.instructions / r.invocations:,.0f}", f"{r.invocations:,} invocations"),
             ("Words written more than once", f"{r.rewrites:,}", f"of {r.writes:,} written; resetting optical memory is slow")]
    if gpu:
        tiles.insert(0, (gpu.device, duration(gpu.ns), f"median of {len(gpu.all_ns)} runs, whole GPU"))
    found = notes(r, on_gpu, chip, wait)
    legend = ('<span><i style="background:var(--gpu)"></i>GPU, share of time</span>' if ticks else "") + \
        '<span><i style="background:var(--chip)"></i>Simulated processor, share of time</span><span><i class="w" style="background:var(--soft)"></i>Lighter part: waiting</span>'
    facts = "".join(f"<tr><td>{label}</td><td>{fmt.format(getattr(r.machine, f))}</td><td class=soft>"
                    f"{'changed for this run' if getattr(r.machine, f) != getattr(type(r.machine)(), f) else 'from the paper' if PAPER[f] else 'our choice'}</td></tr>" for f, label, fmt in FIELDS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(name)} - kernelscope</title><style>{CSS}</style></head><body><main>
<h1>{escape(name)}</h1><p class="soft">Where the time goes, line by line.</p>
<div class="tiles">{"".join(f'<section><span class="soft">{escape(a)}</span><b>{b}</b><span class="soft">{c}</span></section>' for a, b, c in tiles)}</div>
{f'<section><h2>What stands out</h2><ul>{"".join(f"<li>{x}</li>" for x in found)}</ul></section>' if found else ""}
<section><h2>Source</h2><div class="legend">{legend}</div><div class="scroll"><table class="src"><thead><tr>{"<th>GPU</th>" if ticks else ""}<th>Simulated processor</th><th></th><th></th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
{"" if ticks or not gpu else '<p class="soft" style="margin-top:12px">This GPU cannot time single lines (no VK_KHR_shader_clock), so only its total is shown.</p>'}</section>
<section><h2>Threads running on the simulated processor</h2>{_threads(r)}</section>
<section><h2>The simulated processor</h2><p class="soft">Simulated from the design published in <a href="https://arxiv.org/abs/2403.00045" style="color:inherit">arXiv:2403.00045</a>. The GPU time is for the whole GPU, the processor time for one core; the shares show where each of them spends it.</p><div class="scroll"><table class="facts">{facts}</table></div></section>
</main><div id="tip" role="status"></div><script>{JS}</script></body></html>"""


def history(log: dict, diff: str) -> str:
    """The page for one optimisation run: every edit that was tried, and what became of it."""
    steps, gpu_name = log["steps"], log["gpu"]
    top = {k: max([s[k] or 0 for s in steps] + [1]) for k in ("processor_ns", "gpu_ns")}
    kept = [s for s in steps if s["verdict"] != "rejected"]
    gain = lambda k: kept[0][k] / kept[-1][k] if kept[0][k] and kept[-1][k] else None

    def bar(s, k, kind):
        if not s[k]:
            return '<td class="v2 soft">not timed</td>'
        faded = " class=w" if s["verdict"] == "rejected" else ""
        return f'<td class="v2"><span class="bar {kind}"><i{faded} style="width:{max(1, 148 * s[k] / top[k]):.1f}px"></i></span> {duration(s[k])}</td>'

    def assumed(s):
        return f'<details class="soft"><summary>for inputs that fulfil a stated assumption</summary>{escape(s["assume"])}</details>' if s.get("assume") else ""

    rows = "".join(f'<tr><td class="n">{s["step"]}</td><td class="mark">{"✓ kept" if s["verdict"] == "kept" else "✕ rejected" if s["verdict"] == "rejected" else "original"}</td>'
                   f'{bar(s, "processor_ns", "chip")}{bar(s, "gpu_ns", "gpu") if gpu_name else ""}<td><div>{escape(s["why"])}</div><div class="soft">{escape(s["reason"].split(", no proof")[0])}</div>{assumed(s)}</td></tr>' for s in steps)
    tiles = [("Simulated processor", f'{gain("processor_ns"):.1f}x faster', f'{duration(kept[0]["processor_ns"])} to {duration(kept[-1]["processor_ns"])}, all test inputs together')]
    if gpu_name and gain("gpu_ns"):
        g = gain("gpu_ns")
        tiles.append((gpu_name, "about the same" if .95 < g < 1.05 else f"{g:.1f}x faster" if g > 1 else f"{1 / g:.1f}x slower", f'{duration(kept[0]["gpu_ns"])} to {duration(kept[-1]["gpu_ns"])}, first test input'))
    tiles.append(("Edits", f"{len(kept) - 1} of {len(steps) - 1} kept", f"{sum('answer' in s['reason'] and s['verdict'] == 'rejected' and 'right answer' not in s['reason'] for s in steps)} rejected for a wrong answer"))
    color = {"+": ' class="plus"', "-": ' class="minus"'}
    code = "".join(f"<div{color.get(l[:1], '') if l[:3] not in ('+++', '---') else ' class=soft'}>{escape(l) or ' '}</div>" for l in diff.splitlines())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(log["shader"])} optimised - kernelscope</title><style>{CSS}
.runs td{{padding:8px;border-bottom:1px solid var(--grid);vertical-align:top;font-size:14px}}.runs .n{{color:var(--soft);text-align:right}}.v2,.mark{{white-space:nowrap}}.code div{{white-space:pre;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:0 8px}}
.plus{{background:color-mix(in srgb,var(--gpu) 16%,transparent)}}.minus{{background:color-mix(in srgb,var(--chip) 16%,transparent)}}</style></head><body><main>
<h1>{escape(log["shader"])}, optimised for the {"simulated processor" if log["target"] == "processor" else "GPU"}</h1><p class="soft">An AI agent proposed every edit through MCP. The tool tested each one and kept it only if all answers stayed the same and it was faster.</p>
<div class="tiles">{"".join(f'<section><span class="soft">{escape(a)}</span><b>{b}</b><span class="soft">{c}</span></section>' for a, b, c in tiles)}</div>
<section><h2>Every edit</h2><div class="scroll"><table class="runs"><thead><tr><th></th><th></th><th>Simulated processor</th>{f"<th>{escape(gpu_name)}</th>" if gpu_name else ""}<th>What changed, and the verdict</th></tr></thead><tbody>{rows}</tbody></table></div></section>
<section><h2>From the original to the best version</h2><p class="soft">Blue lines were added, orange lines removed.</p><div class="scroll code">{code}</div></section>
</main></body></html>"""
