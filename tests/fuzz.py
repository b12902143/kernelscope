"""Random integer kernels, simulated processor against a real GPU.

    python3 tests/fuzz.py 0 200                # seeds 0..199 on the local GPU
    python3 tests/fuzz.py 0 200 --judge HOST   # ask a second GPU over ssh about every disagreement

The second opinion settles cases where Metal and SPIR-V differ, such as signed overflow, which SPIR-V
defines and Metal leaves open.
"""
import argparse
import pathlib
import random
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from kernelscope import Kernel, Machine, gpu  # noqa: E402

EDGE = [0, 1, 2, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 65535, 65536]


def program(rng):
    lines, vars_, ints, short = [], ["a", "b", "id"], ["sa", "sb"], rng.random() < .6
    def u(d=0):
        k = rng.random()
        if d > 2 or k < .3: return rng.choice(vars_)
        if k < .4: return f"{rng.choice([0,1,2,3,7,8,15,16,17,31,255,65535,65536,0x80000000,0xffffffff,rng.getrandbits(32)])}u"
        if k < .75: return f"({u(d+1)} {rng.choice(['+','-','*','&','|','^','+','*'])} {u(d+1)})"
        if k < .83: return f"({u(d+1)} {rng.choice(['<<','>>'])} {rng.choice([str(rng.randrange(32))+'u', '('+u(d+1)+' & 31u)'])})"
        if k < .88: return f"({u(d+1)} {rng.choice('/%')} ({u(d+1)} | 1u))"
        if k < .93: return f"({c(d+1)} ? {u(d+1)} : {u(d+1)})"
        if k < .97: return f"{rng.choice(['min','max'])}({u(d+1)}, {u(d+1)})"
        return rng.choice([f"uint(bitCount({u(d+1)}))", f"uint({i(d+1)})", f"uint(findLSB({u(d+1)}))", f"uint(findMSB({u(d+1)}))", f"bitfieldExtract({u(d+1)}, 5, 11)"])
    def i(d=0):
        k = rng.random()
        if d > 2 or k < .35: return rng.choice(ints)
        if k < .6: return f"({i(d+1)} {rng.choice('+-*')} {i(d+1)})"
        if k < .7: return f"({i(d+1)} >> {rng.randrange(32)})"
        if k < .8: return f"({i(d+1)} / (({i(d+1)} & 1023) + 1))"
        if k < .9: return f"{rng.choice(['min','max'])}({i(d+1)}, {i(d+1)})"
        return rng.choice([f"abs({i(d+1)})", f"int({u(d+1)})", f"(-{i(d+1)})", f"clamp({i(d+1)}, -100, 70000)"])
    def h(d=0):  # uint16_t
        k = rng.random()
        if d > 2 or k < .3: return rng.choice(["ha", "hb"])
        if k < .4: return f"{rng.choice([0, 1, 2, 7, 255, 256, 32767, 32768, 65535, rng.getrandbits(16)])}us"
        if k < .65: return f"({h(d+1)} {rng.choice('+-*&|^')} {h(d+1)})"
        if k < .73: return f"({h(d+1)} {rng.choice(['<<', '>>'])} {rng.choice([str(rng.randrange(16)) + 'us', '(' + h(d+1) + ' & 15us)'])})"
        if k < .79: return f"({h(d+1)} {rng.choice('/%')} ({h(d+1)} | 1us))"
        if k < .85: return f"{rng.choice(['min', 'max'])}({h(d+1)}, {h(d+1)})"
        if k < .9: return f"({c(d+1)} ? {h(d+1)} : {h(d+1)})"
        return f"uint16_t({rng.choice([u, i, g])(d+1)})"
    def g(d=0):  # int16_t
        k = rng.random()
        if d > 2 or k < .3: return rng.choice(["ga", "gb"])
        if k < .38: return f"int16_t({rng.choice([0, 1, -1, 5, -16, 255, 32767, -32767])})"
        if k < .6: return f"({g(d+1)} {rng.choice('+-*')} {g(d+1)})"
        if k < .68: return f"({g(d+1)} >> {rng.randrange(16)}s)"
        if k < .75: return f"({g(d+1)} / (({g(d+1)} & 127s) + 1s))"
        if k < .83: return f"{rng.choice(['min', 'max'])}({g(d+1)}, {g(d+1)})"
        if k < .9: return rng.choice([f"abs({g(d+1)})", f"(-{g(d+1)})", f"clamp({g(d+1)}, -100s, 700s)"])
        return f"int16_t({rng.choice([u, i, h])(d+1)})"
    def c(d=0):
        f = rng.choice([u, i, h, g] if short else [u, i])
        x = f"({f(d+1)} {rng.choice(['<','<=','>','>=','==','!='])} {f(d+1)})"
        return x if rng.random() < .7 else f"({x} {rng.choice(['&&','||'])} {c(d+1) if d<2 else x})"
    def block(ind, depth):
        for _ in range(rng.randint(2, 4)):
            k, p = rng.random(), "    " * ind
            if short and rng.random() < .4:
                lines.append(p + rng.choice([lambda: f"ha {rng.choice(['=', '+=', '^='])} {h()};", lambda: f"hb = {h()};", lambda: f"ga = {g()};", lambda: f"gb = {g()};",
                                             lambda: f"a ^= uint({h()});", lambda: f"sa += int({g()});", lambda: f"a += uint(int({g()}));"])())
                continue
            if k < .45 or depth > 1:
                lines.append(f"{p}{rng.choice(['a','b'])} {rng.choice(['=','+=','^=','*='])} {u()};")
            elif k < .6: lines.append(f"{p}{rng.choice(ints)} = {i()};")
            elif k < .7: lines.append(f"{p}t[{u()} & 7u] = {u()};"); lines.append(f"{p}b ^= t[{u()} & 7u];")
            elif k < .8: lines.append(f"{p}v.{rng.choice('xyz')} += {u()}; a ^= v.{rng.choice('xyz')};")
            elif k < .9:
                lines.append(f"{p}if ({c()}) {{"); block(ind+1, depth+1)
                if rng.random() < .5: lines.append(f"{p}}} else {{"); block(ind+1, depth+1)
                lines.append(f"{p}}}")
            else:
                n = f"k{len(lines)}"
                lines.append(f"{p}for (uint {n} = 0u; {n} < {rng.choice(['5u','(a & 7u)','gl_LocalInvocationID.x'])}; {n}++) {{")
                vars_.append(n); block(ind+1, depth+1); vars_.remove(n)
                if rng.random() < .4: lines.append(f"{p}    if ({c()}) break;")
                lines.append(f"{p}}}")
    block(1, 0)
    small = ["    uint16_t ha = uint16_t(a), hb = uint16_t(b >> 7); int16_t ga = int16_t(b), gb = int16_t(a >> 3);"] if short else []
    mixed = " ^ uint(ha) ^ uint(hb) << 16 ^ uint(int(ga)) ^ uint(int(gb) * 77)" if short else ""
    return "\n".join(["#version 450", "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require", "layout(local_size_x = 8) in;", "layout(binding = 0) readonly buffer In { uint src[]; };",
        "layout(binding = 1) buffer Out { uint dst[]; };", "void main() {", "    uint id = gl_GlobalInvocationID.x;",
        "    uint a = src[2u * id], b = src[2u * id + 1u];", "    int sa = int(a), sb = int(b);", "    uint t[8]; for (uint q = 0u; q < 8u; q++) t[q] = q * a;",
        "    uvec3 v = uvec3(a, b, id);"] + small + lines + ["    dst[4u * id] = a; dst[4u * id + 1u] = b; dst[4u * id + 2u] = uint(sa); dst[4u * id + 3u] = uint(sb) ^ v.x ^ v.y ^ v.z" + mixed + ";", "}"]) + "\n"

def one(seed, judge=None):
    """None if the processor and the GPU agree, otherwise what went wrong and who the judge sides with."""
    rng = random.Random(seed)
    src, n = program(rng), 64
    data = array("I", [rng.choice(EDGE + [rng.getrandbits(32), rng.getrandbits(32), rng.randrange(100)]) for _ in range(2 * n)])
    buffers = {0: data, 1: array("I", bytes(16 * n))}
    try:
        k = Kernel(src)
        sim = k.simulate(buffers, (n // 8,), Machine(registers=rng.choice([32, 32, 16, 12])), max_cycles=10**7).buffers[1]
        real = gpu.run(k.spirv, buffers, (n // 8,), repeat=1).buffers[1]
        if sim == real:
            return None
        bad = next(j for j in range(4 * n) if sim[j] != real[j])
        text = f"word {bad}: processor {sim[bad]:#x}, GPU {real[bad]:#x}"
        if judge:
            third = gpu.run(k.spirv, buffers, (n // 8,), repeat=1, host=judge).buffers[1]
            text += " | judge: " + ("processor is right" if third == sim else "GPU is right" if third == real else "both are wrong")
        return text
    except Exception as e:
        return f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument("--judge")
    a = p.parse_args()
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda s: (s, one(s, a.judge)), range(a.first, a.last)))
    print(f"{sum(e is None for _, e in res)} of {len(res)} agree")
    for s, e in res:
        if e:
            print(f"seed {s}: {e}")
    sys.exit(any(e and "processor is right" not in e for _, e in res))
