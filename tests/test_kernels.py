"""python3 -m unittest discover tests"""
import pathlib
import random
import runpy
import sys
import unittest
from array import array

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from kernelscope import Kernel, Machine, gpu  # noqa: E402
from kernelscope.spirv import Unsupported  # noqa: E402

try:
    gpu.run(Kernel("#version 450\nlayout(binding = 0) buffer B { uint b; };\nvoid main() { b = 1u; }\n").spirv, {0: array("I", [0])}, (1,), 1)
    HAVE_GPU = True
except Exception:
    HAVE_GPU = False

HEAD = "#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n#extension GL_EXT_shader_16bit_storage : require\n"


def words(*v):
    return array("I", [x & 0xFFFFFFFF for x in v])


class Kernels(unittest.TestCase):
    def check(self, src, buffers, groups, expect, machine=Machine()):
        """Run on the simulated processor and, if there is one, on the GPU."""
        k = Kernel(src)
        r = k.simulate(buffers, groups, machine, max_cycles=10**7)
        for b, v in expect.items():
            self.assertEqual(list(r.buffers[b]), list(v))
        if HAVE_GPU:
            g = gpu.run(k.spirv, buffers, groups, 1)
            for b, v in expect.items():
                self.assertEqual(list(g.buffers[b]), list(v))
        return r

    def test_collatz(self):
        def steps(n):
            k = 0
            while n != 1:
                n, k = (n // 2 if n % 2 == 0 else 3 * n + 1), k + 1
            return k
        r = self.check(ROOT / "examples/collatz.comp", {0: words(*[0] * 256)}, (4,), {0: [steps(i + 1) for i in range(256)]})
        self.assertEqual(r.invocations, 256)
        self.assertEqual(sum(l.cycles for l in r.lines), r.instructions)

    def test_signed_division_and_shifts(self):
        src = HEAD + """layout(local_size_x = 1) in;
layout(binding = 0) readonly buffer A { int a[]; };
layout(binding = 1) writeonly buffer B { int b[]; };
void main() { uint i = gl_GlobalInvocationID.x; int x = a[2u*i], y = a[2u*i+1u];
  b[4u*i] = x / y; b[4u*i+1u] = x >> (y & 31); b[4u*i+2u] = abs(x); b[4u*i+3u] = clamp(x, -5, y); }
"""
        rng = random.Random(3)
        pairs = [(7, 2), (-7, 2), (7, -2), (-7, -2), (0, 5), (1 << 20, 3)] + [(rng.randrange(-2**30, 2**30), rng.randrange(1, 70000)) for _ in range(26)]
        want = []
        for x, y in pairs:
            q = abs(x) // abs(y)
            want += [q if (x < 0) == (y < 0) else -q, x >> (y & 31), abs(x), min(max(x, -5), y)]
        self.check(src, {0: array("i", sum(pairs, ())), 1: array("i", [0] * len(want))}, (len(pairs),), {1: want})

    def test_sixteen_bit_types_are_cheaper(self):
        src = HEAD + """layout(local_size_x = 16) in;
layout(binding = 0) readonly buffer A { T a[]; };
layout(binding = 1) writeonly buffer B { T b[]; };
void main() { uint i = gl_GlobalInvocationID.x; T s = a[i]; for (uint k = 0u; k < 8u; k++) s = T(s * T(3) + a[(i + k) & 63u]); b[i] = s; }
"""
        cost = {}
        for name, code, mask in (("uint", "I", 0xFFFFFFFF), ("uint16_t", "H", 0xFFFF)):
            a, want = [(i * 7919) & 0x7FFF for i in range(64)], []
            for i in range(64):
                s = a[i]
                for k in range(8):
                    s = (s * 3 + a[(i + k) & 63]) & mask
                want.append(s)
            cost[name] = self.check(src.replace("T ", name + " ").replace("T(", name + "("), {0: array(code, a), 1: array(code, [0] * 64)}, (4,), {1: want}).cycles
        self.assertLess(cost["uint16_t"], 0.7 * cost["uint"])

    def test_barrier_shared_and_atomics(self):
        src = HEAD + """layout(local_size_x = 16) in;
layout(binding = 0) readonly buffer A { uint a[]; };
layout(binding = 1) buffer B { uint total; uint biggest; uint hist[8]; uint sums[]; };
shared uint s[16];
void main() { uint i = gl_LocalInvocationID.x, v = a[gl_GlobalInvocationID.x];
  s[i] = v; barrier();
  for (uint d = 8u; d > 0u; d >>= 1) { if (i < d) s[i] += s[i + d]; barrier(); }
  if (i == 0u) sums[gl_WorkGroupID.x] = s[0];
  atomicAdd(total, v); atomicMax(biggest, v); atomicAdd(hist[v & 7u], 1u); }
"""
        rng = random.Random(5)
        a = [rng.getrandbits(32) for _ in range(160)]
        want = [sum(a) & 0xFFFFFFFF, max(a)] + [sum(v & 7 == h for v in a) for h in range(8)] + [sum(a[g * 16:g * 16 + 16]) & 0xFFFFFFFF for g in range(10)]
        self.check(src, {0: words(*a), 1: words(*[0] * 20)}, (10,), {1: want})

    def test_push_constants_structs_and_switch(self):
        src = HEAD + """layout(local_size_x = 4) in;
struct P { uvec2 pos; uint kind; uint pad; };
layout(binding = 0) buffer A { P p[]; };
layout(push_constant) uniform K { uint n; uvec3 add; } pc;
uint f(P q) { switch (q.kind) { case 0u: return q.pos.x; case 1u: return q.pos.y * 2u; case 70000u: return 9u; default: return q.pos.x ^ q.pos.y; } }
void main() { uint i = gl_GlobalInvocationID.x; if (i >= pc.n) return; p[i].pad = f(p[i]) + pc.add.y; p[i].pos.yx += pc.add.xz; }
"""
        kinds = [0, 1, 2, 70000, 0, 1]
        rows, want = [], []
        for i, k in enumerate(kinds):
            x, y = 100 + i, 200000 + i
            v = {0: x, 1: 2 * y, 70000: 9}.get(k, x ^ y)
            rows += [x, y, k, 0]
            want += ([x + 1000, y + 10, k, v + 100] if i < 5 else [x, y, k, 0])
        self.check(src, {0: words(*rows), "push": words(5, 0, 0, 0, 10, 100, 1000)}, (2,), {0: want})

    def test_reading_back_a_written_word_waits(self):
        src = HEAD + "layout(binding = 0) buffer A { uint a[]; };\nvoid main() { uint i = gl_GlobalInvocationID.x;\n  a[i] = i + 1u;\n  memoryBarrierBuffer();\n  a[i + 8u] = a[i] * 2u; }\n"
        want = [i + 1 for i in range(8)] + [2 * i + 2 for i in range(8)]
        slow = self.check(src, {0: words(*[0] * 16)}, (8,), {0: want}, Machine(write_cycles=500))
        fast = self.check(src, {0: words(*[0] * 16)}, (8,), {0: want}, Machine(write_cycles=1))
        self.assertGreater(slow.cycles, 500)
        self.assertLess(fast.cycles, 40)
        self.assertGreater(sum(l.wait for l in slow.lines), 400 * 8)

    def test_few_registers_still_give_the_right_answer(self):
        src = (ROOT / "examples/spmv.comp").read_text()
        rng = random.Random(1)
        start, col, val, x = [0], [], [], [rng.getrandbits(32) for _ in range(500)]
        for _ in range(128):
            for _ in range(rng.randrange(9)):
                col.append(rng.randrange(500))
                val.append(rng.getrandbits(32))
            start.append(len(col))
        want = [sum(val[j] * x[col[j]] for j in range(start[i], start[i + 1])) & 0xFFFFFFFF for i in range(128)]
        b = {0: words(*start), 1: words(*col), 2: words(*val), 3: words(*x), 4: words(*[0] * 128)}
        many = self.check(src, b, (2,), {4: want})
        few = self.check(src, b, (2,), {4: want}, Machine(registers=8))
        self.assertGreater(few.program.spills, 0)
        self.assertGreater(few.cycles, many.cycles)

    def test_signed_16_bit_comparisons(self):
        src = HEAD + """layout(local_size_x = 1) in;
layout(binding = 0) readonly buffer A { int16_t a[]; };
layout(binding = 1) writeonly buffer B { int b[]; };
void main() { uint i = gl_GlobalInvocationID.x; int16_t x = a[2u*i], y = a[2u*i+1u];
  b[4u*i] = x < y ? 1 : 0; b[4u*i+1u] = x >= 0s ? 1 : 0; b[4u*i+2u] = int(min(x, 5s)); b[4u*i+3u] = int(x / 3s); }
"""
        pairs = [(-1, 1), (1, -1), (-5, -4), (32767, -32768), (-32768, 32767), (0, 0), (-7, 300), (12, 13)]
        third = lambda x: abs(x) // 3 * (1 if x >= 0 else -1)
        want = [v for x, y in pairs for v in (int(x < y), int(x >= 0), min(x, 5), third(x))]
        self.check(src, {0: array("h", sum(pairs, ())), 1: array("i", [0] * len(want))}, (len(pairs),), {1: want})

    def test_the_examples(self):
        """SAT answers against a CPU solver, and every pixel of the maze on both processors."""
        for name in ("sat", "maze"):
            load = runpy.run_path(str(ROOT / f"examples/{name}.py"))["data"]
            for seed in (2, 3):
                buffers, groups, check = load(seed)
                k = Kernel(ROOT / f"examples/{name}.comp")
                r = k.simulate(buffers, groups)
                self.assertTrue(check is None or check(r.buffers))
                self.assertEqual(sum(r.cost), r.thread_cycles)
                if HAVE_GPU:
                    self.assertEqual(gpu.run(k.spirv, buffers, groups, 1).buffers, r.buffers)

    def test_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "ERROR"):
            Kernel("#version 450\nvoid main() { oops; }\n")
        for body in ("a[0] *= 2.0;", "a[0] = a[1];"):
            with self.assertRaisesRegex(Unsupported, "floating point"):
                Kernel("#version 450\nlayout(binding = 0) buffer A { float a[]; };\nvoid main() { %s }\n" % body).simulate({0: array("f", [1.0, 2.0])})
        src = "#version 450\nlayout(binding = 0) buffer A { uint a[]; };\nvoid main() { a[9] = 1u; }\n"
        with self.assertRaisesRegex(RuntimeError, "out of bounds"):
            Kernel(src).simulate({0: words(0)})


if __name__ == "__main__":
    unittest.main()
