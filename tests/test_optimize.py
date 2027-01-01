"""The prover, the optimiser and the MCP server."""
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import unittest
from array import array

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from kernelscope import Kernel  # noqa: E402
from kernelscope.cdcl import solve  # noqa: E402
from kernelscope.optimize import Session, narrow  # noqa: E402
from kernelscope.prove import compare  # noqa: E402

HEAD = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 4) in;
layout(binding = 0) readonly buffer A { uint a[]; };
layout(binding = 1) writeonly buffer B { uint b[]; };
void main() { uint i = gl_GlobalInvocationID.x; uint x = a[2u * i], y = a[2u * i + 1u];
"""
DATA = {0: array("I", bytes(4 * 128)), 1: array("I", bytes(4 * 64))}


class Solver(unittest.TestCase):
    def test_against_trying_everything(self):
        for seed in range(150):
            rng = random.Random(seed)
            n = rng.randint(3, 9)
            clauses = [[2 * v + rng.randrange(2) for v in rng.sample(range(n), rng.randint(1, 3))] for _ in range(int(n * rng.uniform(1, 6)))]
            fits = lambda m: all(any((m >> (l >> 1) & 1) != (l & 1) for l in c) for c in clauses)
            got = solve(n, clauses)
            self.assertEqual(got is not False, any(fits(m) for m in range(1 << n)))
            if got:
                self.assertTrue(fits(sum(b << k for k, b in enumerate(got))))


class Prover(unittest.TestCase):
    def verdict(self, before, after):
        return compare(Kernel(HEAD + before + "}\n"), Kernel(HEAD + after + "}\n"), DATA, (16,))

    def test_right_edits_are_proved(self):
        for before, after in (
            ("b[i] = x % 8u;", "b[i] = x & 7u;"),
            ("b[i] = (x & y) + ((x ^ y) >> 1);", "b[i] = (x >> 1) + (y >> 1) + (x & y & 1u);"),
            ("b[i] = uint(bitCount(x));", "x -= (x >> 1) & 0x55555555u; x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u); x = (x + (x >> 4)) & 0x0f0f0f0fu; x += x >> 8; x += x >> 16; b[i] = x & 63u;"),
            ("x &= 0xffffu; b[i] = x / 10u;", "x &= 0xffffu; b[i] = (x * 52429u) >> 19;"),
            ("uint s = 0u; for (uint k = 0u; k < (x & 7u); k++) s += a[k]; b[i] = s;", "uint s = 0u; for (uint k = x & 7u; k > 0u; k--) s += a[k - 1u]; b[i] = s;"),
            ("x &= 31u; y &= 31u; b[i] = x == y ? a[x] : a[x] + 1u;", "x &= 31u; y &= 31u; b[i] = x == y ? a[y] : a[x] + 1u;"),
        ):
            self.assertEqual(self.verdict(before, after).kind, "equal", after)

    def test_wrong_edits_get_an_example_that_really_differs(self):
        for before, after in (
            ("b[i] = (x & y) + ((x ^ y) >> 1);", "b[i] = (x + y) >> 1;"),  # overflows
            ("b[i] = uint(int(x) / 4);", "b[i] = uint(int(x) >> 2);"),  # negative numbers
            ("x &= 0xffffu; b[i] = x / 10u;", "x &= 0xffffu; b[i] = (x * 6554u) >> 16;"),  # only large numbers
            ("b[i] = max(x, y);", "b[i] = uint(max(uint16_t(x), uint16_t(y)));"),
            # a[y] may stand in for a[x] on one branch only
            ("x &= 31u; y &= 31u; b[i] = x == y ? a[x] : a[x] + 1u;", "x &= 31u; y &= 31u; b[i] = x == y ? a[y] : a[y] + 1u;"),
        ):
            v = self.verdict(before, after)
            self.assertEqual(v.kind, "different", after)
            words = array("H", bytes(4 * 128))
            for w, value in v.inputs["0"].items():
                words[w] = value
            buffers = {**DATA, 0: array("I", words.tobytes())}
            first, second = (Kernel(HEAD + s + "}\n").simulate(buffers, (16,)).buffers[1] for s in (before, after))
            self.assertNotEqual(first, second)


class Optimiser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "examples/spmv.comp").read_text()
        cls.short = cls.source.replace("#version 450", "#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n#extension GL_EXT_shader_16bit_storage : require")
        for name in ("column", "value", "x"):
            cls.short = cls.short.replace(f"uint {name}[]", f"uint16_t {name}[]").replace(f"= {name}[", f"= uint({name}[").replace(f"uint({name}[k];", f"uint({name}[k]);").replace(f"uint({name}[c];", f"uint({name}[c]);")

    def test_what_is_kept_and_what_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session(ROOT / "examples/spmv.comp", d, use_gpu=False, seconds=10)
            for source, why, verdict, reason in (
                (self.source.replace("sum += v", "sum -= v"), "wrong", "rejected", "wrong answer for input 1"),
                (self.source.replace("sum += v", "sum += w"), "typo", "rejected", "undeclared"),
                (self.source.replace("k < end", "k <= end"), "too far", "rejected", "out of bounds"),
                (self.source.replace("local_size_x = 64", "local_size_x = 32"), "other size", "rejected", "local_size"),
                (self.source.replace("k++", "k--"), "endless", "rejected", ""),
                (self.source, "nothing", "rejected", "no faster"),
            ):
                r = s.try_edit(source, why)
                self.assertEqual(r["verdict"], verdict, r)
                self.assertIn(reason, r["reason"])
            hidden = self.source.replace("y[row] = sum;", "y[row] = sum + (end - row_start[row] == 777u ? 1u : 0u);").replace("k++", "k += 1u")
            r = s.try_edit(hidden, "slower, so it never gets to the prover")
            self.assertEqual(r["verdict"], "rejected", r)
            r = s.try_edit(self.short.replace("y[row] = sum;", "y[row] = end == 777u ? 1u : sum;"), "wrong for one length only", [1, 2, 3])
            self.assertEqual(r["verdict"], "rejected", r)
            self.assertIn("confirmed by the simulator", r["reason"])
            r = s.try_edit(self.short, "16-bit inputs", [1, 2, 3])
            self.assertEqual(r["verdict"], "kept", r)
            self.assertIn("proved", r["reason"])
            log = json.loads(pathlib.Path(d, "steps.json").read_text())
            self.assertEqual([x["verdict"] for x in log["steps"]].count("kept"), 1)
            self.assertEqual(pathlib.Path(d, "best.comp").read_text(), self.short)
            self.assertIn("16-bit inputs", pathlib.Path(d, "report.html").read_text())

    def test_two_dimensions_and_an_unused_buffer(self):
        s = Session(ROOT / "examples/maze.comp", seconds=3, use_gpu=False)
        source = s.original.source
        r = s.try_edit(source.replace("    c = clamp(c, 0, 255);\n", ""), "the clamp never does anything")
        self.assertEqual(r["verdict"], "kept", r)
        r = s.try_edit(re.sub(r"(?s)void main\(\) \{.*", "void main() { pixel[gl_GlobalInvocationID.y * uint(view.width) + gl_GlobalInvocationID.x] = 1u; }", source), "no picture at all")
        self.assertIn("wrong answer for input 1", r["reason"])

    def test_narrow_refuses_large_values(self):
        with self.assertRaisesRegex(ValueError, "above 65,535"):
            narrow({0: array("I", [1, 70000])}, [0])


class Mcp(unittest.TestCase):
    def test_a_session_over_stdio(self):
        ask = lambda n, method, **p: json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": p})
        tool = lambda n, name, **a: ask(n, "tools/call", name=name, arguments=a)
        lines = [ask(1, "initialize", protocolVersion="2025-06-18"), '{"jsonrpc": "2.0", "method": "notifications/initialized"}', ask(2, "tools/list"), tool(3, "profile"),
                 tool(4, "start", shader="examples/collatz.comp"), tool(5, "profile"), tool(6, "history"), ask(7, "nonsense")]
        p = subprocess.run([sys.executable, "-m", "kernelscope.mcp", "--no-gpu"], cwd=ROOT, input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=120)
        r = {m["id"]: m for m in map(json.loads, p.stdout.splitlines())}
        self.assertEqual(sorted(r), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(r[1]["result"]["serverInfo"]["name"], "kernelscope")
        self.assertIn("try_edit", [t["name"] for t in r[2]["result"]["tools"]])
        self.assertTrue(r[3]["result"]["isError"])
        self.assertIn("collatz.comp", r[4]["result"]["content"][0]["text"])
        self.assertIn("3u * n + 1u", r[5]["result"]["content"][0]["text"])
        self.assertEqual(r[7]["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
