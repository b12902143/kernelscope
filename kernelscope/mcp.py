"""MCP server: lets an AI agent optimise a shader, with optimize.py deciding what is kept.

    claude mcp add kernelscope -- python3 -m kernelscope.mcp

It speaks JSON-RPC over stdin and stdout, one message per line, and needs nothing but Python.
"""
import argparse
import json
import pathlib
import sys
import traceback

from .optimize import Session

TEXT = {"type": "string"}
TOOLS = {
    "start": ("Start optimising a GLSL compute shader. Returns its source, its inputs and the rules of the processor.",
              {"shader": {**TEXT, "description": "path to NAME.comp; NAME.py beside it supplies the data"},
               "target": {**TEXT, "enum": ["processor", "gpu"], "description": "what has to get faster, by default the simulated optical processor"}}, ["shader"]),
    "profile": ("Where the best version so far spends its time, line by line.", {"lines": {"type": "integer", "description": "how many lines to list"}}, []),
    "machine_code": ("The instructions one source line turned into.", {"line": {"type": "integer"}}, ["line"]),
    "try_edit": ("Test a new version of the whole shader. It is kept only if every answer is the same as the original's and it is faster than the best so far. "
                 "After the tests a prover looks for any other input on which the answers would differ. "
                 "Bindings and local_size have to stay as they are.",
                 {"source": {**TEXT, "description": "the complete GLSL source"}, "why": {**TEXT, "description": "one short sentence: what changed and why it should help"},
                  "narrow": {"type": "array", "items": {"type": "integer"}, "description": "input bindings to hand over as 16-bit values (declare them as uint16_t); refused if a value does not fit"},
                  "assume": {**TEXT, "description": "a GLSL condition on buffers, push constants and gl_GlobalInvocationID that every valid input fulfils. Only needed when an edit was "
                                                    "rejected because of an input that can never occur. It is checked on the test inputs and recorded"}},
                 ["source", "why"]),
    "history": ("Every edit so far and what became of it.", {}, []),
    "best": ("The best version so far.", {}, []),
}


class Server:
    def __init__(self, options):
        self.options, self.session = options, None

    def call(self, name, a):
        if name == "start":
            folder = self.options.out / pathlib.Path(a["shader"]).stem if self.options.out else None
            self.session = Session(a["shader"], folder, a.get("target", "processor"), not self.options.no_gpu, self.options.host, self.options.device)
            return self.session.describe()
        s = self.session
        if s is None:
            raise ValueError("call start first")
        if name == "profile":
            return s.profile(a.get("lines", 14))
        if name == "machine_code":
            return s.machine_code(a["line"])
        if name == "try_edit":
            r = s.try_edit(a["source"], a["why"], a.get("narrow", ()), a.get("assume", ""))
            return f"step {r['step']} {r['verdict']}: {r['reason']}" + (f"\n\n{s.profile(8)}" if r["verdict"] == "kept" else "")
        if name == "history":
            return s.history()
        if name == "best":
            return s.best.source
        raise ValueError(f"there is no tool called {name}")

    def handle(self, m):
        method, p = m.get("method"), m.get("params") or {}
        if method == "initialize":
            return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "kernelscope", "version": "0.2"},
                    "instructions": "Call start, read the profile, then try one idea at a time with try_edit."}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": props, "required": need}} for n, (d, props, need) in TOOLS.items()]}
        if method == "tools/call":
            try:
                text, bad = self.call(p["name"], p.get("arguments") or {}), False
            except Exception as e:
                traceback.print_exc()
                text, bad = f"{type(e).__name__}: {e}", True
            return {"content": [{"type": "text", "text": text}], "isError": bad}
        raise LookupError(method)


def main():
    p = argparse.ArgumentParser(prog="kernelscope.mcp")
    p.add_argument("--host", help="run the GPU part on this machine over ssh")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out", type=pathlib.Path, help="keep every version and its result in this folder")
    server, out = Server(p.parse_args()), sys.stdout
    sys.stdout = sys.stderr  # nothing but messages may reach the client
    for line in sys.stdin:
        if not line.strip():
            continue
        m = json.loads(line)
        if "id" not in m or "method" not in m:
            continue
        try:
            reply = {"result": server.handle(m)}
        except LookupError:
            reply = {"error": {"code": -32601, "message": f"unknown method {m['method']}"}}
        print(json.dumps({"jsonrpc": "2.0", "id": m["id"], **reply}), file=out, flush=True)


if __name__ == "__main__":
    main()
