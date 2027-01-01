# kernelscope

Profiler, prover and AI optimiser for GLSL compute shaders: a real GPU beside a simulated optical processor (arXiv:2403.00045).

- Run: `python3 -m kernelscope examples/spmv.comp`. Tests: `python3 -m unittest discover tests`.
- After touching the compiler or the simulator also run `python3 tests/fuzz.py 0 200`; settle every disagreement with a second GPU (`--judge HOST`). After touching the prover run `python3 tests/fuzz_prove.py 0 60`; fix every WRONG first.
- Standard library only in Python (3.9 or newer), C++17 without dependencies apart from Vulkan. Binaries are cached in `~/.cache/kernelscope`.
- Every processor parameter lives in `machine.py` and is marked as from the paper or as our choice. Keep that marking, also on the pages.
- `NAME.py` next to `examples/NAME.comp` provides `data(seed)`: buffers, workgroups and a check of the answer (or None).
- `docs/runs/NAME` holds recorded AI runs. Do not edit them by hand; `python3 -m kernelscope.optimize examples/NAME.comp docs/runs/NAME OUT` judges them again.
- Every verdict says "proved" (and for how many loop rounds) or "tested".
- This repository is meant to be public: no host names, accounts or personal data.
