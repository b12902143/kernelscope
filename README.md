# kernelscope

![A maze rendered by the simulated processor, beside the cost of every pixel](docs/maze.gif)

Left: a compute shader running on a simulated all-optical processor. Right: how long that processor spent on each pixel.

kernelscope takes ordinary GLSL compute shaders and

- **runs** them cycle by cycle on a model of an optical processor, with real answers,
- **shows** what each source line costs there and on a real GPU,
- lets an **AI make them faster** over MCP, and
- **checks every edit**: a prover either shows that no answer changed, or finds an input where one did; every result says whether it was proved or tested.

The processor follows the design Akhetonics published in 2024 ([arXiv:2403.00045](https://arxiv.org/abs/2403.00045)): every instruction and every memory read takes one cycle, 40 threads share one pipeline, the arithmetic is 16 bits wide, and a written word cannot be read back right away. The simulator is built from that paper, and [the table below](#the-simulated-processor) gives the source of every parameter.

## An AI at work

Claude (Opus 5.6) got three shaders, the tools below and [this prompt](docs/runs/prompt.txt). It read the profile, edited, and stopped when nothing helped any more. Every attempt is recorded in [`docs/runs`](docs/runs).

| Shader | One simulated core | Tesla V100 | Edits kept | Same answers |
|---|---|---|---|---|
| [`spmv`](examples/spmv.comp), sparse matrix times vector | 1.19 ms → 0.40 ms, **3.0x** | 23.7 µs → 17.8 µs, 1.3x | 4 of 8 | proved for rows of up to 33 entries |
| [`sat`](examples/sat.comp), SAT solver | 8.04 ms → 0.96 ms, **8.4x** | 6.0 ms → 4.9 ms, 1.2x | 11 of 18 | tested |
| [`maze`](examples/maze.comp), ray walk through a maze | 6.48 ms → 2.86 ms, **2.3x** | 15.1 µs → 15.4 µs, unchanged | 9 of 12 | tested, for a stated range of camera positions |

Processor times come from the simulator, for one core and three inputs together; GPU times are measured on the first input. On 20 more inputs per shader, which the AI never saw, its versions gave the same answers as the originals and were 3.0, 6.1 and 2.2 times as fast.

![Every edit of the SAT run](docs/sat-run.png)

The two machines reward different code, and the profile shows why. The first edit of the SAT solver, 16-bit values, nearly halved the time on the simulated processor and made the V100 a quarter slower. The last edit kept for the sparse matrix gained 12% on one and lost 8% on the other.

## Which machine suits a SAT solver?

`sat.comp` splits one formula with 100 variables into independent parts and searches each part. More parts means more parallel work but also more work in total. One formula, same answers everywhere:

| Parts | One simulated core | Tesla V100 |
|---|---|---|
| 1,024 | 4.0 ms | 13.9 ms |
| 4,096 | 3.0 ms | 6.5 ms |
| 16,384 | 6.0 ms | 3.1 ms |
| 65,536 | 18.2 ms | 2.6 ms |

With few parts the GPU waits: at 4,096 parts the profile shows that 90% of its time goes to threads waiting for the slowest one in their group. The simulated processor never waits for a neighbour, so it can keep the parts large. With many parts the V100 is ahead: all its threads have work.

## Try it

```sh
brew install molten-vk vulkan-loader vulkan-headers glslang spirv-tools   # macOS; on Linux use your package manager
python3 -m kernelscope examples/spmv.comp                                 # writes spmv.html
python3 -m kernelscope examples/spmv.comp --host my-gpu-box               # run the GPU part over ssh
python3 examples/maze.py maze.gif                                         # needs ffmpeg
```

Python 3.9 or newer and a C++17 compiler are enough; there are no Python packages to install. Add `--no-gpu` to use only the simulated processor, and `--listing` to read the machine code.

![Report for a sparse matrix-vector product](docs/spmv.png)

## Let an AI optimise a shader

`.mcp.json` registers the server with Claude Code when you open this folder. For other clients the command is `python3 -m kernelscope.mcp` (options: `--host`, `--device`, `--no-gpu`, `--out FOLDER`).

| Tool | |
|---|---|
| `start` | choose a shader, and the machine to optimise for |
| `profile` | cost of every source line of the best version so far |
| `machine_code` | the 16-bit instructions behind some lines |
| `try_edit` | submit a new version and the reason for it |
| `history`, `best` | what was tried, and the best version |

The AI cannot skip a check. `try_edit` keeps a version only if it compiles, stays in bounds, gives the same answers on three inputs in the simulator and on one of them on the GPU, is faster, and the prover finds no input where it differs. An AI may also add an assumption, such as "no value exceeds 65,535". It is then written into the record and checked against the test inputs.

To optimise your own shader, put a `NAME.py` with a `data(seed)` function next to `NAME.comp`; see [`examples/spmv.py`](examples/spmv.py). To repeat a recorded run: `python3 -m kernelscope.optimize examples/spmv.comp docs/runs/spmv out`.

## How the proof works

`prove.py` runs both programs once with unknown inputs. Every bit becomes a node in a graph of AND gates, and equal nodes are shared, so most of a correct edit disappears. What remains goes to a small SAT solver (`cdcl.cpp`) as the question "is there an input where the answers differ?". There are three possible verdicts:

- **proved**, for every input of this size. If loops depend on the input, they are followed for up to 33 rounds, and the verdict states how much of the tested work that covers.
- **different**, with an input that shows it. Both versions are then run on that input to confirm it.
- **tested**, when the prover reaches its time limit. The answers then match on all test inputs, and the record says "tested" instead of "proved".

The proof is about the machine code for the simulated processor. On the GPU, and for the deep search of the SAT solver and the many divisions of the maze, the answers are tested.

## How it is checked

- **Simulator and compiler.** `tests/fuzz.py` runs random programs with loops, branches, arrays, division and bit operations on the simulated processor and on a GPU. Of 1,200 programs, 1,172 gave identical results on an M4 Pro. A V100 was asked about the other 28 and agreed with the simulated processor every time. Many of these involve signed overflow, which SPIR-V defines and Metal leaves open.
- **Prover.** `tests/fuzz_prove.py` changes one operator in a random program and compares the verdict with what the simulator computes. Of 300 such edits, 182 were refuted with an example that the simulator confirmed, 40 were proved, 77 reached the five-second limit and one did not compile. The simulator agreed with every verdict.
- **SAT example.** Every part is checked against the separate CPU solver.

If simulator and GPU ever disagree about an edit, `try_edit` reports exactly that, so a correct edit is not blamed.

```sh
python3 -m unittest discover tests
python3 tests/fuzz.py 0 200 --judge my-gpu-box
python3 tests/fuzz_prove.py 0 60
```

## The pieces

| | |
|---|---|
| `spirv.py` | reads the SPIR-V that `glslang` and `spirv-opt` produce, with the source line of every instruction |
| `analysis.py` | works out how large each value can get; values below 65,536 need only one 16-bit word |
| `compiler.py` | 16-bit instructions, carry chains for 32-bit arithmetic, registers by graph colouring |
| `sim.cpp`, `machine.py` | runs the program cycle by cycle with real data; all parameters of the processor |
| `instrument.py` | rewrites the SPIR-V to time single lines on the real GPU with `VK_KHR_shader_clock` |
| `vkrun.cpp`, `gpu.py` | run kernels through Vulkan, here or over ssh |
| `prove.py`, `cdcl.cpp` | the prover and its SAT solver |
| `optimize.py`, `mcp.py` | judge the edits, and offer that to an AI |
| `report.py` | the pages |

## The simulated processor

| | value | source |
|---|---|---|
| Cycle | 1 ns | paper |
| Threads per core | 40 (`--threads`, the paper sees up to 1,000) | paper |
| Cycles until a written word can be read | 20 | paper: writing a GST cell takes more than 20 ns |
| Registers per thread | 32 of 16 bits | our choice |
| Division | 32 cycles | our choice, one bit per cycle |

It models one core with integer arithmetic of 16 and 32 bits, as the paper describes, and memory that serves every thread in every cycle. Writes to the same word are counted, because resetting optical memory takes time. Per-line GPU times come from `VK_KHR_shader_clock`, for example on NVIDIA cards; total GPU times always come from the unmodified shader.

Written with Claude Code. MIT licence.
