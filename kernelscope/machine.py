"""The simulated processor.

Every number is either taken from Akhetonics' paper (arXiv:2403.00045, 2024) or is our choice. Each field
says which.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Machine:
    # paper II.F: "everything happens in one cycle"; about 15 cm of SiN waveguide gives 1 ns
    cycle_ns: float = 1.0
    # paper III: 40 time-multiplexed threads with the InP regenerator; II.F: up to 1,000 with 2D materials
    threads: int = 40
    # paper III: writing a GST cell takes more than 20 ns. Reading it back before that has to wait.
    write_cycles: int = 20
    # our choice: the paper describes a register bank per LPU and leaves its size open
    registers: int = 32
    # our choice: division is a functional unit that produces one bit per cycle
    div_cycles: int = 32


PAPER = {"cycle_ns": True, "threads": True, "write_cycles": True, "registers": False, "div_cycles": False}
