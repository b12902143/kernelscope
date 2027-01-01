"""Python side of cdcl.cpp."""
import ctypes as C
import functools

from .kernel import build


@functools.cache
def _lib():
    return C.CDLL(str(build("cdcl.cpp", "-shared", "-fPIC")))


def solve(variables, clauses, assume=(), budget=10**7, seconds=1e9):
    """clauses: lists of literals, 2 * variable + negated. Returns a list of booleans, False if there is no solution, or None if it gave up."""
    flat = []
    for c in clauses:
        flat += c
        flat.append(-1)
    model = (C.c_uint8 * max(1, variables))()
    r = _lib().cdcl_solve(variables, (C.c_int32 * len(flat))(*flat), C.c_int64(len(flat)), (C.c_int32 * len(assume))(*assume), len(assume), C.c_int64(budget), C.c_double(seconds), model)
    return [bool(x) for x in model[:variables]] if r == 10 else False if r == 20 else None
