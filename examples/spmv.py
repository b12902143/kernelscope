"""A random 32,768 x 65,536 matrix with 4 to 28 entries per row."""
import random
from array import array

ROWS, COLUMNS = 32768, 65536


def data(seed=1):
    rng = random.Random(seed)
    start, column, value = [0], [], []
    for _ in range(ROWS):
        for _ in range(rng.randint(4, 28)):
            column.append(rng.randrange(COLUMNS))
            value.append(rng.randrange(1000))
        start.append(len(column))
    x = [rng.randrange(1000) for _ in range(COLUMNS)]
    want = [sum(value[k] * x[column[k]] for k in range(start[r], start[r + 1])) for r in range(ROWS)]
    buffers = {0: array("I", start), 1: array("I", column), 2: array("I", value), 3: array("I", x), 4: array("I", bytes(4 * ROWS))}
    return buffers, (ROWS // 64,), lambda out: list(out[4]) == want
