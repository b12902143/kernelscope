"""The maze, its way out and the camera.

    python3 examples/maze.py maze.gif    # every frame drawn by the simulated processor; needs ffmpeg
"""
import math
import pathlib
import random
import subprocess
import sys
import tempfile
from array import array
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
ROOMS, SIZE = 11, 23  # rooms per side; a room and the wall next to it are one cell each
ONE = 4096


def maze(seed):
    """Depth-first maze with a few extra openings. Returns the cells and the way from the entrance to the exit."""
    rng = random.Random(seed)
    wall = [[1] * SIZE for _ in range(SIZE)]
    stack = [(0, 0)]
    wall[1][1] = 0
    while stack:
        x, y = stack[-1]
        free = [(a, b) for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if 0 <= a < ROOMS and 0 <= b < ROOMS and wall[2 * b + 1][2 * a + 1]]
        if not free:
            stack.pop()
            continue
        a, b = rng.choice(free)
        wall[2 * b + 1][2 * a + 1] = wall[y + b + 1][x + a + 1] = 0
        stack.append((a, b))
    for _ in range(14):
        x, y = rng.randrange(1, SIZE - 1), rng.randrange(1, SIZE - 1)
        if (x + y) % 2:
            wall[y][x] = 0
    wall[1][0] = wall[SIZE - 2][SIZE - 1] = 0
    came, todo = {(0, 1): None}, [(0, 1)]
    for x, y in todo:
        for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= a < SIZE and 0 <= b < SIZE and not wall[b][a] and (a, b) not in came:
                came[a, b] = (x, y)
                todo.append((a, b))
    way, at = [], (SIZE - 1, SIZE - 2)
    while at:
        way.append(at)
        at = came[at]
    return wall, way[::-1]


def smooth(points, reach):
    return [tuple(sum(p[k] for p in points[max(0, i - reach): i + reach + 1]) / len(points[max(0, i - reach): i + reach + 1]) for k in range(len(points[0]))) for i in range(len(points))]


def camera(way, when):
    """Position, heading and pitch for `when` between 0 and 1: from above, down to the entrance, and through to the exit."""
    dive, n = 0.3, 24
    line = [(way[0][0] - 3 + k / n + .5, way[0][1] + .5) for k in range(3 * n)]
    for (a, b), (c, d) in zip(way, way[1:]):
        line += [(a + (c - a) * k / n + .5, b + (d - b) * k / n + .5) for k in range(n)]
    line += [(way[-1][0] + k / n + .5, way[-1][1] + .5) for k in range(2 * n)]
    line = smooth(smooth(line, 9), 7)
    s = max(0.0, (when - dive) / (1 - dive))
    k = min(len(line) - 2, int(s * (len(line) - 1)))
    f = s * (len(line) - 1) - k
    x, y = (line[k][i] * (1 - f) + line[k + 1][i] * f for i in (0, 1))
    a, b = line[min(len(line) - 1, k + 16)], line[max(0, k - 2)]
    yaw = math.atan2(a[1] - b[1], a[0] - b[0])
    if when >= dive:
        return (x, y, .52), yaw, -.04
    u = when / dive
    u = u * u * (3 - 2 * u)
    mid = SIZE / 2
    turn = -.9 * (1 - u)
    far = 16 * (1 - u) ** 1.3
    start = (mid - 15 * math.cos(turn) * (1 - u) ** .7, mid - 15 * math.sin(turn) * (1 - u) ** .7)
    pos = tuple(start[i] * (1 - u) + (x, y)[i] * u for i in (0, 1))
    return (*pos, .52 + far), turn * (1 - u) ** .5 + yaw * u, -.04 - .84 * (1 - u) ** .8


def view(way, when, width, height):
    pos, yaw, pitch = camera(way, when)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ahead, right, up = (cy * cp, sy * cp, sp), (-sy, cy, 0), (-cy * sp, -sy * sp, cp)
    wide = 1.0
    tall, q = wide * height / width, ONE * 256
    fix = lambda v, s: [round(c * s) for c in v] + [0]
    corner = [a - r * wide + u * tall for a, r, u in zip(ahead, right, up)]
    sun = (.36, -.52, .775)
    return array("i", fix(pos, ONE) + fix(corner, q) + fix(right, q * 2 * wide / width) + fix(up, -q * 2 * tall / height) + fix(sun, ONE) + [SIZE, width])


def frame(seed, when, width, height):
    wall, way = maze(seed)
    return ({0: array("I", sum(wall, [])), 1: array("I", bytes(4 * width * height)), "push": view(way, when, width, height)}, (width // 8, height // 4))


def data(seed=1):
    return (*frame(seed, [.55, 0, .75, .2][seed % 4], 320, 180), None)


def draw(job):
    seed, when, width, height, out = job
    from kernelscope import Kernel
    b, groups = frame(seed, when, width, height)
    r = Kernel(pathlib.Path(__file__).with_suffix(".comp")).simulate(b, groups)
    top = 3200
    heat = [min(1, c / top) for c in r.cost]
    ramp = [(20, 11, 52), (92, 22, 110), (179, 50, 84), (243, 120, 25), (250, 215, 90), (255, 255, 230)]
    def tint(h):
        k = min(4, int(h * 5))
        return [round(a + (b - a) * (h * 5 - k)) for a, b in zip(ramp[k], ramp[k + 1])]
    table = [bytes(tint(i / 255)) for i in range(256)]
    px = r.buffers[1].tobytes()
    rows = []
    for y in range(height):
        row = px[4 * width * y: 4 * width * (y + 1)]
        rows.append(b"".join(row[4 * x: 4 * x + 3] for x in range(width)) + b"".join(table[int(h * 255)] for h in heat[width * y: width * (y + 1)]))
    pathlib.Path(out).write_bytes(b"P6 %d %d 255\n" % (2 * width, height) + b"".join(rows))
    return r.ns


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Left: the picture. Right: how long each pixel took.")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--size", type=int, nargs=2, default=[800, 448])
    a = p.parse_args()
    w, h = a.size
    if w % 8 or h % 4:
        p.error("the width has to be a multiple of 8 and the height a multiple of 4")
    with tempfile.TemporaryDirectory() as d, ProcessPoolExecutor(8) as ex:
        ns = list(ex.map(draw, [(a.seed, k / max(1, a.frames - 1), w, h, f"{d}/{k:04}.ppm") for k in range(a.frames)]))
        half = f"scale={w}:-1:flags=area"
        if a.out.endswith(".gif"):
            half += ",split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "15", "-i", f"{d}/%04d.ppm", "-vf", half, a.out], check=True)
    print(f"{a.out}: {a.frames} frames, {sum(ns) / len(ns) / 1e6:.2f} ms each on one simulated core")
