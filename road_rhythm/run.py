"""A divider, writable first exit and coincidence experiment in rule 1448."""

from time import perf_counter
import numpy as np
from numba import njit
from papers.clock_wake.run import (
    engine,
    advance,
    rewind,
    same,
    site,
    crystal,
    U,
    V,
    F,
    active,
)
from papers.road_logic.run import load


def bands(w, ticks, marks, quiet=False):
    """Every tick has the same three bands. Only the event letter varies."""
    for t in range(1, ticks + 1):
        yield [(0, 0, 1)] + [(1, i, 2 if quiet or i % 2 == 0 else 6) for i in range(w)]
        yield [(0, 1, 1)]
        yield [(0, 0, 1), (0, 1, 2 if t in marks else 1)]


def full(w, ticks, marks, seed=None, quiet=False):
    if w < 1 or ticks < 1 or any(d < 1 or d > ticks for d in marks):
        raise ValueError
    s = 2
    n = s + 3 * ticks + w + 4
    x = np.zeros(4 * n**3, np.int32)
    z = site(n, np.arange(n)[:, None] * (V - U) - s * U)
    x[z], x[z + 1] = 1, 2
    for d, row in enumerate(bands(w, ticks, marks, quiet), 1):
        for cmd in row:
            load(x, n, s, d, *cmd)
    st = x, *crystal(n)
    perm = np.arange(len(x), dtype=np.int32)
    if seed is not None:
        perm = np.random.default_rng(seed).permutation(perm)
        st = engine._load_p1447().relabel_state(st, perm)
    start = st
    ports = perm[site(n, np.arange(w)[:, None] * U + 2 * V) + 1]
    first = np.full((ticks, 2), w, dtype=int)
    for beat in range(1, n + 1):
        st = advance(st)
        for i in np.flatnonzero(st[0][ports]):
            d = beat - s - i - 2
            if 1 <= d <= 3 * ticks and d % 3 != 1:
                idx = (d - 1) // 3, (d - 2) % 3
                first[idx] = min(i, first[idx])
    for _ in range(n):
        st = rewind(st)
    assert same(st, start)
    return first


@njit
def sheet(width, ticks, events, drives, gate, fire):
    """Exact causal rectangle, including the live traffic to the right of the mark."""
    roads = np.ones((2, width), np.bool_)
    first = np.full((ticks, 2), width, np.int32)
    for t in range(ticks):
        for step in range(3):
            a = int(step != 1)
            b = 0 if step == 0 else 1 + int(step == 2 and events[t])
            for i in range(width):
                y = drives[i] if step == 0 else 0
                roads[0, i] ^= fire[a, y]
                a, y = gate[a, y, roads[0, i] * 1], gate[a, y, 1 - roads[0, i]]
                roads[1, i] ^= fire[b, y]
                b, y = gate[b, y, roads[1, i] * 1], gate[b, y, 1 - roads[1, i]]
                if step and y and first[t, step - 1] == width:
                    first[t, step - 1] = i
    return first


def trace(w, ticks, marks, quiet=False):
    ev = np.zeros(ticks, np.bool_)
    for d in marks:
        if not 1 <= d <= ticks:
            raise ValueError
        ev[d - 1] = True
    drive = np.resize(np.array([2, 2 if quiet else 6], np.int32), w)
    return sheet(w, ticks, ev, drive, F, active)


def sweep(w):
    ticks = 2 ** (w + 1)
    t = np.arange(1, ticks + 1)
    for k in range(w):
        period = 2**k
        r = trace(w, ticks, {period})
        past = r[period:]
        assert (past[:, 0] == k).all()
        assert np.array_equal(past[:, 0] == past[:, 1], t[period:] % period == 0)
    return w * ticks - (2**w - 1)


if __name__ == "__main__":
    for w in (5, 5, 15):
        t0 = perf_counter()
        print(w, sweep(w), perf_counter() - t0)


def drive_certificate():
    """All reachable odd output supports and legal next letters, for fixed incident 1."""
    todo = [(1,)]
    graph = {}
    while todo:
        support = todo.pop()
        if support in graph:
            continue
        choices = {}
        for y in range(1, 13):
            odd = [x for x in support if active[x, y]]
            if len(odd) % 2:
                out = set()
                for x in support:
                    for z in F[x, y]:
                        out.symmetric_difference_update([int(z)])
                target = tuple(sorted(out))
                choices[y] = target
                todo.append(target)
        graph[support] = choices
    return graph


def quotient(graph):
    """Coarsest refinement by outgoing legal letter counts."""
    classes = dict.fromkeys(graph, 0)
    while True:
        types = {}
        nxt = {}
        for s, edges in graph.items():
            key = (classes[s], tuple(sorted(classes[v] for v in edges.values())))
            nxt[s] = types.setdefault(key, len(types))
        if nxt == classes:
            break
        classes = nxt
    a = np.zeros((len(types), len(types)), np.int64)
    for (_, dest), i in types.items():
        for j in dest:
            a[i, j] += 1
    return a
