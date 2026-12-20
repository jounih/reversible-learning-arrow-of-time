"""Exact reversible memory costs for learning the first marked dyadic exit."""

import numpy as np
from numba import njit
from .run import F, active


def address(t, w):
    return min(w, (t & -t).bit_length() - 1)


def dimensions(ticks, w):
    """Exact minimal dimensions per exit after t inputs, incl. untrained."""
    d = [0] * w + [1]
    for t in range(1, ticks + 1):
        j = address(t, w)
        d[j] = sum(d[j:])
    return d


def dyadic(levels):
    """Exact integer doubling for 2**levels ticks, final tick a sentinel."""
    transfer = np.eye(1, dtype=object)
    for _ in range(levels):
        size = len(transfer) + 1
        row = np.eye(size, dtype=object)
        row[:-1, :-1] = transfer
        # Previous sentinel becomes an ordinary column. Higher states also
        # feed all lower columns, identically to the old sentinel.
        row[:-2, -1] = transfer[:-1, -1]
        temp = row.copy()
        temp[-2, -1] = 1
        transfer = row @ temp
    return transfer[:, -1].tolist()


def periods(ticks, w):
    """One spare state beyond the number of possible writes at each exit."""
    return np.array(
        [1 + (ticks >> j) - (ticks >> (j + 1)) for j in range(w)], dtype=np.int64
    )


@njit
def counter_row(events, mod, gate, fire):
    w = len(mod)
    bottom = np.ones(w, np.int64)
    top = np.zeros(w, np.int64)
    reads = np.full((len(events), 2), w, np.int64)
    for t in range(len(events)):
        for step in range(3):
            a = int(step != 1)
            b = 0 if step == 0 else 1 + int(step == 2 and events[t])
            for i in range(w):
                y = 2 + 4 * (i % 2) if step == 0 else 0
                bottom[i] ^= int(fire[a, y])
                a, y = gate[a, y, bottom[i]], gate[a, y, 1 - bottom[i]]
                if fire[b, y]:
                    top[i] += 1
                    if top[i] == mod[i]:
                        top[i] = 0
                h = int(top[i] == 0)
                b, y = gate[b, y, h], gate[b, y, 1 - h]
                if step and y and reads[t, step - 1] == w:
                    reads[t, step - 1] = i
    return reads, top


def run(events, w, mod=None):
    if mod is None:
        mod = periods(len(events), w)
    return counter_row(np.asarray(events, bool), mod, F, active)


def permutation_model(ticks, w):
    """Small reference only. Complete the reachable append maps to permutations."""
    words = {()}
    partial = [{} for _ in range(w + 1)]
    for t in range(1, ticks + 1):
        j = address(t, w)
        for word in words:
            target = word + (j,) if j < w and (not word or j <= word[-1]) else word
            partial[j][word] = target
        words.update(partial[j].values())
    for rule in partial:
        assert len(set(rule.values())) == len(rule)
        missing = sorted(words - rule.keys())
        free = sorted(words - set(rule.values()))
        rule.update(zip(missing, free, strict=True))
    return words, partial


def phase_code(ticks, dim, seed=0):
    """Fixed phases after design. All possible final interrogation times via FFT."""
    labels = np.random.default_rng(seed).integers(ticks + 1, size=dim)
    counts = np.bincount(labels, minlength=ticks + 1)
    errors = abs(np.fft.fft(counts)[1:] / dim) ** 2
    return np.exp(-2j * np.pi * labels / (ticks + 1)), errors


def monitored(phases, ticks):
    """Independent small reference for the unnormalized all-success state."""
    state = np.ones(len(phases), complex) / np.sqrt(len(phases))
    survival = [1.0]
    for _ in range(ticks):
        state *= phases
        state -= state.mean()
        survival.append(float(np.vdot(state, state).real))
    return np.array(survival)
