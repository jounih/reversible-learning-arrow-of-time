# Reversible Learning, Cold-Exhaust Arrow of Time, and Optimal Finite-Horizon Memory

**Author:** Jouni Helminen

Exact theorems, executable reversible simulations, and standalone zero-Mathlib Lean 4.37.1 proofs establishing the relationship between **permanent learning**, **bijective dynamics**, and the **arrow of time**:

1. **No Closed Permanent Learner (Impossibility Theorem):** In any finite closed bijective system driven by repeated confirmations, every state necessarily returns to its original wiring (in the `road_rhythm` reversible switch network, after a power-of-two number of repetitions), erasing learned programs under repeated confirmation.
2. **Bijective Cold-Exhaust Escape (`Probe 1710`):** Coupling the active switch gate to a fresh cold exhaust register via the reversible involution $(h', z') = (z, 1 - h)$ achieves **100.00% permanent retention** across 4,096 ticks and repeated confirmations with **0-bit exact rewind** across 147,480 state bits, exact joint entropy conservation ($0.0$ error), and exact $1 - q$ retention curve as exhaust coldness degrades.
3. **Exact Finite-Horizon Reversible Memory Law (`road_rhythm/retention.md`):** Without discarding bits to an external exhaust, exact horizon-$T$ monotone rhythm learning requires strictly $\frac{1}{2} (\log_2 T)^2$ internal reversible bits at leading order — specifically **48 bits** (`194,591,768,192,733` states) for $T = 4,096$ ticks and **641 bits** for $T = 2^{40}$.

## Standalone Zero-Mathlib Lean 4.37.1 Verification

All 32 core theorems are machine-checked from first principles in [`lean/ReversibleLearningArrow1710.lean`](lean/ReversibleLearningArrow1710.lean) (zero Mathlib, zero `sorry`, zero custom axioms, zero `native_decide`):

```bash
lean -DwarningAsError=true lean/ReversibleLearningArrow1710.lean
```

## License

MIT.
