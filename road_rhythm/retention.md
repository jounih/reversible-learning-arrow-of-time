# How much history must a reversible learner keep?

[Original road](README.md) · [Code](retention.py) · [Tests](../../tests/test_road_retention.py) · [Collision memory](../quantum_load/collision_memory.md)

Repeated confirmation does not require one new bit of entropy per confirmation.
The resource depends on what must be readable, how often, and where discarded
distinctions can go.

## Audit of Gemini's Probe 1710

I ran the in-progress Python file, checked the ensemble independently and
compiled the Lean source with Lean 4.37.1. The initial assertion of three
remaining road bits at tick one failed. The updated script correctly uses
an inequality and passed all four suites. For all 16 upper rows initially
uniform, confirming period one, I get H(roads)=1.875, H(tape)=2.875,
H(joint)=4 at tick one. Downstream collisions also write. At tick 16
these numbers are 0,4,4. Counting emitted ones would give a different answer.

The active gate (h,z) → (z,1−h) is reversible. It works with a fresh zero.
The ordinary swap (h,z) → (z,h) gives identical future roads and emits a
zero on every cold confirmation of a locked bit. Thus even the choice
of which symbol appears is conventional. A deterministic repeated one
has zero entropy. For initially unbiased h the first cold reset really
does export a bit. No Hamiltonian, bath temperature or tape reset cycle
has been specified, so heat in joules cannot be inferred.

Conditional on a fresh independent bit at an active gate, P(h'=0)=1−q.
This is per hit. Surviving n independent active resets without a miss
has probability (1−q)^n. Inactive ticks are different. For the equal-prior
binary experiment with an initially fair switch, no event leaves it fair
and an active reset gives Bernoulli(q). The information is

    H₂(1/4+q/2) − (1+H₂(q))/2 ≤ (1−H₂(q))/2.

A clean initial h=1 instead yields H₂((1−q)/2)−H₂(q)/2, still 0.3113
bits at q=1/2. The clean register itself supplied order. The divider's
first exit has dyadic timing. It does not by itself compute wavelet
coefficients or establish a scale-invariant metric.

## Exact finite-horizon memory theorem

Give the learner the divider address j=min(v₂(t),w) and an event flag at
each tick. Starting with k=w, an event changes k to min(k,j), silence
leaves it alone. Require exact k after every prefix through T, including
the last update. For each given input the learner must permute its own
states, or evolve unitarily with perfectly distinguishable outputs.
No discarded outputs are available as storage. This is a driven reversible
memory. The divider, event source and their past inputs are outside the
count. It solves the monotone refinement task, not arbitrary forgetting.

Start d=(0,...,0,1). On each tick replace just

    d[j] ← sum(d[j:]).

**The exact minimum dimension is sum(d) at T.** For the lower bound count
reachable states in each exit sector, or take the dimension of their span.
Silence preserves those dimensions. A common event maps every sector
k≥j injectively into sector j. These input spaces are orthogonal in the
quantum case because the current answer is perfectly readable. This gives
the recurrence even with time-dependent gates.

For equality store the weakly decreasing word of successive record lows,
including ties. Append j on an event iff j<w and j≤the current last letter,
with empty last letter w. Otherwise do nothing. An appended word ends at j
and an unchanged word on this event ends below j. Hence the map is injective.
The reachable words are exactly the distinct weakly decreasing subsequences
of the divider addresses with sentinels deleted. Every old word ending at
j can also be formed by appending j now to its shorter prefix. Thus the
counts satisfy the lower recurrence with equality. For each j take the
union of the prescribed maps over all its occurrences through T. This is
one consistent partial injection, extendible by matching unused domain
and image states. This proves existence of fixed permutations, even for
coherent inputs retained as controls. It does not price the permutation
circuit. No append rule is promised after the allocated horizon.

For T=4096,w=12 this gives 194591768192733 states, exactly **48 bits**.
The program constructs optimal permutations on small horizons and checks
all reachable transitions. At scale it counts exactly without listing
the words. The divider sequence before the sentinel doubles as
W_{r+1}=W_r,r,W_r. Compose its integer transfer matrices instead of
visiting ticks. For T=2^40 at width 40 the answer is 641 bits.

## A local construction and its growth law

Keep the actual two-row collision table. Replace each upper toggle by
a counter increment modulo 1+N_j on active input, straight iff zero,
where N_j=⌊T/2^j⌋−⌊T/2^(j+1)⌋. For a prescribed band the update is
triangular in upstream order, hence reversible by subtraction. While
j is at or before the first mark, there is no horizontal interference
from earlier turns during the striped drive. Only events addressed to j
can increment it. It cannot wrap while relevant. Once a lower mark
exists, downstream counters can wrap harmlessly. The two read exits
are the previous k and min(k,j). This uses the original rule's active
table and a modified road register, not the unmodified 1448 torus.

Separate binary registers need 78 bits for the 4096-tick example.
With fixed capacities, events every tick make the first counter wrap
on tick 4097. The next reference visibly fails. This is a finite
reversible alternative to supplying a fresh tape and respects recurrence.

For T=2^w this construction uses w(w+1)/2 bits. Conversely split the
horizon into w consecutive blocks of length at least floor(T/w). In block
order assign descending addresses w−1 through 0. Independently select
any multiplicity from zero through the number of occurrences of that
address in its block. These words are distinguishable in the exact count.
Each address j occurs at least floor(floor(T/w)/2^(j+1)) times in its
block. Summing log₂ of one plus these bounds gives at least
w(w−1)/2 − w log₂(2w) bits. Thus the leading cost is **½ log₂² T**.

## Quantum interrogation changes the problem

Take just one repeatedly confirmed mark. Initialize a D-dimensional
register in the flat superposition b. Apply the same diagonal unitary U
at each hit. The blank test projects onto b. If asked once after t hits,
the error is |⟨b,U^t b⟩|². A fixed 256-state example generated once with
seed zero has worst error 0.034067 over all 4096 possible query times.
The FFT evaluates all times and direct powers check selected entries.
There is no runtime randomness. The phase precision and gate description
are extra resources. These figures concern one mark, not the full divider.

More generally choose independent uniform (T+1)st roots for the diagonal
at design time. Each nonzero power through T has mean zero. Hoeffding on
real and imaginary parts and a union bound give failure probability at
most 4T exp(−D ε/4) for worst error exceeding ε. Conversely put the D
eigenphases of powers 0 through T into eight bins per angle. If T≥8^D
two powers share a box. Their difference has return probability at least
1/2 because every cosine is at least 1/√2. For fixed tolerance below 1/2
the required dimension is therefore Θ(log T) in this repeated-unitary
one-query task.

Now demand a correct report after **every** hit. Use the same projective
test, P=I−bb† and A=PU. The probability of no miss through t is
s_t=‖A^t b‖². Since bb†=I−AA†,

    Σ_{t=0}^T s_t = D − tr(A^(T+1) (A†)^(T+1)) ≤ D.

Thus D≥1+T s_T. A cycle of D mutually orthogonal states attains D−1
perfect confirmed reports. This is the same telescoping mechanism as
our single-channel collision budget and a finite form of monitored
[quantum recurrence](https://arxiv.org/abs/1202.3903). For the very same
256 phases, s_4096 is only 0.002832. Reporting changes the dynamics.
This result assumes a fixed projective test without feedback or resets.
The external measurement records are not a closed thermodynamic model.

## Reproduction

Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -W error -m pytest -q tests/test_road_retention.py tests/test_road_rhythm.py`.
On M1 Max CPU, warm best of three batches of three calls, exact Python
integer doubling took 0.47 ms versus 28.8 ms for the direct count at
65,536 ticks. The Numba 12-column 4096-tick local run took 0.98 ms
after compilation. No accelerator transfers. Tests include all 1024
ten-tick event streams, refinement, wraparound and an eight-state
unitary saturating the monitored bound.
