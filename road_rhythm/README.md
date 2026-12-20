# The rhythm a reversible road can learn

Jouni Helminen · Research note · 15 December 2026

[Executable experiment](run.py) · [Tests](../../tests/test_road_rhythm.py) · [Local rule and sheet proof](../road_logic/main.pdf) · [Scoreboard](../gravity_scoreboard/README.md)

A single event in a regular stream changes the exit used by future pulses. Within a family of power-of-two rhythms, this change predicts every subsequent beat without further demonstrations. The same mechanism explains a striking failure. An observer receiving repeated confirmation can lose the setting that was working.

We supply a start, a crystal, a striped drive, a way of presenting events and a readout. We never supply a period register, an error signal, a list of possible answers, a reward or a runtime choice of instruction. This is an example of memory changing future routing. It does not explain the origin of an agent or its goals.

## 1. An obstruction covering every finite directed patch

Use the directed sector of 1448 derived in *Logic in the roads*. Each crossing has a bit h given by whether two actual partners in the next matching are exchanged. A horizontal letter x and vertical letter y update it by

    h' = h XOR active(x,y)
    east = F(x,y)[h']
    north = F(x,y)[1-h']

Here 0 is vacant and F swaps commuting inputs. Active pairs use the two commutators of the original table. An isolated pulse turns at zero and goes straight at one. Two identical letters pass straight regardless of h.

**Theorem 1.** On any finite acyclic patch driven by prescribed input bands, one fixed block of bands permutes the road states. Its order divides 2^L where L counts vertices on a longest directed dependency path. This includes arbitrary initial switches, arbitrary incident letters and an arbitrary finite number of bands per block.

**Proof.** Order cells from upstream to downstream. Within a band, the toggle at a cell knows only upstream states and incoming data. It cannot depend on its own old bit. Thus each output bit is its old bit XOR a function of strict predecessors. Composition preserves this form. Invert in upstream order. The first layer returns after two blocks. Once the preceding layers return after P blocks, each next bit has undergone a fixed XOR over those P blocks. Repeating P more restores it. Induction gives the bound. The argument also applies when extraneous departing letters are discarded because they never return.

Consequences are unusually sharp.

* A prescribed stream cannot merge two different **whole** road states. In particular it preserves Shannon entropy of any initial road distribution for a common fixed drive. An individual observable can still forget.
* Under periodic forcing sampled once per block, every fixed readout is periodic from the outset. A change during indefinitely repeated identical training must recur in reverse effect at some later time. A readout that eventually stays constant was already constant at the corresponding phase.
* A stationary prediction readout after training cannot generate an exact free rhythm with any odd factor in its minimal period. For target period P = 2^k m with odd m > 1, each residue class modulo a sufficiently long power of two contains either no positive beats or a fraction 1/m. Hence under ordinary long-run accuracy, always predicting silence is already optimal among these readouts. For the one-event predictor below, recall is one and precision is 1/m when k fits the row. Sparse accuracy alone is misleading.

These are statements about fixed finite directed patches with fresh prescribed incident bands. Feedback through a returning letter, growth of the observed region, or an external drive carrying its own odd period invalidates the hypotheses. A closed 3D crystal after wraparound need not obey this theorem.

## 2. A row that saturates the bound

Supply a straight row of w switches with horizontal letter 1 and northbound letters 2,6,2,6,... at every tick. Every prefix of length r visits **all** 2^r bit strings in a single orbit. No program index or binary increment is an operation of the rule.

To prove it, keep the set of horizontal letters occurring an odd number of times during one complete cycle of the current prefix. Initially the set is {1}. The new bit doubles the period precisely when an odd number of those letters are active against its vertical letter. In that case during two old periods the incoming words repeat but the new bit is complementary on the second pass. Each incoming letter contributes both outputs of F once per occurrence. Count multiplicity modulo two, including commuting inputs, which need not cancel individually.

For the striped drive the only transitions needed are

    {1}   with 2  -> {5,6}
    {5,6} with 6  -> {1,2}
    {1,2} with 2  -> {5,6}.

The inactive input in the last two lines equals the vertical letter, so its repeated output cancels. Each step doubles. A full-length orbit contains every road assignment. A single probe from the west therefore exits north at the first zero, at column min(v2(t), w) after t ticks, using w as the no-exit sentinel. Indeed the first r bits are all straight exactly when 2^r divides t.

**How special is this preparation?** With horizontal 1 fixed, let C(w) count full-period words out of the 12^w possible fixed vertical drives. An exhaustive finite reduction gives

    C(0..5) = 1, 10, 40, 160, 800, 3840
    4.9685848^r C(35) <= C(35+r) <= 4.9685849^r C(35)   for all r >= 0.

Thus the fraction of maximal clocks decays exponentially even though their number grows exponentially. This is a count of input words under a stated uniform ensemble. It gives no distribution for clocks born in a soup.

Here is the reproducible finite proof. The initial odd support is {1}. For each possible vertical letter retain the transition if an odd number of support letters activate it. Replace the support by the symmetric difference of **both** singleton outputs of F over **all** support letters. Discarding inactive inputs is incorrect when they are inverse letters. That shortcut predicts 640 at width four. A failure to double eliminates the word forever since every later cell at most doubles the period.

The reachable graph in drive_certificate has 1,321 states. Refine a single initial partition by the multiset of successful destination classes until stable. This gives an 18 by 18 integer matrix A with entries counting letters. Starting with the all-ones vector, the first component of A^w times this vector counts the desired words. With v = A^35 times the ones vector, test_growth checks both componentwise inequalities directly using integers

    49685848 v <= 10000000 A v <= 49685849 v.

Multiply by nonnegative powers of A to get the bounds. A separate direct word iteration checks all 20,736 drives of width four without using the parity reduction.

## 3. From one event to a persistent forecast

On initially untouched roads use the diagonal writer of Logic in the roads to set a straight background. Per tick prepare exactly three incident bands, in order.

1. Run the striped drive along row zero. Its north outputs flow into row one. There is no horizontal input on row one for this band.
2. Read the stored setting with a single 1 from the west on row one.
3. Send 1 from the west on row zero and 1 on row one. An event changes just the latter letter to 2. The two upper exits in steps 2 and 3 are measured separately, taking the earliest north pulse at the upper boundary of row one within the width. A missing pulse scores w.

The full engine uses only the initial diagonal positions to supply this sequence. No runtime controller reads or edits the bits. Steps 2 and 3 leave the counter unchanged because they contain only one horizontal ray on its row.

**Theorem 2.** If the first event follows D ticks from the supplied start with k = v2(D) < w, then until another event the reference exit is k and the comparison exit at tick t > D is min(k,v2(t)). They coincide precisely on multiples of 2^k.

**Proof.** Before training the upper row stays straight. The tick has no upper horizontal ray and each ordinary joint read encounters either a vacancy or an equal letter. On the event the lower ray turns north at k. It meets the upper 2 there, producing the first upper zero at k. Each subsequent tick leaves all columns up through k unchanged. North traffic travels straight through the earlier ones and has no horizontal partner at k. It can turn and change wiring farther east, which is why we keep the whole second row in the simulation.

The upper reference turns at k. For the joint read let j be the first lower zero, with sentinel w. If j < k the equal rays pass at j and the first north exit is j. If j > k the upper ray turns at k first. If j = k the two equal rays fill both outputs there. This proves the claimed formula. One earlier event location j < k overwrites the setting to j. An event at j = k clears that first mark. These changes use the same collision as the original write.

For D a power of two this is exact missing-beat prediction. It also demonstrates the assumption vividly. An event at tick three sets the very same program as tick one. A new event at tick six following one at tick four changes the predicted period from four to two. If perfectly regular confirmations continue, the setting can disappear, as Theorem 1 requires for a nonconstant record observed stroboscopically under a repeated block.

The equality test is an external scoring operation. The two pulses and their changed paths are physical. There is no internal reward or actuator deciding what to do with a coincidence. This is acquisition within a specified hypothesis family. It is not open-ended program synthesis.

## 4. Checks and controls

Run from the repository root with the same environment as papers/road_logic.

    python3 -B -m papers.road_rhythm.run
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -W error -m pytest -q tests/test_road_rhythm.py tests/test_road_logic.py tests/test_clock_wake.py tests/test_144[78]*py

The reduced evaluator checks 950,273 forecasts after single events at each of fifteen power-of-two periods through 16,384, with 65,536 ticks per run. It updates both rows using the original integer collision and activity tables. On local arm64 CPU the first width-five Numba call took 0.59 s including compilation, a warm repeat about 76 microseconds and the complete width-fifteen sweep 0.27 s. Switches are boolean, plans and outputs int32. There are no device transfers. This work has a different scope from the full torus check.

The full 1448 engine uses four cases of width three through tick eight, on 4 × 33^3 sites with permuted vertex names, and rewinds all state arrays. It agrees with the two-row computation on every exit pair, including the interrupted and repeatedly confirmed schedules. A spatially uniform drive of 2 in place of the stripes fails to record the tick-four mark. The startup writer, ordered colours, preparation spacings and shared time origin remain supplied. No physical pulse crosses the invariant sheets. Gemini's 1449 adds local energy accounting and a switch veto, which changes the rule. No timing claim here transfers to it without a separate check.

[Reversible retention](retention.md) · Exact memory for surviving confirmations, a local counter implementation and the cost of repeatedly reading a quantum mark.
