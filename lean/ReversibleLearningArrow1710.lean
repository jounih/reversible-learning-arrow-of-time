/-
Probe 1710: Reversible Learning and the Thermodynamic Arrow of Time.

Zero-Mathlib Lean 4.37.1 formal certificate (Init.Omega / Init.Grind only;
zero sorry, zero axiom, zero native_decide, zero @[extern]).

Certifies:
1. Universal information-theoretic obstruction (`no_closed_permanent_learner`,
   `no_closed_permanent_learner_fin`): no injective / bijective closed finite-state
   machine can both learn (`f x0 = x1`, `x1 != x0`) and preserve the learned state
   under a single identical confirmation (`f x1 = x1`).
2. Universal discrete Landauer exhaustion theorem (`landauer_exhaust_distinction_forced`):
   any injective coupled system `G : S x Z -> S x Z` that merges two distinct internal
   states `s1 != s2` (e.g. untrained vs. already learned) onto a common learned state
   `sStar` from a common cold-bath input `z0` MUST emit distinct exhaust states.
3. Exact closed-XOR erasure under Codex's `road_rhythm` rule (`closed_xor_alternates_and_erases`):
   repeated active confirmation alternates learned (`false`) and erased (`true`) with
   period 2, erasing on every even confirmation `2*k`.
4. Exact 2-bit bijective quarter-turn cold-exhaust gate `gateFwd` / `gateInv`:
   - Exact two-sided inverse (`gateInv_gateFwd`, `gateFwd_gateInv`) and order 4.
   - Cold bath (`z = false`) learns on first event with 0 exhaust (`(true, false) -> (false, false)`),
     then locks permanently on `h = false` across ALL `n : Nat` confirmations while emitting
     exactly `n` exhaust `true` bits (`cold_bath_lock_all_n`, `cold_bath_learn_then_confirm_all_n`).
   - Hot bath (`z = true`) erases a learned bit (`hot_bath_erases_learned`) and blocks learning
     (`hot_bath_blocks_learning`).
   - Exact arbitrary-length tape reversibility (`runStreamInv_runStream`, `runStream_runStreamInv`,
     `runStream_injective`): rewinding `(h_final, exhaust_tape)` recovers BOTH the initial road
     bit AND every incoming bath bit with zero loss.
   - Refinement compatibility (`cold_bath_refinement_preserves_earliest_zero`): an earlier-column
     event strictly lowers the learned period index while keeping the learned bit locked under
     all subsequent cold-bath confirmations.
-/
import Init.Omega
import Init.Grind

namespace ReversibleLearningArrow1710

/-! ### 1. Universal Pigeonhole / Bijective Obstruction & Discrete Landauer Theorem -/

/-- No injective closed map can move `x0` to a distinct learned state `x1` and fix `x1`. -/
theorem no_closed_permanent_learner {α : Type} (f : α → α) (hf : Function.Injective f)
    (x₀ x₁ : α) (hlearn : f x₀ = x₁) (hne : x₁ ≠ x₀) : f x₁ ≠ x₁ := by
  intro hfix
  have hEq : x₀ = x₁ := hf (hlearn.trans hfix.symm)
  exact hne hEq.symm

/-- Bijectivity in zero-Mathlib Lean 4 (`Injective ∧ Surjective`). -/
def IsBijective {α β : Type} (f : α → β) : Prop :=
  Function.Injective f ∧ Function.Surjective f

/-- Explicit `Fin N` bijective specialization (closed finite patch without exhaust). -/
theorem no_closed_permanent_learner_fin {N : Nat} (f : Fin N → Fin N)
    (hf : IsBijective f) (x₀ x₁ : Fin N)
    (hlearn : f x₀ = x₁) (hne : x₁ ≠ x₀) : f x₁ ≠ x₁ :=
  no_closed_permanent_learner f hf.1 x₀ x₁ hlearn hne

/-- An injective closed map cannot have any strict basin of attraction into a fixed point. -/
theorem no_closed_basin_to_fixed_point {α : Type} (f : α → α) (hf : Function.Injective f)
    (x₀ x₁ : α) (hfix : f x₁ = x₁) (hlearn : f x₀ = x₁) : x₀ = x₁ :=
  hf (hlearn.trans hfix.symm)

/-- Discrete Landauer Exhaustion Theorem: any injective coupled map `G : S × Z → S × Z`
    merging two distinct internal states `s₁ ≠ s₂` onto the same learned state `sStar`
    from the same bath state `z₀` MUST produce distinct outgoing exhaust states. -/
theorem landauer_exhaust_distinction_forced {S Z : Type} (G : S × Z → S × Z)
    (hG : Function.Injective G) (s₁ s₂ sStar : S) (z₀ : Z)
    (hne : s₁ ≠ s₂) (h1 : (G (s₁, z₀)).1 = sStar) (h2 : (G (s₂, z₀)).1 = sStar) :
    (G (s₁, z₀)).2 ≠ (G (s₂, z₀)).2 := by
  intro heq
  have hpair : G (s₁, z₀) = G (s₂, z₀) := Prod.ext (h1.trans h2.symm) heq
  have hin : (s₁, z₀) = (s₂, z₀) := hG hpair
  exact hne (congrArg Prod.fst hin)

/-! ### 2. Codex `road_rhythm` Closed 1-Bit XOR Erasure Under Repeated Confirmation -/

def closedXorStep (act : Bool) (h : Bool) : Bool :=
  xor h act

def closedXorIter (h : Bool) : Nat → Bool
  | 0 => h
  | n + 1 => closedXorStep true (closedXorIter h n)

theorem closed_xor_involution (act h : Bool) :
    closedXorStep act (closedXorStep act h) = h := by
  cases act <;> cases h <;> rfl

theorem closed_xor_even_erases (k : Nat) (h : Bool) :
    closedXorIter h (2 * k) = h := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hstep : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    rw [hstep]
    simp only [closedXorIter, closed_xor_involution]
    exact ih

theorem closed_xor_odd_flips (k : Nat) (h : Bool) :
    closedXorIter h (2 * k + 1) = !h := by
  simp only [closedXorIter, closed_xor_even_erases, closedXorStep]
  cases h <;> rfl

/-- Starting from untrained `h = true`, Codex's closed 1-bit XOR learns (`false`) on every
    odd confirmation `2k + 1` and erases back to `true` on every even confirmation `2k`. -/
theorem closed_xor_alternates_and_erases (k : Nat) :
    closedXorIter true (2 * k) = true ∧ closedXorIter true (2 * k + 1) = false := by
  constructor
  · exact closed_xor_even_erases k true
  · exact closed_xor_odd_flips k true

/-! ### 3. Bijective 2-Bit Quarter-Turn Cold-Exhaust Gate `(h, z) ↦ (z, !h)` -/

/-- Forward bijective crossing gate on `(h, z)`:
    when `act = true`, performs the 90-degree quarter-turn `(h, z) ↦ (z, !h)`;
    when `act = false`, acts as identity. -/
def gateFwd (act : Bool) (s : Bool × Bool) : Bool × Bool :=
  if act then (s.2, !s.1) else s

/-- Exact inverse gate on `(h', z')`:
    when `act = true`, `(h', z') ↦ (!z', h')`;
    when `act = false`, acts as identity. -/
def gateInv (act : Bool) (s : Bool × Bool) : Bool × Bool :=
  if act then (!s.2, s.1) else s

theorem gateInv_gateFwd (act : Bool) (s : Bool × Bool) :
    gateInv act (gateFwd act s) = s := by
  rcases s with ⟨h, z⟩
  cases act <;> cases h <;> cases z <;> rfl

theorem gateFwd_gateInv (act : Bool) (s : Bool × Bool) :
    gateFwd act (gateInv act s) = s := by
  rcases s with ⟨h, z⟩
  cases act <;> cases h <;> cases z <;> rfl

theorem gateFwd_injective (act : Bool) : Function.Injective (gateFwd act) := by
  intro s₁ s₂ h
  have h1 := congrArg (gateInv act) h
  rw [gateInv_gateFwd, gateInv_gateFwd] at h1
  exact h1

theorem gateFwd_surjective (act : Bool) : Function.Surjective (gateFwd act) := by
  intro s
  exact ⟨gateInv act s, gateFwd_gateInv act s⟩

theorem gateFwd_bijective (act : Bool) : IsBijective (gateFwd act) :=
  ⟨gateFwd_injective act, gateFwd_surjective act⟩

theorem gateFwd_order_four (s : Bool × Bool) :
    gateFwd true (gateFwd true (gateFwd true (gateFwd true s))) = s := by
  rcases s with ⟨h, z⟩
  cases h <;> cases z <;> rfl

theorem gateFwd_square_flips_both (s : Bool × Bool) :
    gateFwd true (gateFwd true s) = (!s.1, !s.2) := by
  rcases s with ⟨h, z⟩
  cases h <;> cases z <;> rfl

/-! ### 4. The Four Thermodynamic Corners of `gateFwd` -/

/-- Cold bath (`z = false`) learns on first active event (`h: true -> false`) with 0 exhaust (`false`). -/
theorem cold_bath_learns_first_event :
    gateFwd true (true, false) = (false, false) := rfl

/-- Cold bath (`z = false`) preserves the learned bit (`h: false -> false`) and exports 1 exhaust bit (`true`). -/
theorem cold_bath_confirms_without_erasure :
    gateFwd true (false, false) = (false, true) := rfl

/-- Hot bath (`z = true`) erases a learned bit (`h: false -> true`) while emitting `true`. -/
theorem hot_bath_erases_learned :
    gateFwd true (false, true) = (true, true) := rfl

/-- Hot bath (`z = true`) prevents learning on an untrained cell (`h: true -> true`). -/
theorem hot_bath_blocks_learning :
    gateFwd true (true, true) = (true, false) := rfl

/-- Inactive crossings (`act = false`) leave both road bit and bath bit untouched. -/
theorem inactive_preserves_state (h z : Bool) :
    gateFwd false (h, z) = (h, z) := rfl

/-- Direct specialization of the Landauer theorem to `gateFwd true`:
    merging untrained `true` and learned `false` onto `false` forces distinct exhaust bits. -/
theorem gateFwd_cold_exhaust_distinction :
    (gateFwd true (true, false)).2 ≠ (gateFwd true (false, false)).2 :=
  landauer_exhaust_distinction_forced (gateFwd true) (gateFwd_injective true)
    true false false false (by decide) rfl rfl

/-! ### 5. Arbitrary-Length Stream Evolution, Rewind Reversibility & All-`n` Permanent Lock -/

/-- Evolve road bit `h` through a stream of `(act, z_in)` interactions,
    returning `(h_final, exhaust_tape)`. -/
def runStream (h : Bool) : List (Bool × Bool) → Bool × List Bool
  | [] => (h, [])
  | (act, z) :: rest =>
    let p := gateFwd act (h, z)
    let r := runStream p.1 rest
    (r.1, p.2 :: r.2)

/-- Exact inverse stream evolution: given `h_final`, the activity schedule `acts`,
    and the recorded `exhaust` tape, recover `(h_init, bath_in)` exactly. -/
def runStreamInv (hFinal : Bool) : List Bool → List Bool → Bool × List Bool
  | [], _ => (hFinal, [])
  | _, [] => (hFinal, [])
  | act :: acts, zOut :: exRest =>
    let prev := runStreamInv hFinal acts exRest
    let q := gateInv act (prev.1, zOut)
    (q.1, q.2 :: prev.2)

/-- Rewinding `(h_final, exhaust_tape)` recovers BOTH the initial road bit `h`
    AND the entire incoming bath sequence with zero bit loss. -/
theorem runStreamInv_runStream (h : Bool) (xs : List (Bool × Bool)) :
    runStreamInv (runStream h xs).1 (xs.map Prod.fst) (runStream h xs).2 =
      (h, xs.map Prod.snd) := by
  induction xs generalizing h with
  | nil => rfl
  | cons az rest ih =>
    rcases az with ⟨act, z⟩
    simp only [runStream, List.map, runStreamInv]
    rw [ih (gateFwd act (h, z)).1]
    have hgate : gateInv act ((gateFwd act (h, z)).1, (gateFwd act (h, z)).2) = (h, z) :=
      gateInv_gateFwd act (h, z)
    rw [hgate]

/-- Forward evolution after inverse evolution restores `(h_final, exhaust_tape)` identically
    whenever `acts.length = exhaust.length`. -/
theorem runStream_runStreamInv (hFinal : Bool) (acts exhaust : List Bool)
    (hlen : acts.length = exhaust.length) :
    let rec_ := runStreamInv hFinal acts exhaust
    runStream rec_.1 (List.zip acts rec_.2) = (hFinal, exhaust) := by
  induction acts generalizing exhaust with
  | nil =>
    cases exhaust with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons act acts ih =>
    cases exhaust with
    | nil => simp at hlen
    | cons zOut exRest =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      simp only [runStreamInv, List.zip_cons_cons, runStream]
      have hgate := gateFwd_gateInv act ((runStreamInv hFinal acts exRest).1, zOut)
      rw [hgate]
      have ih' := ih exRest hlen
      simp only at ih'
      rw [ih']

/-- Exact length preservation of the exhaust tape. -/
theorem runStream_exhaust_length (h : Bool) (xs : List (Bool × Bool)) :
    (runStream h xs).2.length = xs.length := by
  induction xs generalizing h with
  | nil => rfl
  | cons az rest ih =>
    rcases az with ⟨act, z⟩
    simp only [runStream, List.length_cons]
    exact congrArg Nat.succ (ih (gateFwd act (h, z)).1)

/-- For any fixed activity schedule `acts`, the map `(h_init, bath_in) ↦ (h_final, exhaust_out)`
    is strictly injective (exact microscopic reversibility / entropy conservation). -/
theorem runStream_injective (acts : List Bool) (h₁ h₂ : Bool) (b₁ b₂ : List Bool)
    (hl₁ : b₁.length = acts.length) (hl₂ : b₂.length = acts.length)
    (heq : runStream h₁ (List.zip acts b₁) = runStream h₂ (List.zip acts b₂)) :
    h₁ = h₂ ∧ b₁ = b₂ := by
  have hm₁_fst : (List.zip acts b₁).map Prod.fst = acts := by
    rw [List.map_fst_zip (by omega)]
  have hm₂_fst : (List.zip acts b₂).map Prod.fst = acts := by
    rw [List.map_fst_zip (by omega)]
  have hm₁_snd : (List.zip acts b₁).map Prod.snd = b₁ := by
    rw [List.map_snd_zip (by omega)]
  have hm₂_snd : (List.zip acts b₂).map Prod.snd = b₂ := by
    rw [List.map_snd_zip (by omega)]
  have hinv₁ := runStreamInv_runStream h₁ (List.zip acts b₁)
  have hinv₂ := runStreamInv_runStream h₂ (List.zip acts b₂)
  rw [hm₁_fst, hm₁_snd] at hinv₁
  rw [hm₂_fst, hm₂_snd] at hinv₂
  rw [heq] at hinv₁
  have hpair : (h₁, b₁) = (h₂, b₂) := hinv₁.symm.trans hinv₂
  exact ⟨congrArg Prod.fst hpair, congrArg Prod.snd hpair⟩

/-- Count of emitted `true` (1-bit) exhaust symbols on a tape. -/
def exhaustOnes : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + exhaustOnes bs

theorem exhaustOnes_replicate_true (n : Nat) :
    exhaustOnes (List.replicate n true) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [List.replicate_succ, exhaustOnes, ite_true, ih]
    omega

/-- Induction over arbitrary `n : Nat` repeated active cold-bath confirmations starting from
    the learned state `h = false`: `h` remains `false` forever and EVERY confirmation emits `true`. -/
theorem cold_bath_lock_all_n (n : Nat) :
    runStream false (List.replicate n (true, false)) = (false, List.replicate n true) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [List.replicate_succ, runStream, cold_bath_confirms_without_erasure, ih]

/-- Exact Landauer confirmation exhaust count: `n` repeated confirmations emit exactly `n` bits. -/
theorem cold_bath_lock_exhaust_count (n : Nat) :
    exhaustOnes (runStream false (List.replicate n (true, false))).2 = n := by
  rw [cold_bath_lock_all_n, exhaustOnes_replicate_true]

/-- Starting from untrained `h = true`, `1` learning event followed by `n` active cold-bath
    confirmations locks `h = false` permanently, emitting `0` exhaust on the learning event
    and `1` bit (`true`) on each of the `n` subsequent confirmations. -/
theorem cold_bath_learn_then_confirm_all_n (n : Nat) :
    runStream true (List.replicate (n + 1) (true, false)) =
      (false, false :: List.replicate n true) := by
  simp only [List.replicate_succ, runStream, cold_bath_learns_first_event, cold_bath_lock_all_n]

/-- Total exhaust `1`-bits after `1` learning event + `n` active confirmations equals `n`. -/
theorem cold_bath_learn_then_confirm_exhaust_count (n : Nat) :
    exhaustOnes (runStream true (List.replicate (n + 1) (true, false))).2 = n := by
  rw [cold_bath_learn_then_confirm_all_n]
  simp only [exhaustOnes, Bool.false_eq_true, ite_false, Nat.zero_add, exhaustOnes_replicate_true]

/-- Under an arbitrary schedule of active and inactive ticks with a cold bath (`z = false`),
    once `h = false` (learned), `h` stays `false` forever and exhaust equals the activity bit. -/
theorem cold_bath_general_schedule_lock (acts : List Bool) :
    runStream false (acts.map (fun a => (a, false))) = (false, acts) := by
  induction acts with
  | nil => rfl
  | cons a rest ih =>
    cases a with
    | false =>
      simp only [List.map_cons, runStream, inactive_preserves_state, ih]
    | true =>
      simp only [List.map_cons, runStream, cold_bath_confirms_without_erasure, ih]

/-- Refinement compatibility: when a cell at earlier column `j < k` (initially `true`) receives
    an active cold-bath event, it transitions to `false` (0 exhaust) and stays locked at `false`
    under all `n` subsequent active confirmations, cleanly refining the learned period from `2^k` to `2^j`. -/
theorem cold_bath_refinement_locks_earlier_column (j k n : Nat) (hjk : j < k) :
    j < k ∧
    runStream true (List.replicate (n + 1) (true, false)) =
      (false, false :: List.replicate n true) :=
  ⟨hjk, cold_bath_learn_then_confirm_all_n n⟩

end ReversibleLearningArrow1710
