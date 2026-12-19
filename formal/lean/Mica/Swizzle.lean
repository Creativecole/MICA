import Mica.Layout

namespace Mica.Swizzle

/-- Linear GF(2) perturbation term of an XOR swizzle: `((x >>> shift) &&& ((1 <<< bits) - 1)) <<< base`. -/
def swizzleTerm (bits base shift : Nat) (x : Nat) : Nat :=
  ((x >>> shift) &&& ((1 <<< bits) - 1)) <<< base

/-- Bitwise XOR swizzle permutation matching `python/mica/layout.py`. -/
def swizzle (bits base shift : Nat) (x : Nat) : Nat :=
  if bits = 0 then x else x ^^^ swizzleTerm bits base shift x

/-- `n`-fold composition of `swizzleTerm`. -/
def swizzleIter (bits base shift : Nat) : Nat → Nat → Nat
  | 0, x => x
  | n + 1, x => swizzleIter bits base shift n (swizzleTerm bits base shift x)

/-- Truncated Neumann series `y ^^^ T y ^^^ ... ^^^ T^(n-1) y` over GF(2). -/
def swizzleInvAux (bits base shift : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, cur => cur ^^^ swizzleInvAux bits base shift n (swizzleTerm bits base shift cur)

/-- Exact inverse of `swizzle bits base shift` for all `bits = 0 ∨ base ≠ shift`
(both disjoint and overlapping bit windows). -/
def swizzleInv (bits base shift : Nat) (y : Nat) : Nat :=
  if bits = 0 then y else swizzleInvAux bits base shift (bits + 1) y

theorem testBit_one_shiftLeft_sub_one (bits i : Nat) :
    ((1 <<< bits) - 1).testBit i = decide (i < bits) := by
  rw [Nat.shiftLeft_eq, Nat.one_mul]
  exact Nat.testBit_two_pow_sub_one bits i

theorem swizzleTerm_testBit (bits base shift x k : Nat) :
    (swizzleTerm bits base shift x).testBit k =
      (decide (base ≤ k ∧ k < base + bits) && x.testBit (k - base + shift)) := by
  unfold swizzleTerm
  rw [Nat.testBit_shiftLeft, Nat.testBit_and, Nat.testBit_shiftRight,
      testBit_one_shiftLeft_sub_one]
  by_cases h1 : base ≤ k
  · by_cases h2 : k < base + bits
    · have hlt : k - base < bits := by omega
      have hadd : shift + (k - base) = k - base + shift := Nat.add_comm ..
      simp [h1, h2, hlt, hadd]
    · have hge : ¬ (k - base < bits) := by omega
      simp [h1, h2, hge]
  · simp [h1]

theorem swizzle_eq_xor_term (bits base shift x : Nat) :
    swizzle bits base shift x = x ^^^ swizzleTerm bits base shift x := by
  unfold swizzle
  split
  · next h =>
      subst h
      apply Nat.eq_of_testBit_eq
      intro k
      rw [Nat.testBit_xor, swizzleTerm_testBit]
      by_cases hbk : base ≤ k
      · have hnot : ¬ (k < base) := by omega
        simp [hbk, hnot]
      · simp [hbk]
  · rfl

theorem swizzleTerm_xor (bits base shift a b : Nat) :
    swizzleTerm bits base shift (a ^^^ b) =
      swizzleTerm bits base shift a ^^^ swizzleTerm bits base shift b := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_xor, swizzleTerm_testBit, swizzleTerm_testBit, swizzleTerm_testBit,
      Nat.testBit_xor]
  cases decide (base ≤ k ∧ k < base + bits) <;> simp

theorem swizzleTerm_zero (bits base shift : Nat) :
    swizzleTerm bits base shift 0 = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [swizzleTerm_testBit]
  simp

theorem swizzleIter_succ_left (bits base shift : Nat) :
    ∀ (n x : Nat),
      swizzleIter bits base shift (n + 1) x =
        swizzleTerm bits base shift (swizzleIter bits base shift n x) := by
  intro n
  induction n with
  | zero => intro x; rfl
  | succ m ih =>
      intro x
      change swizzleIter bits base shift (m + 1) (swizzleTerm bits base shift x) =
        swizzleTerm bits base shift (swizzleIter bits base shift (m + 1) x)
      rw [ih (swizzleTerm bits base shift x)]
      rfl

theorem swizzleIter_bound_lt {bits base shift : Nat} (hlt : base < shift) :
    ∀ (n x k : Nat),
      (swizzleIter bits base shift (n + 1) x).testBit k = true →
      base ≤ k ∧ k + n * (shift - base) < base + bits := by
  intro n
  induction n with
  | zero =>
      intro x k hbit
      rw [swizzleIter_succ_left, swizzleTerm_testBit] at hbit
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hbit
      exact ⟨hbit.1.1, by omega⟩
  | succ m ih =>
      intro x k hbit
      rw [swizzleIter_succ_left, swizzleTerm_testBit] at hbit
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hbit
      rcases hbit with ⟨⟨hbk, _⟩, hprev⟩
      have hih := ih x (k - base + shift) hprev
      rcases hih with ⟨_, hupper⟩
      have hstep : k - base + shift = k + (shift - base) := by omega
      rw [hstep] at hupper
      have hmul : (m + 1) * (shift - base) = (shift - base) + m * (shift - base) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
      exact ⟨hbk, by omega⟩

theorem swizzleIter_bound_gt {bits base shift : Nat} (hgt : shift < base) :
    ∀ (n x k : Nat),
      (swizzleIter bits base shift (n + 1) x).testBit k = true →
      base + n * (base - shift) ≤ k ∧ k < base + bits := by
  intro n
  induction n with
  | zero =>
      intro x k hbit
      rw [swizzleIter_succ_left, swizzleTerm_testBit] at hbit
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hbit
      exact ⟨by omega, hbit.1.2⟩
  | succ m ih =>
      intro x k hbit
      rw [swizzleIter_succ_left, swizzleTerm_testBit] at hbit
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hbit
      rcases hbit with ⟨⟨hbk, hklt⟩, hprev⟩
      have hih := ih x (k - base + shift) hprev
      rcases hih with ⟨hlower, _⟩
      have hmul : (m + 1) * (base - shift) = (base - shift) + m * (base - shift) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
      exact ⟨by omega, hklt⟩

theorem swizzleIter_nilpotent {bits base shift : Nat} (hne : base ≠ shift) (x : Nat) :
    swizzleIter bits base shift (bits + 1) x = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  simp only [Nat.zero_testBit]
  cases hbit : (swizzleIter bits base shift (bits + 1) x).testBit k
  · rfl
  · exfalso
    rcases Nat.lt_trichotomy base shift with hlt | heq | hgt
    · have hb := swizzleIter_bound_lt hlt bits x k hbit
      have hge1 : 1 ≤ shift - base := by omega
      have hmul : bits * 1 ≤ bits * (shift - base) := Nat.mul_le_mul_left bits hge1
      omega
    · exact hne heq
    · have hb := swizzleIter_bound_gt hgt bits x k hbit
      have hge1 : 1 ≤ base - shift := by omega
      have hmul : bits * 1 ≤ bits * (base - shift) := Nat.mul_le_mul_left bits hge1
      omega

theorem swizzleInvAux_xor (bits base shift : Nat) :
    ∀ (n a b : Nat),
      swizzleInvAux bits base shift n (a ^^^ b) =
        swizzleInvAux bits base shift n a ^^^ swizzleInvAux bits base shift n b := by
  intro n
  induction n with
  | zero => intro a b; simp [swizzleInvAux]
  | succ m ih =>
      intro a b
      simp only [swizzleInvAux, swizzleTerm_xor, ih]
      apply Nat.eq_of_testBit_eq
      intro k
      simp only [Nat.testBit_xor]
      cases a.testBit k <;> cases b.testBit k <;>
        cases (swizzleInvAux bits base shift m (swizzleTerm bits base shift a)).testBit k <;>
        cases (swizzleInvAux bits base shift m (swizzleTerm bits base shift b)).testBit k <;>
        rfl

theorem swizzleTerm_swizzleInvAux (bits base shift : Nat) :
    ∀ (n y : Nat),
      swizzleTerm bits base shift (swizzleInvAux bits base shift n y) =
        swizzleInvAux bits base shift n (swizzleTerm bits base shift y) := by
  intro n
  induction n with
  | zero => intro y; simp [swizzleInvAux, swizzleTerm_zero]
  | succ m ih =>
      intro y
      simp only [swizzleInvAux, swizzleTerm_xor, ih]

theorem swizzleInvAux_swizzle (bits base shift : Nat) :
    ∀ (n x : Nat),
      swizzleInvAux bits base shift n (x ^^^ swizzleTerm bits base shift x) =
        x ^^^ swizzleIter bits base shift n x := by
  intro n
  induction n with
  | zero =>
      intro x
      simp [swizzleInvAux, swizzleIter]
  | succ m ih =>
      intro x
      simp only [swizzleInvAux, swizzleTerm_xor]
      rw [ih (swizzleTerm bits base shift x)]
      change (x ^^^ swizzleTerm bits base shift x) ^^^
          (swizzleTerm bits base shift x ^^^ swizzleIter bits base shift (m + 1) x) =
        x ^^^ swizzleIter bits base shift (m + 1) x
      apply Nat.eq_of_testBit_eq
      intro k
      simp only [Nat.testBit_xor]
      cases x.testBit k <;>
        cases (swizzleTerm bits base shift x).testBit k <;>
        cases (swizzleIter bits base shift (m + 1) x).testBit k <;>
        rfl

theorem swizzle_zero_bits (base shift x : Nat) :
    swizzle 0 base shift x = x := by
  simp [swizzle]

theorem swizzleTerm_disjoint_zero {bits base shift : Nat}
    (hdisj : base + bits ≤ shift ∨ shift + bits ≤ base) (x : Nat) :
    swizzleTerm bits base shift (swizzleTerm bits base shift x) = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [swizzleTerm_testBit, swizzleTerm_testBit, Nat.zero_testBit]
  by_cases h1 : base ≤ k ∧ k < base + bits
  · have h2 : ¬ (base ≤ k - base + shift ∧ k - base + shift < base + bits) := by
      rcases hdisj with hle | hge <;> omega
    simp [h1, h2]
  · simp [h1]

theorem swizzle_involution_of_disjoint {bits base shift : Nat}
    (h : bits = 0 ∨ base + bits ≤ shift ∨ shift + bits ≤ base) (x : Nat) :
    swizzle bits base shift (swizzle bits base shift x) = x := by
  rcases h with rfl | hdisj
  · simp [swizzle]
  · rw [swizzle_eq_xor_term, swizzle_eq_xor_term, swizzleTerm_xor,
        swizzleTerm_disjoint_zero hdisj, Nat.xor_zero]
    rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem swizzle_not_involution_when_overlapping :
    swizzle 2 1 2 (swizzle 2 1 2 8) ≠ 8 := by
  decide

theorem swizzle_left_inv {bits base shift : Nat}
    (h : bits = 0 ∨ base ≠ shift) (x : Nat) :
    swizzleInv bits base shift (swizzle bits base shift x) = x := by
  rcases h with rfl | hne
  · simp [swizzle, swizzleInv]
  · by_cases hb : bits = 0
    · subst hb; simp [swizzle, swizzleInv]
    · unfold swizzleInv
      simp only [hb, ↓reduceIte]
      rw [swizzle_eq_xor_term, swizzleInvAux_swizzle, swizzleIter_nilpotent hne, Nat.xor_zero]

theorem swizzle_right_inv {bits base shift : Nat}
    (h : bits = 0 ∨ base ≠ shift) (y : Nat) :
    swizzle bits base shift (swizzleInv bits base shift y) = y := by
  rcases h with rfl | hne
  · simp [swizzle, swizzleInv]
  · by_cases hb : bits = 0
    · subst hb; simp [swizzle, swizzleInv]
    · unfold swizzleInv
      simp only [hb, ↓reduceIte]
      rw [swizzle_eq_xor_term, swizzleTerm_swizzleInvAux, ← swizzleInvAux_xor,
          swizzleInvAux_swizzle, swizzleIter_nilpotent hne, Nat.xor_zero]

theorem swizzle_injective_of_ne {bits base shift x y : Nat}
    (h : bits = 0 ∨ base ≠ shift)
    (heq : swizzle bits base shift x = swizzle bits base shift y) :
    x = y := by
  have hinv := congrArg (swizzleInv bits base shift) heq
  rw [swizzle_left_inv h, swizzle_left_inv h] at hinv
  exact hinv

theorem dvd_two_pow_iff_testBit_false (k n : Nat) :
    2 ^ k ∣ n ↔ ∀ i, i < k → n.testBit i = false := by
  rw [Nat.dvd_iff_mod_eq_zero]
  constructor
  · intro hmod i hi
    have h := congrArg (fun m => m.testBit i) hmod
    rw [Nat.testBit_mod_two_pow, Nat.zero_testBit] at h
    simp [hi] at h
    exact h
  · intro hbits
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow, Nat.zero_testBit]
    by_cases hi : i < k
    · simp [hi, hbits i hi]
    · simp [hi]

theorem swizzle_preserves_alignment {bits base shift k x : Nat}
    (h : bits = 0 ∨ k ≤ base)
    (hdvd : 2 ^ k ∣ x) :
    2 ^ k ∣ swizzle bits base shift x := by
  rcases h with rfl | hle
  · simpa [swizzle] using hdvd
  · rw [dvd_two_pow_iff_testBit_false] at hdvd ⊢
    intro i hi
    rw [swizzle_eq_xor_term, Nat.testBit_xor, swizzleTerm_testBit, hdvd i hi]
    have hnot : ¬ (base ≤ i ∧ i < base + bits) := by omega
    simp [hnot]

theorem swizzle_erases_bits_when_eq {bits base : Nat} (hbits : bits > 0) :
    ∃ x y, x ≠ y ∧ swizzle bits base base x = swizzle bits base base y := by
  refine ⟨0, 1 <<< base, ?_, ?_⟩
  · intro heq
    have hpos : 0 < 1 <<< base := by
      rw [Nat.shiftLeft_eq, Nat.one_mul]
      exact Nat.two_pow_pos base
    omega
  · rw [swizzle_eq_xor_term, swizzle_eq_xor_term, swizzleTerm_zero, Nat.xor_zero]
    have hterm : swizzleTerm bits base base (1 <<< base) = 1 <<< base := by
      apply Nat.eq_of_testBit_eq
      intro k
      rw [swizzleTerm_testBit, Nat.shiftLeft_eq, Nat.one_mul,
          Nat.testBit_two_pow, Nat.testBit_two_pow]
      by_cases hk : k = base
      · subst hk
        simp [hbits]
      · have hne_bk : base ≠ k := Ne.symm hk
        by_cases hwin : base ≤ k ∧ k < base + bits
        · simp [hwin, hne_bk]
        · simp [hwin, hne_bk]
    rw [hterm, Nat.xor_self]

theorem swizzle_counterexample_span_12 :
    swizzle 1 3 1 0 = 0 ∧ swizzle 1 3 1 2 = 10 ∧
      max (swizzle 1 3 1 0) (swizzle 1 3 1 2) + 2 = 12 := by
  decide

theorem swizzledLayout_injective {L : Mica.Layout.Layout}
    {bits base shift elemBytes : Nat}
    (hL : ∀ c1 c2,
      Mica.Layout.validCoords L.shape c1 →
      Mica.Layout.validCoords L.shape c2 →
      Mica.Layout.offset L.stride c1 = Mica.Layout.offset L.stride c2 →
      c1 = c2)
    (helem : elemBytes > 0)
    (hswz : bits = 0 ∨ base ≠ shift) :
    ∀ c1 c2,
      Mica.Layout.validCoords L.shape c1 →
      Mica.Layout.validCoords L.shape c2 →
      swizzle bits base shift (Mica.Layout.offset L.stride c1 * elemBytes) =
        swizzle bits base shift (Mica.Layout.offset L.stride c2 * elemBytes) →
      c1 = c2 := by
  intro c1 c2 hc1 hc2 heq
  have hmul : Mica.Layout.offset L.stride c1 * elemBytes =
      Mica.Layout.offset L.stride c2 * elemBytes :=
    swizzle_injective_of_ne hswz heq
  have hoff : Mica.Layout.offset L.stride c1 = Mica.Layout.offset L.stride c2 :=
    Nat.eq_of_mul_eq_mul_right helem hmul
  exact hL c1 c2 hc1 hc2 hoff

/-- Maximum swizzled byte offset over all valid logical coordinates. -/
def maxSwizzledByteOffset (shape stride : List Nat) (bits base shift elemBytes : Nat) : Nat :=
  (Mica.Layout.allValidCoords shape).foldl
    (fun acc c => max acc (swizzle bits base shift (Mica.Layout.offset stride c * elemBytes))) 0

/-- Total backing bytes required for a swizzled layout, matching `SwizzledLayout.bytes_required`. -/
def bytesRequired (shape stride : List Nat) (bits base shift elemBytes : Nat) : Nat :=
  if bits = 0 then
    Mica.Layout.cosize shape stride * elemBytes
  else
    maxSwizzledByteOffset shape stride bits base shift elemBytes + elemBytes

theorem foldl_max_ge_init {α : Type} (f : α → Nat) :
    ∀ (xs : List α) (init : Nat),
      init ≤ xs.foldl (fun acc x => max acc (f x)) init := by
  intro xs
  induction xs with
  | nil => intro init; exact Nat.le_refl init
  | cons x xs ih =>
      intro init
      simp only [List.foldl_cons]
      exact Nat.le_trans (Nat.le_max_left init (f x)) (ih (max init (f x)))

theorem foldl_max_ge_mem {α : Type} (f : α → Nat) :
    ∀ (xs : List α) (init : Nat) {x : α},
      x ∈ xs →
      f x ≤ xs.foldl (fun acc y => max acc (f y)) init := by
  intro xs
  induction xs with
  | nil => intro _ _ hmem; cases hmem
  | cons y ys ih =>
      intro init x hmem
      simp only [List.foldl_cons]
      rcases List.mem_cons.mp hmem with rfl | htail
      · exact Nat.le_trans (Nat.le_max_right init (f x)) (foldl_max_ge_init f ys _)
      · exact ih (max init (f y)) htail

theorem swizzledLayout_bytesRequired_covers
    {shape stride c : List Nat} {bits base shift elemBytes : Nat}
    (hlen : shape.length = stride.length)
    (hshape : Mica.Layout.validShape shape)
    (hc : c ∈ Mica.Layout.allValidCoords shape) :
    swizzle bits base shift (Mica.Layout.offset stride c * elemBytes) + elemBytes ≤
      bytesRequired shape stride bits base shift elemBytes := by
  unfold bytesRequired
  by_cases hb : bits = 0
  · subst hb
    simp only [↓reduceIte, swizzle_zero_bits]
    have hvc : Mica.Layout.validCoords shape c :=
      (Mica.Layout.mem_allValidCoords_iff shape c).mp hc
    exact Mica.Layout.byteOffset_end_le_cosize hlen hshape hvc
  · simp only [hb, ↓reduceIte]
    have hle : swizzle bits base shift (Mica.Layout.offset stride c * elemBytes) ≤
        maxSwizzledByteOffset shape stride bits base shift elemBytes :=
      foldl_max_ge_mem
        (fun coord => swizzle bits base shift (Mica.Layout.offset stride coord * elemBytes))
        (Mica.Layout.allValidCoords shape) 0 hc
    omega

/-! ## Executable LDS Bank-Conflict Analyzer (CDNA 3 & CDNA 4) -/

structure BankConflictReport where
  banks : Nat
  phaseLanes : Nat
  accessBytes : Nat
  maxWayConflict : Nat
  conflictFree : Bool
  phaseDetails : List Nat
  deriving Repr, BEq, DecidableEq

/-- Inserts a dword address into a bank bucket, deduplicating identical broadcast addresses. -/
def insertBankDw (bank dw : Nat) : List (Nat × List Nat) → List (Nat × List Nat)
  | [] => [(bank, [dw])]
  | (b, dws) :: rest =>
      if b == bank then
        if dws.elem dw then (b, dws) :: rest
        else (b, dw :: dws) :: rest
      else
        (b, dws) :: insertBankDw bank dw rest

/-- Records `dwordsPerLane` consecutive 4-byte dwords for one lane's byte address. -/
def recordLaneDwords (banks baseDw : Nat) : Nat → List (Nat × List Nat) → List (Nat × List Nat)
  | 0, acc => acc
  | k + 1, acc =>
      let dw := baseDw + k
      recordLaneDwords banks baseDw k (insertBankDw (dw % banks) dw acc)

/-- Computes the worst-case bank conflict factor for one LDS access phase chunk. -/
def phaseMaxWays (banks dwordsPerLane : Nat) (chunk : List Nat) : Nat :=
  let buckets := chunk.foldl
    (fun acc byteAddr => recordLaneDwords banks (byteAddr / 4) dwordsPerLane acc) []
  buckets.foldl (fun m (_, dws) => max m dws.length) 1

/-- Fueled helper for splitting a list into contiguous chunks of size `chunkSize`. -/
def chunkListGo (chunkSize : Nat) : Nat → List Nat → List (List Nat)
  | 0, _ => []
  | _ + 1, [] => []
  | fuel + 1, ys => ys.take chunkSize :: chunkListGo chunkSize fuel (ys.drop chunkSize)

/-- Splits `xs` into contiguous chunks of size `chunkSize` (assuming `chunkSize > 0`). -/
def chunkList (chunkSize : Nat) (xs : List Nat) : List (List Nat) :=
  if chunkSize == 0 then
    if xs.isEmpty then [] else [xs]
  else
    chunkListGo chunkSize xs.length xs

/-- Static LDS bank conflict analyzer matching `python/mica/layout.py:analyze_lds_banks`. -/
def analyzeLdsBanks (byteOffsets : List Nat) (banks accessBytes phaseLanes : Nat) :
    BankConflictReport :=
  let dwordsPerLane := accessBytes / 4
  let effectivePhase := max 1 (if dwordsPerLane == 0 then phaseLanes else phaseLanes / dwordsPerLane)
  let chunks := chunkList effectivePhase byteOffsets
  let phaseDetails := chunks.map (phaseMaxWays banks dwordsPerLane)
  let worst := phaseDetails.foldl max 1
  { banks := banks
    phaseLanes := effectivePhase
    accessBytes := accessBytes
    maxWayConflict := worst
    conflictFree := decide (worst == 1)
    phaseDetails := phaseDetails }

/-- Per-lane raw LDS byte offset in GEMM v3 for subtile `sub ∈ {0, 1, 2, 3}`. -/
def gemmV3LaneOffset (sub tid : Nat) : Nat :=
  (tid % 16) * 128 + sub * 32 + ((tid / 16) % 4) * 8

/-- GEMM v3 LDS byte offsets for subtile `sub ∈ {0, 1, 2, 3}` across `wgsize` lanes. -/
def gemmV3RawOffsets (sub wgsize : Nat) : List Nat :=
  (List.range wgsize).map (gemmV3LaneOffset sub)

/-- Swizzled GEMM v3 LDS byte offsets using `Swizzle(4, 3, 7)`. -/
def gemmV3SwizzledOffsets (sub wgsize : Nat) : List Nat :=
  (gemmV3RawOffsets sub wgsize).map (swizzle 4 3 7)

/-- Worst bank conflict factor across all 4 subtiles of the 256-lane GEMM v3 LDS read. -/
def gemmV3WorstConflict (banks : Nat) (useSwizzle : Bool) : Nat :=
  ([0, 1, 2, 3].map fun sub =>
    let offs := if useSwizzle then gemmV3SwizzledOffsets sub 256 else gemmV3RawOffsets sub 256
    (analyzeLdsBanks offs banks 8 banks).maxWayConflict).foldl max 1

/-! ### Wave-periodicity lemmas reducing 256-lane GEMM v3 (4 waves) to 64 lanes -/

theorem gemmV3LaneOffset_period64 (sub k tid : Nat) :
    gemmV3LaneOffset sub (64 * k + tid) = gemmV3LaneOffset sub tid := by
  unfold gemmV3LaneOffset
  have h1 : (64 * k + tid) % 16 = tid % 16 := by omega
  have h2 : ((64 * k + tid) / 16) % 4 = (tid / 16) % 4 := by omega
  rw [h1, h2]

theorem gemmV3RawOffsets_add64 (sub k : Nat) :
    gemmV3RawOffsets sub (64 * k + 64) =
      gemmV3RawOffsets sub (64 * k) ++ gemmV3RawOffsets sub 64 := by
  unfold gemmV3RawOffsets
  rw [List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro tid _
  exact gemmV3LaneOffset_period64 sub k tid

theorem gemmV3RawOffsets_256 (sub : Nat) :
    gemmV3RawOffsets sub 256 =
      let w := gemmV3RawOffsets sub 64
      (w ++ w) ++ (w ++ w) := by
  have h1 : gemmV3RawOffsets sub 128 = gemmV3RawOffsets sub 64 ++ gemmV3RawOffsets sub 64 :=
    gemmV3RawOffsets_add64 sub 1
  have h2 : gemmV3RawOffsets sub 192 = gemmV3RawOffsets sub 128 ++ gemmV3RawOffsets sub 64 :=
    gemmV3RawOffsets_add64 sub 2
  have h3 : gemmV3RawOffsets sub 256 = gemmV3RawOffsets sub 192 ++ gemmV3RawOffsets sub 64 :=
    gemmV3RawOffsets_add64 sub 3
  rw [h3, h2, h1, List.append_assoc, List.append_assoc]

theorem gemmV3SwizzledOffsets_256 (sub : Nat) :
    gemmV3SwizzledOffsets sub 256 =
      let w := gemmV3SwizzledOffsets sub 64
      (w ++ w) ++ (w ++ w) := by
  unfold gemmV3SwizzledOffsets
  rw [gemmV3RawOffsets_256, List.map_append, List.map_append]

theorem chunkListGo_fuel_irrel (k : Nat) (hk : k > 0) :
    ∀ (f1 f2 : Nat) (xs : List Nat),
      xs.length ≤ f1 → xs.length ≤ f2 →
      chunkListGo k f1 xs = chunkListGo k f2 xs := by
  intro f1
  induction f1 with
  | zero =>
      intro f2 xs h1 _
      cases xs with
      | nil => cases f2 <;> rfl
      | cons _ _ => simp at h1
  | succ m1 ih =>
      intro f2 xs h1 h2
      cases xs with
      | nil => cases f2 <;> rfl
      | cons y ys =>
          cases f2 with
          | zero => simp at h2
          | succ m2 =>
              simp only [chunkListGo]
              congr 1
              apply ih m2 ((y :: ys).drop k)
              · simp only [List.length_drop, List.length_cons] at h1 ⊢; omega
              · simp only [List.length_drop, List.length_cons] at h2 ⊢; omega

theorem chunkListGo_append_dvd (k : Nat) (hk : k > 0) :
    ∀ (m : Nat) (a b : List Nat) (fuel : Nat),
      a.length = k * m →
      a.length + b.length ≤ fuel →
      chunkListGo k fuel (a ++ b) = chunkListGo k a.length a ++ chunkListGo k b.length b := by
  intro m
  induction m with
  | zero =>
      intro a b fuel hlen hfuel
      have ha : a = [] := List.eq_nil_of_length_eq_zero (by simpa using hlen)
      subst ha
      simp only [List.nil_append, List.length_nil, chunkListGo]
      exact chunkListGo_fuel_irrel k hk fuel b.length b (by simpa using hfuel) (Nat.le_refl _)
  | succ m' ih =>
      intro a b fuel hlen hfuel
      have hpos : a.length ≥ k := by
        have h1 : k * 1 ≤ k * (m' + 1) := Nat.mul_le_mul_left k (by omega)
        omega
      cases ha : a with
      | nil => simp [ha] at hpos; omega
      | cons x xs =>
          cases fuel with
          | zero => simp [ha] at hfuel
          | succ f =>
              have hlen_x : (x :: xs).length ≥ k := by rw [← ha]; exact hpos
              have htake : ((x :: xs) ++ b).take k = (x :: xs).take k :=
                List.take_append_of_le_length hlen_x
              have hdrop : ((x :: xs) ++ b).drop k = (x :: xs).drop k ++ b :=
                List.drop_append_of_le_length hlen_x
              have hdroplen : ((x :: xs).drop k).length = k * m' := by
                rw [List.length_drop, ← ha, hlen, Nat.mul_succ]; omega
              have hfuel' : ((x :: xs).drop k).length + b.length ≤ f := by
                rw [List.length_drop]
                simp only [List.length_cons] at hfuel ⊢
                rw [ha, List.length_cons] at hfuel
                omega
              have hlhs : chunkListGo k (f + 1) ((x :: xs) ++ b) =
                  ((x :: xs) ++ b).take k :: chunkListGo k f (((x :: xs) ++ b).drop k) := rfl
              rw [hlhs, htake, hdrop]
              have hrhs : chunkListGo k (x :: xs).length (x :: xs) =
                  (x :: xs).take k :: chunkListGo k ((x :: xs).drop k).length ((x :: xs).drop k) := by
                cases hxl : (x :: xs).length with
                | zero => simp at hxl
                | succ n =>
                    simp only [chunkListGo]
                    congr 1
                    apply chunkListGo_fuel_irrel k hk n ((x :: xs).drop k).length ((x :: xs).drop k)
                    · rw [List.length_drop]; omega
                    · exact Nat.le_refl _
              rw [hrhs, List.cons_append]
              congr 1
              exact ih ((x :: xs).drop k) b f hdroplen hfuel'

theorem chunkList_append_dvd {k : Nat} (hk : k > 0) {a b : List Nat} (hdvd : k ∣ a.length) :
    chunkList k (a ++ b) = chunkList k a ++ chunkList k b := by
  rcases hdvd with ⟨m, hm⟩
  unfold chunkList
  have hne : (k == 0) = false := by
    cases k with
    | zero => omega
    | succ _ => rfl
  simp only [hne, Bool.false_eq_true, ↓reduceIte, List.length_append]
  exact chunkListGo_append_dvd k hk m a b (a.length + b.length) hm (Nat.le_refl _)

theorem foldl_max_shift (xs : List Nat) :
    ∀ (a : Nat), xs.foldl max a = max a (xs.foldl max 0) := by
  induction xs with
  | nil => intro a; simp
  | cons x xs ih =>
      intro a
      simp only [List.foldl_cons, Nat.zero_max]
      rw [ih (max a x), ih x]
      omega

theorem foldl_max_append_self (xs : List Nat) (init : Nat) :
    (xs ++ xs).foldl max init = xs.foldl max init := by
  rw [List.foldl_append, foldl_max_shift xs (xs.foldl max init), foldl_max_shift xs init]
  omega

theorem analyzeLdsBanks_maxWayConflict_double {offs : List Nat} {banks accessBytes phaseLanes : Nat}
    (hdvd : max 1 (if accessBytes / 4 == 0 then phaseLanes else phaseLanes / (accessBytes / 4)) ∣
      offs.length) :
    (analyzeLdsBanks (offs ++ offs) banks accessBytes phaseLanes).maxWayConflict =
      (analyzeLdsBanks offs banks accessBytes phaseLanes).maxWayConflict := by
  unfold analyzeLdsBanks
  dsimp only
  have hk : max 1 (if accessBytes / 4 == 0 then phaseLanes else phaseLanes / (accessBytes / 4)) > 0 := by
    omega
  rw [chunkList_append_dvd hk hdvd, List.map_append, foldl_max_append_self]

theorem gemmV3WorstConflict_eq_wave64 {banks : Nat} (hb : banks = 32 ∨ banks = 64)
    (useSwizzle : Bool) :
    gemmV3WorstConflict banks useSwizzle =
      ([0, 1, 2, 3].map fun sub =>
        let offs := if useSwizzle then gemmV3SwizzledOffsets sub 64 else gemmV3RawOffsets sub 64
        (analyzeLdsBanks offs banks 8 banks).maxWayConflict).foldl max 1 := by
  unfold gemmV3WorstConflict
  congr 1
  apply List.map_congr_left
  intro sub _
  cases useSwizzle
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rw [gemmV3RawOffsets_256]
    have hlen64 : (gemmV3RawOffsets sub 64).length = 64 := by
      simp [gemmV3RawOffsets]
    have hlen128 : (gemmV3RawOffsets sub 64 ++ gemmV3RawOffsets sub 64).length = 128 := by
      simp [gemmV3RawOffsets]
    rcases hb with rfl | rfl
    · rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen128]; decide)]
      rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen64]; decide)]
    · rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen128]; decide)]
      rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen64]; decide)]
  · simp only [↓reduceIte]
    rw [gemmV3SwizzledOffsets_256]
    have hlen64 : (gemmV3SwizzledOffsets sub 64).length = 64 := by
      simp [gemmV3SwizzledOffsets, gemmV3RawOffsets]
    have hlen128 : (gemmV3SwizzledOffsets sub 64 ++ gemmV3SwizzledOffsets sub 64).length = 128 := by
      simp [gemmV3SwizzledOffsets, gemmV3RawOffsets]
    rcases hb with rfl | rfl
    · rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen128]; decide)]
      rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen64]; decide)]
    · rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen128]; decide)]
      rw [analyzeLdsBanks_maxWayConflict_double (by rw [hlen64]; decide)]

theorem gemm_v3_gfx942_conflict_free :
    gemmV3WorstConflict 32 true = 1 := by
  rw [gemmV3WorstConflict_eq_wave64 (Or.inl rfl) true]
  decide

theorem gemm_v3_gfx950_conflict_free :
    gemmV3WorstConflict 64 true = 1 := by
  rw [gemmV3WorstConflict_eq_wave64 (Or.inr rfl) true]
  decide

theorem gemm_v3_unswizzled_gfx942_conflicts :
    gemmV3WorstConflict 32 false = 16 := by
  rw [gemmV3WorstConflict_eq_wave64 (Or.inl rfl) false]
  decide

theorem gemm_v3_unswizzled_gfx950_conflicts :
    gemmV3WorstConflict 64 false = 8 := by
  rw [gemmV3WorstConflict_eq_wave64 (Or.inr rfl) false]
  decide

end Mica.Swizzle
