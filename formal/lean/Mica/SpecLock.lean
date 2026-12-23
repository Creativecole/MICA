import Mica.Soundness

/-!
# Specification Lock (`Mica.SpecLock`)

Locks the exact `Prop` statements of all 47 theorems required by
`formal/specs/required_theorems.json`. `Mica/AuditAxioms.lean` checks every
proved theorem in the environment against these definitions using
`Lean.Meta.isDefEq` so theorem statements cannot be weakened silently.
-/

namespace Mica.SpecLock

/-! ## Mica.Layout (18 theorems) -/

def spec_Layout_offset_lt_cosize : Prop :=
  ∀ {shape stride c : List Nat},
    shape.length = stride.length →
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c →
    Mica.Layout.offset stride c < Mica.Layout.cosize shape stride

def spec_Layout_maxCoord_offset_eq_cosize : Prop :=
  ∀ (shape stride : List Nat),
    Mica.Layout.offset stride (shape.map (· - 1)) + 1 = Mica.Layout.cosize shape stride

def spec_Layout_rowMajor_offset_lt_size : Prop :=
  ∀ {shape c : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c →
    Mica.Layout.offset (Mica.Layout.rowMajorStrides shape) c < Mica.Layout.size shape

def spec_Layout_rowMajor_injective : Prop :=
  ∀ {shape c1 c2 : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c1 →
    Mica.Layout.validCoords shape c2 →
    Mica.Layout.offset (Mica.Layout.rowMajorStrides shape) c1 =
      Mica.Layout.offset (Mica.Layout.rowMajorStrides shape) c2 →
    c1 = c2

def spec_Layout_rowMajor_bijective : Prop :=
  ∀ {shape : List Nat} {n : Nat},
    Mica.Layout.validShape shape →
    n < Mica.Layout.size shape →
    ∃ c, Mica.Layout.validCoords shape c ∧
      Mica.Layout.offset (Mica.Layout.rowMajorStrides shape) c = n

def spec_Layout_rowMajor_cosize_eq_size : Prop :=
  ∀ {shape : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.cosize shape (Mica.Layout.rowMajorStrides shape) = Mica.Layout.size shape

def spec_Layout_colMajor_offset_lt_size : Prop :=
  ∀ {shape c : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c →
    Mica.Layout.offset (Mica.Layout.colMajorStrides shape) c < Mica.Layout.size shape

def spec_Layout_colMajor_injective : Prop :=
  ∀ {shape c1 c2 : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c1 →
    Mica.Layout.validCoords shape c2 →
    Mica.Layout.offset (Mica.Layout.colMajorStrides shape) c1 =
      Mica.Layout.offset (Mica.Layout.colMajorStrides shape) c2 →
    c1 = c2

def spec_Layout_colMajor_bijective : Prop :=
  ∀ {shape : List Nat} {n : Nat},
    Mica.Layout.validShape shape →
    n < Mica.Layout.size shape →
    ∃ c, Mica.Layout.validCoords shape c ∧
      Mica.Layout.offset (Mica.Layout.colMajorStrides shape) c = n

def spec_Layout_colMajor_cosize_eq_size : Prop :=
  ∀ {shape : List Nat},
    Mica.Layout.validShape shape →
    Mica.Layout.cosize shape (Mica.Layout.colMajorStrides shape) = Mica.Layout.size shape

def spec_Layout_padded2D_injective : Prop :=
  ∀ {rows cols pad r1 c1 r2 c2 : Nat},
    rows > 0 → cols > 0 →
    r1 < rows → c1 < cols →
    r2 < rows → c2 < cols →
    r1 * (cols + pad) + c1 = r2 * (cols + pad) + c2 →
    r1 = r2 ∧ c1 = c2

def spec_Layout_padded2D_range : Prop :=
  ∀ {rows cols pad r c : Nat},
    rows > 0 → cols > 0 →
    r < rows → c < cols →
    r * (cols + pad) + c < Mica.Layout.cosize [rows, cols] [cols + pad, 1] ∧
      Mica.Layout.cosize [rows, cols] [cols + pad, 1] = (rows - 1) * (cols + pad) + cols

def spec_Layout_tile2D_equiv : Prop :=
  ∀ {m n sm sn tm tn om on im in_ : Nat},
    tm > 0 → tn > 0 →
    tm ∣ m → tn ∣ n →
    om < m / tm → on < n / tn →
    im < tm → in_ < tn →
    Mica.Layout.offset [sm * tm, sn * tn] [om, on] + Mica.Layout.offset [sm, sn] [im, in_] =
      Mica.Layout.offset [sm, sn] [om * tm + im, on * tn + in_]

def spec_Layout_radix_sorted_injective : Prop :=
  ∀ {ps : List (Nat × Nat)} {c1 c2 : List Nat},
    Mica.Layout.radixSortedOk ps 1 →
    Mica.Layout.validCoords (ps.map Prod.snd) c1 →
    Mica.Layout.validCoords (ps.map Prod.snd) c2 →
    Mica.Layout.offset (ps.map Prod.fst) c1 = Mica.Layout.offset (ps.map Prod.fst) c2 →
    c1 = c2

def spec_Layout_radixSortedOkBool_eq_true_iff : Prop :=
  ∀ (ps : List (Nat × Nat)) (span : Nat),
    Mica.Layout.radixSortedOkBool ps span = true ↔ Mica.Layout.radixSortedOk ps span

def spec_Layout_byteOffset_aligned : Prop :=
  ∀ (stride c : List Nat) (elemBytes : Nat),
    elemBytes ∣ Mica.Layout.byteOffset stride c elemBytes

def spec_Layout_byteOffset_end_le_cosize : Prop :=
  ∀ {shape stride c : List Nat} {elemBytes : Nat},
    shape.length = stride.length →
    Mica.Layout.validShape shape →
    Mica.Layout.validCoords shape c →
    Mica.Layout.byteOffset stride c elemBytes + elemBytes ≤
      Mica.Layout.cosize shape stride * elemBytes

def spec_Layout_zeroStride_aliases : Prop :=
  ∃ c1 c2,
    Mica.Layout.validCoords [2] c1 ∧
    Mica.Layout.validCoords [2] c2 ∧
    c1 ≠ c2 ∧
    Mica.Layout.offset [0] c1 = Mica.Layout.offset [0] c2

def spec_Layout_negativeStride_not_nonneg : Prop :=
  ∃ c, Mica.Layout.validCoords [2] c ∧ Mica.Layout.offsetInt [-1] c < 0

/-! ## Mica.Swizzle (15 theorems) -/

def spec_Swizzle_swizzle_zero_bits : Prop :=
  ∀ (base shift x : Nat), Mica.Swizzle.swizzle 0 base shift x = x

def spec_Swizzle_swizzle_involution_of_disjoint : Prop :=
  ∀ {bits base shift : Nat},
    (bits = 0 ∨ base + bits ≤ shift ∨ shift + bits ≤ base) →
    ∀ (x : Nat),
      Mica.Swizzle.swizzle bits base shift (Mica.Swizzle.swizzle bits base shift x) = x

def spec_Swizzle_swizzle_not_involution_when_overlapping : Prop :=
  Mica.Swizzle.swizzle 2 1 2 (Mica.Swizzle.swizzle 2 1 2 8) ≠ 8

def spec_Swizzle_swizzle_injective_of_ne : Prop :=
  ∀ {bits base shift x y : Nat},
    (bits = 0 ∨ base ≠ shift) →
    Mica.Swizzle.swizzle bits base shift x = Mica.Swizzle.swizzle bits base shift y →
    x = y

def spec_Swizzle_swizzle_left_inv : Prop :=
  ∀ {bits base shift : Nat},
    (bits = 0 ∨ base ≠ shift) →
    ∀ (x : Nat),
      Mica.Swizzle.swizzleInv bits base shift (Mica.Swizzle.swizzle bits base shift x) = x

def spec_Swizzle_swizzle_right_inv : Prop :=
  ∀ {bits base shift : Nat},
    (bits = 0 ∨ base ≠ shift) →
    ∀ (y : Nat),
      Mica.Swizzle.swizzle bits base shift (Mica.Swizzle.swizzleInv bits base shift y) = y

def spec_Swizzle_swizzle_preserves_alignment : Prop :=
  ∀ {bits base shift k x : Nat},
    (bits = 0 ∨ k ≤ base) →
    2 ^ k ∣ x →
    2 ^ k ∣ Mica.Swizzle.swizzle bits base shift x

def spec_Swizzle_swizzle_erases_bits_when_eq : Prop :=
  ∀ {bits base : Nat},
    bits > 0 →
    ∃ x y, x ≠ y ∧ Mica.Swizzle.swizzle bits base base x = Mica.Swizzle.swizzle bits base base y

def spec_Swizzle_swizzle_counterexample_span_12 : Prop :=
  Mica.Swizzle.swizzle 1 3 1 0 = 0 ∧
    Mica.Swizzle.swizzle 1 3 1 2 = 10 ∧
    max (Mica.Swizzle.swizzle 1 3 1 0) (Mica.Swizzle.swizzle 1 3 1 2) + 2 = 12

def spec_Swizzle_swizzledLayout_injective : Prop :=
  ∀ {L : Mica.Layout.Layout} {bits base shift elemBytes : Nat},
    (∀ c1 c2,
      Mica.Layout.validCoords L.shape c1 →
      Mica.Layout.validCoords L.shape c2 →
      Mica.Layout.offset L.stride c1 = Mica.Layout.offset L.stride c2 →
      c1 = c2) →
    elemBytes > 0 →
    (bits = 0 ∨ base ≠ shift) →
    ∀ c1 c2,
      Mica.Layout.validCoords L.shape c1 →
      Mica.Layout.validCoords L.shape c2 →
      Mica.Swizzle.swizzle bits base shift (Mica.Layout.offset L.stride c1 * elemBytes) =
        Mica.Swizzle.swizzle bits base shift (Mica.Layout.offset L.stride c2 * elemBytes) →
      c1 = c2

def spec_Swizzle_swizzledLayout_bytesRequired_covers : Prop :=
  ∀ {shape stride c : List Nat} {bits base shift elemBytes : Nat},
    shape.length = stride.length →
    Mica.Layout.validShape shape →
    c ∈ Mica.Layout.allValidCoords shape →
    Mica.Swizzle.swizzle bits base shift (Mica.Layout.offset stride c * elemBytes) + elemBytes ≤
      Mica.Swizzle.bytesRequired shape stride bits base shift elemBytes

def spec_Swizzle_gemm_v3_gfx942_conflict_free : Prop :=
  Mica.Swizzle.gemmV3WorstConflict 32 true = 1

def spec_Swizzle_gemm_v3_gfx950_conflict_free : Prop :=
  Mica.Swizzle.gemmV3WorstConflict 64 true = 1

def spec_Swizzle_gemm_v3_unswizzled_gfx942_conflicts : Prop :=
  Mica.Swizzle.gemmV3WorstConflict 32 false = 16

def spec_Swizzle_gemm_v3_unswizzled_gfx950_conflicts : Prop :=
  Mica.Swizzle.gemmV3WorstConflict 64 false = 8

/-! ## Mica.Address (6 theorems) -/

def spec_Address_mul64_split_exact : Prop :=
  ∀ (a b : BitVec 32),
    (Mica.Address.mulHiU32 a b ++ (a * b) : BitVec 64) =
      a.zeroExtend 64 * b.zeroExtend 64

def spec_Address_add64_with_carry_exact : Prop :=
  ∀ (aLo aHi bLo bHi : BitVec 32),
    let carry := Mica.Address.sAddU32Carry aLo bLo
    let rLo := aLo + bLo
    let rHi := aHi + bHi + (if carry then 1 else 0)
    (rHi ++ rLo : BitVec 64) = (aHi ++ aLo) + (bHi ++ bLo)

def spec_Address_mul24_signed_exact : Prop :=
  ∀ {a b : BitVec 32},
    -8388608 ≤ a.toInt → a.toInt < 8388608 →
    -8388608 ≤ b.toInt → b.toInt < 8388608 →
    Mica.Address.mulI32I24 a b = a * b

def spec_Address_mul24_signed_truncation_counterexample : Prop :=
  Mica.Address.mulI32I24 (BitVec.ofNat 32 (1 <<< 23)) (BitVec.ofNat 32 1) ≠
    BitVec.ofNat 32 (1 <<< 23) * BitVec.ofNat 32 1

def spec_Address_mubuf_active_access_in_bounds : Prop :=
  ∀ {base size voff width align k : Nat},
    base + size ≤ 2 ^ 64 →
    voff + width ≤ size →
    align ∣ voff →
    k < width →
    base + voff + k < base + size ∧ base + voff + k < 2 ^ 64 ∧ align ∣ voff

def spec_Address_s_add_i32_carry_counterexample : Prop :=
  ∃ a b : BitVec 32,
    Mica.Address.sAddI32SignedOverflow a b ≠ Mica.Address.sAddU32Carry a b

/-! ## Mica.RegAlloc (8 theorems) -/

def spec_RegAlloc_intervalsDisjoint_iff : Prop :=
  ∀ {a b : Mica.RegAlloc.RegRange},
    a.dwords > 0 → b.dwords > 0 →
    ((∀ r, ¬(a.contains r ∧ b.contains r)) ↔
      (a.start + a.dwords ≤ b.start ∨ b.start + b.dwords ≤ a.start))

def spec_RegAlloc_checkAllocation_sound_disjoint : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {u v : Nat} {vu vv : Mica.RegAlloc.ValueSpec},
      (u, v) ∈ prob.interferes →
      u ≠ v →
      vu ∈ prob.values → vu.id = u →
      vv ∈ prob.values → vv.id = v →
      vu.file = vv.file →
      ∃ su sv, assign u = some su ∧ assign v = some sv ∧
        Mica.RegAlloc.intervalsDisjoint ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩

def spec_RegAlloc_checkAllocation_sound_bounds : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {v : Mica.RegAlloc.ValueSpec},
      v ∈ prob.values →
      ∃ s, assign v.id = some s ∧ s + v.dwords ≤ prob.limit v.file

def spec_RegAlloc_checkAllocation_sound_align : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {v : Mica.RegAlloc.ValueSpec},
      v ∈ prob.values →
      ∃ s, assign v.id = some s ∧ max 1 v.align ∣ s

def spec_RegAlloc_checkAllocation_sound_pinned : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {v : Mica.RegAlloc.ValueSpec} {p : Nat},
      v ∈ prob.values → v.pinned = some p →
      assign v.id = some p

def spec_RegAlloc_checkAllocation_sound_phys_disjoint : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {vId : Nat} {physFile : Mica.RegAlloc.RegFile} {physRange : Mica.RegAlloc.RegRange}
      {v : Mica.RegAlloc.ValueSpec},
      (vId, physFile, physRange) ∈ prob.physBlocks →
      v ∈ prob.values → v.id = vId → v.file = physFile →
      ∃ s, assign vId = some s ∧ Mica.RegAlloc.intervalsDisjoint ⟨s, v.dwords⟩ physRange

def spec_RegAlloc_checkAllocation_sound_async_disjoint : Prop :=
  ∀ {prob : Mica.RegAlloc.AllocProblem} {assign : Nat → Option Nat},
    Mica.RegAlloc.checkAllocation prob assign = true →
    ∀ {u v : Nat} {vu vv : Mica.RegAlloc.ValueSpec},
      (u, v) ∈ prob.asyncConflicts →
      vu ∈ prob.values → vu.id = u →
      vv ∈ prob.values → vv.id = v →
      vu.file = vv.file →
      ∃ su sv, assign u = some su ∧ assign v = some sv ∧
        Mica.RegAlloc.intervalsDisjoint ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩

def spec_RegAlloc_checkRewrite_sound : Prop :=
  ∀ {values : List Mica.RegAlloc.ValueSpec} {assign : Nat → Option Nat}
    {vOp : Mica.RegAlloc.VirtOperand} {pOp : Mica.RegAlloc.PhysOperand},
    Mica.RegAlloc.checkRewrite values assign vOp pOp = true →
    Mica.RegAlloc.operandImage values assign vOp = some pOp

/-! ## Locked Core Specification Definitions (Anti-Vacuity Definition Lock)

`AuditAxioms.lean` checks every pair below with `Lean.Meta.isDefEq` so mutating a
core predicate (e.g. setting `validShape := False` or `checkAllocation := false`)
immediately fails the kernel audit. -/

def lock_Layout_validShape (shape : List Nat) : Prop :=
  ∀ d ∈ shape, d > 0

def lock_Layout_cosize (shape stride : List Nat) : Nat :=
  1 + Mica.Layout.maxOffset shape stride

def lock_Layout_byteOffset (stride coords : List Nat) (elemBytes : Nat) : Nat :=
  Mica.Layout.offset stride coords * elemBytes

def lock_Swizzle_swizzleTerm (bits base shift : Nat) (x : Nat) : Nat :=
  ((x >>> shift) &&& ((1 <<< bits) - 1)) <<< base

def lock_Swizzle_swizzle (bits base shift : Nat) (x : Nat) : Nat :=
  if bits = 0 then x else x ^^^ Mica.Swizzle.swizzleTerm bits base shift x

def lock_Swizzle_swizzleInv (bits base shift : Nat) (y : Nat) : Nat :=
  if bits = 0 then y else Mica.Swizzle.swizzleInvAux bits base shift (bits + 1) y

def lock_RegAlloc_intervalsDisjoint (a b : Mica.RegAlloc.RegRange) : Prop :=
  a.start + a.dwords ≤ b.start ∨ b.start + b.dwords ≤ a.start

def lock_RegAlloc_checkValue (limit : Mica.RegAlloc.RegFile → Nat) (assign : Nat → Option Nat)
    (v : Mica.RegAlloc.ValueSpec) : Bool :=
  match assign v.id with
  | none => false
  | some s =>
      decide (v.dwords > 0) &&
      decide (s + v.dwords ≤ limit v.file) &&
      decide (s % max 1 v.align = 0) &&
      match v.pinned with
      | none => true
      | some p => decide (s = p)

def lock_RegAlloc_checkAllocation (prob : Mica.RegAlloc.AllocProblem) (assign : Nat → Option Nat) : Bool :=
  prob.values.all (Mica.RegAlloc.checkValue prob.limit assign) &&
  prob.interferes.all (Mica.RegAlloc.checkInterferenceEdge prob.values assign) &&
  prob.physBlocks.all (Mica.RegAlloc.checkPhysBlock prob.values assign) &&
  prob.asyncConflicts.all (Mica.RegAlloc.checkAsyncPair prob.values assign)

def lock_Layout_offset : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | d :: ds, c :: cs => c * d + lock_Layout_offset ds cs

def lock_Swizzle_gemmV3WorstConflict (banks : Nat) (useSwizzle : Bool) : Nat :=
  ([0, 1, 2, 3].map fun sub =>
    let offs := if useSwizzle then Mica.Swizzle.gemmV3SwizzledOffsets sub 256 else Mica.Swizzle.gemmV3RawOffsets sub 256
    (Mica.Swizzle.analyzeLdsBanks offs banks 8 banks).maxWayConflict).foldl max 1

def lock_Address_mulHiU32 (a b : BitVec 32) : BitVec 32 :=
  ((a.zeroExtend 64 * b.zeroExtend 64) >>> 32).truncate 32

def lock_RegAlloc_checkInterferenceEdge (values : List Mica.RegAlloc.ValueSpec) (assign : Nat → Option Nat)
    (edge : Nat × Nat) : Bool :=
  let (u, v) := edge
  if u == v then true
  else
    values.all fun vu =>
      if vu.id != u then true
      else
        values.all fun vv =>
          if vv.id != v || vu.file != vv.file then true
          else
            match assign u, assign v with
            | some su, some sv =>
                Mica.RegAlloc.intervalsDisjointBool ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩
            | _, _ => false

def lock_RegAlloc_checkRewrite (values : List Mica.RegAlloc.ValueSpec) (assign : Nat → Option Nat)
    (vOp : Mica.RegAlloc.VirtOperand) (pOp : Mica.RegAlloc.PhysOperand) : Bool :=
  match vOp, pOp with
  | .virt id, .phys file range =>
      match Mica.RegAlloc.findValue values id, assign id with
      | some v, some s =>
          (v.file == file) && (range.start == s) && (range.dwords == v.dwords)
      | _, _ => false
  | .virtSlice id off cnt, .phys file range =>
      match Mica.RegAlloc.findValue values id, assign id with
      | some v, some s =>
          decide (cnt > 0 ∧ off + cnt ≤ v.dwords) &&
          (v.file == file) && (range.start == s + off) && (range.dwords == cnt)
      | _, _ => false
  | .phys f1 r1, .phys f2 r2 => (f1 == f2) && (r1 == r2)
  | .named n1, .named n2 => n1 == n2
  | .imm i1, .imm i2 => i1 == i2
  | .label l1, .label l2 => l1 == l2
  | _, _ => false

end Mica.SpecLock
