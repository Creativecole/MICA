namespace Mica.RegAlloc

/-- CDNA architectural register files. -/
inductive RegFile where
  | sgpr
  | vgpr
  | agpr
  deriving Repr, BEq, DecidableEq

instance : LawfulBEq RegFile where
  eq_of_beq {a b} h := by cases a <;> cases b <;> first | rfl | cases h
  rfl {a} := by cases a <;> rfl

/-- Specification of a virtual register value to allocate. -/
structure ValueSpec where
  id : Nat
  file : RegFile
  dwords : Nat
  align : Nat
  pinned : Option Nat
  deriving Repr, BEq, DecidableEq

/-- Half-open physical register interval `[start, start + dwords)`. -/
structure RegRange where
  start : Nat
  dwords : Nat
  deriving Repr, BEq, DecidableEq

instance : LawfulBEq RegRange where
  eq_of_beq {a b} h := by
    cases a; cases b
    change ((_ == _) && (_ == _)) = true at h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨rfl, rfl⟩
    rfl
  rfl {a} := by
    cases a
    change ((_ == _) && (_ == _)) = true
    simp

/-- Membership of physical register index `r` in half-open interval `[start, start + dwords)`. -/
def RegRange.contains (range : RegRange) (r : Nat) : Prop :=
  range.start ≤ r ∧ r < range.start + range.dwords

/-- Two half-open register ranges are disjoint. -/
def intervalsDisjoint (a b : RegRange) : Prop :=
  a.start + a.dwords ≤ b.start ∨ b.start + b.dwords ≤ a.start

/-- Decidable check for half-open register range disjointness. -/
def intervalsDisjointBool (a b : RegRange) : Bool :=
  decide (a.start + a.dwords ≤ b.start ∨ b.start + b.dwords ≤ a.start)

/-- Register allocation validation problem mirroring `crates/mica-verify`. -/
structure AllocProblem where
  values : List ValueSpec
  limit : RegFile → Nat
  interferes : List (Nat × Nat)
  physBlocks : List (Nat × RegFile × RegRange)
  asyncConflicts : List (Nat × Nat)

/-- Checks per-value assignment existence, positive width, file bounds, alignment, and pinning. -/
def checkValue (limit : RegFile → Nat) (assign : Nat → Option Nat) (v : ValueSpec) : Bool :=
  match assign v.id with
  | none => false
  | some s =>
      decide (v.dwords > 0) &&
      decide (s + v.dwords ≤ limit v.file) &&
      decide (s % max 1 v.align = 0) &&
      match v.pinned with
      | none => true
      | some p => decide (s = p)

/-- Checks an interference edge `(u, v)` against all matching value specs in the same register file. -/
def checkInterferenceEdge (values : List ValueSpec) (assign : Nat → Option Nat)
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
                intervalsDisjointBool ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩
            | _, _ => false

/-- Checks that an explicit physical register block `(vId, physFile, physRange)` does not overlap same-file `vId`. -/
def checkPhysBlock (values : List ValueSpec) (assign : Nat → Option Nat)
    (blk : Nat × RegFile × RegRange) : Bool :=
  let (vId, physFile, physRange) := blk
  values.all fun v =>
    if v.id != vId || v.file != physFile then true
    else
      match assign vId with
      | some s => intervalsDisjointBool ⟨s, v.dwords⟩ physRange
      | none => false

/-- Checks that a same-file async-in-flight conflict pair `(u, v)` has disjoint physical register ranges. -/
def checkAsyncPair (values : List ValueSpec) (assign : Nat → Option Nat)
    (pair : Nat × Nat) : Bool :=
  let (u, v) := pair
  values.all fun vu =>
    if vu.id != u then true
    else
      values.all fun vv =>
        if vv.id != v || vu.file != vv.file then true
        else
          match assign u, assign v with
          | some su, some sv =>
              intervalsDisjointBool ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩
          | _, _ => false

/-- Executable register allocation translation validator. -/
def checkAllocation (prob : AllocProblem) (assign : Nat → Option Nat) : Bool :=
  prob.values.all (checkValue prob.limit assign) &&
  prob.interferes.all (checkInterferenceEdge prob.values assign) &&
  prob.physBlocks.all (checkPhysBlock prob.values assign) &&
  prob.asyncConflicts.all (checkAsyncPair prob.values assign)

/-- Virtual IR instruction operand before register allocation. -/
inductive VirtOperand where
  | virt (id : Nat)
  | virtSlice (id : Nat) (offset : Nat) (count : Nat)
  | phys (file : RegFile) (range : RegRange)
  | named (name : String)
  | imm (val : Int)
  | label (name : String)
  deriving Repr, BEq, DecidableEq

/-- Physical instruction operand after register allocation rewrite. -/
inductive PhysOperand where
  | phys (file : RegFile) (range : RegRange)
  | named (name : String)
  | imm (val : Int)
  | label (name : String)
  deriving Repr, BEq, DecidableEq

/-- Looks up a virtual value specification by ID. -/
def findValue (values : List ValueSpec) (id : Nat) : Option ValueSpec :=
  values.find? (fun v => v.id == id)

/-- Exact denotational physical operand image of a virtual operand under `assign`. -/
def operandImage (values : List ValueSpec) (assign : Nat → Option Nat) :
    VirtOperand → Option PhysOperand
  | .virt id =>
      match findValue values id, assign id with
      | some v, some s => some (.phys v.file ⟨s, v.dwords⟩)
      | _, _ => none
  | .virtSlice id off cnt =>
      match findValue values id, assign id with
      | some v, some s =>
          if cnt > 0 ∧ off + cnt ≤ v.dwords then
            some (.phys v.file ⟨s + off, cnt⟩)
          else
            none
      | _, _ => none
  | .phys file range => some (.phys file range)
  | .named name => some (.named name)
  | .imm val => some (.imm val)
  | .label name => some (.label name)

/-- Executable instruction operand rewrite validator. -/
def checkRewrite (values : List ValueSpec) (assign : Nat → Option Nat)
    (vOp : VirtOperand) (pOp : PhysOperand) : Bool :=
  match vOp, pOp with
  | .virt id, .phys file range =>
      match findValue values id, assign id with
      | some v, some s =>
          (v.file == file) && (range.start == s) && (range.dwords == v.dwords)
      | _, _ => false
  | .virtSlice id off cnt, .phys file range =>
      match findValue values id, assign id with
      | some v, some s =>
          decide (cnt > 0 ∧ off + cnt ≤ v.dwords) &&
          (v.file == file) && (range.start == s + off) && (range.dwords == cnt)
      | _, _ => false
  | .phys f1 r1, .phys f2 r2 => (f1 == f2) && (r1 == r2)
  | .named n1, .named n2 => n1 == n2
  | .imm i1, .imm i2 => i1 == i2
  | .label l1, .label l2 => l1 == l2
  | _, _ => false

/-! ## Soundness Theorems -/

theorem intervalsDisjoint_iff {a b : RegRange}
    (ha : a.dwords > 0) (hb : b.dwords > 0) :
    (∀ r, ¬(a.contains r ∧ b.contains r)) ↔
      (a.start + a.dwords ≤ b.start ∨ b.start + b.dwords ≤ a.start) := by
  constructor
  · intro h
    by_cases h1 : a.start + a.dwords ≤ b.start
    · exact Or.inl h1
    · by_cases h2 : b.start + b.dwords ≤ a.start
      · exact Or.inr h2
      · exfalso
        have hcon := h (max a.start b.start)
        apply hcon
        unfold RegRange.contains
        omega
  · intro h r ⟨hca, hcb⟩
    unfold RegRange.contains at hca hcb
    omega

theorem intervalsDisjointBool_eq_true_iff (a b : RegRange) :
    intervalsDisjointBool a b = true ↔ intervalsDisjoint a b := by
  unfold intervalsDisjointBool intervalsDisjoint
  simp

theorem checkAllocation_split {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true) :
    (∀ v ∈ prob.values, checkValue prob.limit assign v = true) ∧
    (∀ e ∈ prob.interferes, checkInterferenceEdge prob.values assign e = true) ∧
    (∀ b ∈ prob.physBlocks, checkPhysBlock prob.values assign b = true) ∧
    (∀ p ∈ prob.asyncConflicts, checkAsyncPair prob.values assign p = true) := by
  unfold checkAllocation at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

theorem checkAllocation_sound_disjoint {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {u v : Nat} {vu vv : ValueSpec}
    (hedge : (u, v) ∈ prob.interferes)
    (hne : u ≠ v)
    (hvu : vu ∈ prob.values) (hvu_id : vu.id = u)
    (hvv : vv ∈ prob.values) (hvv_id : vv.id = v)
    (hfile : vu.file = vv.file) :
    ∃ su sv, assign u = some su ∧ assign v = some sv ∧
      intervalsDisjoint ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩ := by
  have hcheck := (checkAllocation_split h).2.1 (u, v) hedge
  unfold checkInterferenceEdge at hcheck
  have hne_b : (u == v) = false := beq_false_of_ne hne
  simp only [hne_b, Bool.false_eq_true, ↓reduceIte, List.all_eq_true] at hcheck
  have h1 := hcheck vu hvu
  have hvu_bne : (vu.id != u) = false := by simp [bne, hvu_id]
  simp only [hvu_bne, Bool.false_eq_true, ↓reduceIte, List.all_eq_true] at h1
  have h2 := h1 vv hvv
  have hvv_bne : (vv.id != v) = false := by simp [bne, hvv_id]
  have hfile_bne : (vu.file != vv.file) = false := by simp [bne, hfile]
  simp only [hvv_bne, hfile_bne, Bool.or_false, Bool.false_eq_true, ↓reduceIte] at h2
  cases hu : assign u with
  | none => simp [hu] at h2
  | some su =>
      cases hv : assign v with
      | none => simp [hu, hv] at h2
      | some sv =>
          simp only [hu, hv] at h2
          exact ⟨su, sv, rfl, rfl, (intervalsDisjointBool_eq_true_iff _ _).mp h2⟩

theorem checkAllocation_sound_bounds {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {v : ValueSpec} (hv : v ∈ prob.values) :
    ∃ s, assign v.id = some s ∧ s + v.dwords ≤ prob.limit v.file := by
  have hval := (checkAllocation_split h).1 v hv
  unfold checkValue at hval
  cases ha : assign v.id with
  | none => simp [ha] at hval
  | some s =>
      simp only [ha, Bool.and_eq_true, decide_eq_true_eq] at hval
      exact ⟨s, rfl, hval.1.1.2⟩

theorem checkAllocation_sound_align {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {v : ValueSpec} (hv : v ∈ prob.values) :
    ∃ s, assign v.id = some s ∧ max 1 v.align ∣ s := by
  have hval := (checkAllocation_split h).1 v hv
  unfold checkValue at hval
  cases ha : assign v.id with
  | none => simp [ha] at hval
  | some s =>
      simp only [ha, Bool.and_eq_true, decide_eq_true_eq] at hval
      exact ⟨s, rfl, Nat.dvd_of_mod_eq_zero hval.1.2⟩

theorem checkAllocation_sound_pinned {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {v : ValueSpec} {p : Nat} (hv : v ∈ prob.values) (hpin : v.pinned = some p) :
    assign v.id = some p := by
  have hval := (checkAllocation_split h).1 v hv
  unfold checkValue at hval
  cases ha : assign v.id with
  | none => simp [ha] at hval
  | some s =>
      simp only [ha, hpin, Bool.and_eq_true, decide_eq_true_eq] at hval
      rw [hval.2]

theorem checkAllocation_sound_phys_disjoint {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {vId : Nat} {physFile : RegFile} {physRange : RegRange} {v : ValueSpec}
    (hblk : (vId, physFile, physRange) ∈ prob.physBlocks)
    (hv : v ∈ prob.values) (hv_id : v.id = vId) (hv_file : v.file = physFile) :
    ∃ s, assign vId = some s ∧ intervalsDisjoint ⟨s, v.dwords⟩ physRange := by
  have hcheck := (checkAllocation_split h).2.2.1 (vId, physFile, physRange) hblk
  unfold checkPhysBlock at hcheck
  simp only [List.all_eq_true] at hcheck
  have h1 := hcheck v hv
  have hv_bne : (v.id != vId) = false := by simp [bne, hv_id]
  have hf_bne : (v.file != physFile) = false := by simp [bne, hv_file]
  simp only [hv_bne, hf_bne, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h1
  cases ha : assign vId with
  | none => simp [ha] at h1
  | some s =>
      simp only [ha] at h1
      exact ⟨s, rfl, (intervalsDisjointBool_eq_true_iff _ _).mp h1⟩

theorem checkAllocation_sound_async_disjoint {prob : AllocProblem} {assign : Nat → Option Nat}
    (h : checkAllocation prob assign = true)
    {u v : Nat} {vu vv : ValueSpec}
    (hasync : (u, v) ∈ prob.asyncConflicts)
    (hvu : vu ∈ prob.values) (hvu_id : vu.id = u)
    (hvv : vv ∈ prob.values) (hvv_id : vv.id = v)
    (hfile : vu.file = vv.file) :
    ∃ su sv, assign u = some su ∧ assign v = some sv ∧
      intervalsDisjoint ⟨su, vu.dwords⟩ ⟨sv, vv.dwords⟩ := by
  have hcheck := (checkAllocation_split h).2.2.2 (u, v) hasync
  unfold checkAsyncPair at hcheck
  simp only [List.all_eq_true] at hcheck
  have h1 := hcheck vu hvu
  have hvu_bne : (vu.id != u) = false := by simp [bne, hvu_id]
  simp only [hvu_bne, Bool.false_eq_true, ↓reduceIte, List.all_eq_true] at h1
  have h2 := h1 vv hvv
  have hvv_bne : (vv.id != v) = false := by simp [bne, hvv_id]
  have hf_bne : (vu.file != vv.file) = false := by simp [bne, hfile]
  simp only [hvv_bne, hf_bne, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h2
  cases hu : assign u with
  | none => simp [hu] at h2
  | some su =>
      cases hv : assign v with
      | none => simp [hu, hv] at h2
      | some sv =>
          simp only [hu, hv] at h2
          exact ⟨su, sv, rfl, rfl, (intervalsDisjointBool_eq_true_iff _ _).mp h2⟩

theorem checkRewrite_sound {values : List ValueSpec} {assign : Nat → Option Nat}
    {vOp : VirtOperand} {pOp : PhysOperand}
    (h : checkRewrite values assign vOp pOp = true) :
    operandImage values assign vOp = some pOp := by
  cases vOp <;> cases pOp <;> simp only [checkRewrite, operandImage] at h ⊢
  · rename_i id file range
    cases hf : findValue values id with
    | none => simp [hf] at h
    | some v =>
        cases ha : assign id with
        | none => simp [hf, ha] at h
        | some s =>
            simp only [hf, ha, Bool.and_eq_true, beq_iff_eq] at h
            rcases range with ⟨rs, rd⟩
            simp only at h
            rcases h with ⟨⟨rfl, rfl⟩, rfl⟩
            rfl
  · cases h
  · cases h
  · cases h
  · rename_i id off cnt file range
    cases hf : findValue values id with
    | none => simp [hf] at h
    | some v =>
        cases ha : assign id with
        | none => simp [hf, ha] at h
        | some s =>
            simp only [hf, ha, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
            rcases range with ⟨rs, rd⟩
            simp only at h
            rcases h with ⟨⟨⟨hbounds, rfl⟩, rfl⟩, rfl⟩
            simp [hbounds]
  · cases h
  · cases h
  · cases h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨rfl, rfl⟩
    rfl
  · cases h
  · cases h
  · cases h
  · cases h
  · simp only [beq_iff_eq] at h
    subst h; rfl
  · cases h
  · cases h
  · cases h
  · cases h
  · simp only [beq_iff_eq] at h
    subst h; rfl
  · cases h
  · cases h
  · cases h
  · cases h
  · simp only [beq_iff_eq] at h
    subst h; rfl

end Mica.RegAlloc
