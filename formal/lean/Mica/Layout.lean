namespace Mica.Layout

/-- Affine multi-dimensional coordinate-to-element-index layout. -/
structure Layout where
  shape : List Nat
  stride : List Nat
  deriving Repr, BEq, DecidableEq

/-- Every shape extent is strictly positive. -/
def validShape (shape : List Nat) : Prop :=
  ∀ d ∈ shape, d > 0

/-- Decidable check for positive shape extents. -/
def validShapeBool (shape : List Nat) : Bool :=
  shape.all (fun d => decide (d > 0))

/-- Logical coordinates are in bounds for every dimension of `shape`. -/
inductive validCoords : List Nat → List Nat → Prop where
  | nil : validCoords [] []
  | cons {s c : Nat} {ss cs : List Nat} :
      c < s → validCoords ss cs → validCoords (s :: ss) (c :: cs)

/-- Affine linear element offset: `sum (c_i * stride_i)`. -/
def offset : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | d :: ds, c :: cs => c * d + offset ds cs

/-- Signed-stride affine evaluation for negative-stride analysis. -/
def offsetInt : List Int → List Nat → Int
  | [], _ => 0
  | _, [] => 0
  | d :: ds, c :: cs => (c : Int) * d + offsetInt ds cs

/-- Total number of logical elements: product of shape extents. -/
def size : List Nat → Nat
  | [] => 1
  | s :: ss => s * size ss

/-- Maximum linear element offset across all valid coordinates. -/
def maxOffset : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | s :: ss, d :: ds => (s - 1) * d + maxOffset ss ds

/-- Minimum linear span required in backing memory: `1 + sum ((s_i - 1) * stride_i)`. -/
def cosize (shape stride : List Nat) : Nat :=
  1 + maxOffset shape stride

/-- Row-major (C-contiguous) strides for `shape`. -/
def rowMajorStrides : List Nat → List Nat
  | [] => []
  | _ :: ss => size ss :: rowMajorStrides ss

/-- Helper for column-major strides with running accumulator. -/
def colMajorStridesAux (acc : Nat) : List Nat → List Nat
  | [] => []
  | s :: ss => acc :: colMajorStridesAux (acc * s) ss

/-- Column-major (Fortran-contiguous) strides for `shape`. -/
def colMajorStrides (shape : List Nat) : List Nat :=
  colMajorStridesAux 1 shape

/-- Row-major layout for `shape`. -/
def rowMajor (shape : List Nat) : Layout :=
  ⟨shape, rowMajorStrides shape⟩

/-- Column-major layout for `shape`. -/
def colMajor (shape : List Nat) : Layout :=
  ⟨shape, colMajorStrides shape⟩

/-- 2D row-major layout with `pad` trailing padding elements per row. -/
def padded2D (rows cols pad : Nat) : Layout :=
  ⟨[rows, cols], [cols + pad, 1]⟩

/-- Splits a 2D layout into `(outer_tile_grid, inner_tile_layout)`. -/
def tile2D (L : Layout) (tm tn : Nat) : Layout × Layout :=
  match L.shape, L.stride with
  | [m, n], [sm, sn] =>
      (⟨[m / tm, n / tn], [sm * tm, sn * tn]⟩, ⟨[tm, tn], [sm, sn]⟩)
  | _, _ => (L, L)

/-- Byte offset for logical coordinates given `elemBytes` bytes per element. -/
def byteOffset (stride coords : List Nat) (elemBytes : Nat) : Nat :=
  offset stride coords * elemBytes

/-- Mixed-radix sorted non-aliasing predicate matching `SwizzledLayout.__post_init__`.
Each pair is `(stride, extent)`. -/
def radixSortedOk : List (Nat × Nat) → Nat → Prop
  | [], _ => True
  | (d, s) :: rest, span =>
      s > 0 ∧ (s > 1 → d ≥ span) ∧ radixSortedOk rest (span + (s - 1) * d)

/-- Executable version of `radixSortedOk`. -/
def radixSortedOkBool : List (Nat × Nat) → Nat → Bool
  | [], _ => true
  | (d, s) :: rest, span =>
      decide (s > 0) && (if s > 1 then decide (d ≥ span) else true) &&
        radixSortedOkBool rest (span + (s - 1) * d)

theorem radixSortedOkBool_eq_true_iff (ps : List (Nat × Nat)) (span : Nat) :
    radixSortedOkBool ps span = true ↔ radixSortedOk ps span := by
  induction ps generalizing span with
  | nil => simp [radixSortedOkBool, radixSortedOk]
  | cons pair rest ih =>
      rcases pair with ⟨d, s⟩
      simp only [radixSortedOkBool, radixSortedOk, Bool.and_eq_true, decide_eq_true_eq, ih]
      by_cases hs : s > 1
      · simp [hs, and_assoc]
      · simp [hs]

/-- Exhaustive list of all valid coordinates for `shape`. -/
def allValidCoords : List Nat → List (List Nat)
  | [] => [[]]
  | s :: ss =>
      (List.range s).flatMap fun c =>
        (allValidCoords ss).map fun cs => c :: cs

theorem size_pos {shape : List Nat} (h : validShape shape) : size shape > 0 := by
  induction shape with
  | nil => simp [size]
  | cons s ss ih =>
      have hs : s > 0 := h s (List.mem_cons_self ..)
      have hss : validShape ss := fun d hd => h d (List.mem_cons_of_mem s hd)
      have hsz : size ss > 0 := ih hss
      simp only [size]
      exact Nat.mul_pos hs hsz

theorem validCoords_length {shape coords : List Nat} (h : validCoords shape coords) :
    coords.length = shape.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]

theorem mem_allValidCoords_iff (shape coords : List Nat) :
    coords ∈ allValidCoords shape ↔ validCoords shape coords := by
  induction shape generalizing coords with
  | nil =>
      simp only [allValidCoords, List.mem_singleton]
      constructor
      · intro h; subst h; exact validCoords.nil
      · intro h; cases h; rfl
  | cons s ss ih =>
      simp only [allValidCoords, List.mem_flatMap, List.mem_map, List.mem_range]
      constructor
      · rintro ⟨c, hc, cs, hcs, rfl⟩
        exact validCoords.cons hc ((ih cs).mp hcs)
      · intro h
        cases h with
        | cons hc hcs =>
            exact ⟨_, hc, _, (ih _).mpr hcs, rfl⟩

theorem offset_le_maxOffset :
    ∀ {shape stride c : List Nat},
      shape.length = stride.length →
      validCoords shape c →
      offset stride c ≤ maxOffset shape stride := by
  intro shape
  induction shape with
  | nil =>
      intro stride c hlen hc
      cases stride with
      | nil => cases hc; simp [offset, maxOffset]
      | cons _ _ => simp at hlen
  | cons s ss ih =>
      intro stride c hlen hc
      cases stride with
      | nil => simp at hlen
      | cons d ds =>
          cases hc with
          | cons hx hcs =>
              simp only [List.length_cons, Nat.succ.injEq] at hlen
              simp only [offset, maxOffset]
              have h1 : _ ≤ s - 1 := Nat.le_sub_one_of_lt hx
              have h2 : _ * d ≤ (s - 1) * d := Nat.mul_le_mul_right d h1
              have h3 : offset ds _ ≤ maxOffset ss ds := ih hlen hcs
              exact Nat.add_le_add h2 h3

theorem offset_lt_cosize {shape stride c : List Nat}
    (hlen : shape.length = stride.length)
    (_hshape : validShape shape)
    (hc : validCoords shape c) :
    offset stride c < cosize shape stride := by
  have hle := offset_le_maxOffset hlen hc
  unfold cosize
  omega

theorem offset_maxCoord_eq_maxOffset :
    ∀ (shape stride : List Nat),
      offset stride (shape.map (· - 1)) = maxOffset shape stride := by
  intro shape
  induction shape with
  | nil =>
      intro stride
      cases stride <;> simp [offset, maxOffset]
  | cons s ss ih =>
      intro stride
      cases stride with
      | nil => simp [offset, maxOffset]
      | cons d ds =>
          simp only [List.map_cons, offset, maxOffset]
          rw [ih ds]

theorem maxCoord_offset_eq_cosize (shape stride : List Nat) :
    offset stride (shape.map (· - 1)) + 1 = cosize shape stride := by
  rw [offset_maxCoord_eq_maxOffset]
  unfold cosize
  omega

theorem rowMajor_offset_lt_size :
    ∀ {shape c : List Nat},
      validShape shape →
      validCoords shape c →
      offset (rowMajorStrides shape) c < size shape := by
  intro shape
  induction shape with
  | nil =>
      intro c _ hc
      cases hc
      simp [rowMajorStrides, offset, size]
  | cons s ss ih =>
      intro c hshape hc
      cases hc with
      | cons hx hcs =>
          rename_i x cs
          have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
          have hsub : offset (rowMajorStrides ss) cs < size ss := ih hss hcs
          simp only [rowMajorStrides, offset, size]
          have hle : x + 1 ≤ s := hx
          have hmul : (x + 1) * size ss ≤ s * size ss := Nat.mul_le_mul_right (size ss) hle
          rw [Nat.add_mul, Nat.one_mul] at hmul
          omega

theorem rowMajor_injective :
    ∀ {shape c1 c2 : List Nat},
      validShape shape →
      validCoords shape c1 →
      validCoords shape c2 →
      offset (rowMajorStrides shape) c1 = offset (rowMajorStrides shape) c2 →
      c1 = c2 := by
  intro shape
  induction shape with
  | nil =>
      intro c1 c2 _ hc1 hc2 _
      cases hc1; cases hc2; rfl
  | cons s ss ih =>
      intro c1 c2 hshape hc1 hc2 heq
      cases hc1 with
      | cons hx1 hcs1 =>
          cases hc2 with
          | cons hx2 hcs2 =>
              rename_i x1 cs1 x2 cs2
              have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
              have h1 : offset (rowMajorStrides ss) cs1 < size ss := rowMajor_offset_lt_size hss hcs1
              have h2 : offset (rowMajorStrides ss) cs2 < size ss := rowMajor_offset_lt_size hss hcs2
              simp only [rowMajorStrides, offset] at heq
              have hx_eq : x1 = x2 := by
                rcases Nat.lt_trichotomy x1 x2 with hlt | hsame | hgt
                · have hstep : (x1 + 1) * size ss ≤ x2 * size ss :=
                    Nat.mul_le_mul_right (size ss) hlt
                  rw [Nat.add_mul, Nat.one_mul] at hstep
                  omega
                · exact hsame
                · have hstep : (x2 + 1) * size ss ≤ x1 * size ss :=
                    Nat.mul_le_mul_right (size ss) hgt
                  rw [Nat.add_mul, Nat.one_mul] at hstep
                  omega
              subst hx_eq
              have hcs_off : offset (rowMajorStrides ss) cs1 = offset (rowMajorStrides ss) cs2 := by
                omega
              have hcs_eq := ih hss hcs1 hcs2 hcs_off
              subst hcs_eq
              rfl

theorem rowMajor_bijective :
    ∀ {shape : List Nat} {n : Nat},
      validShape shape →
      n < size shape →
      ∃ c, validCoords shape c ∧ offset (rowMajorStrides shape) c = n := by
  intro shape
  induction shape with
  | nil =>
      intro n _ hn
      simp only [size] at hn
      refine ⟨[], validCoords.nil, ?_⟩
      simp only [rowMajorStrides, offset]
      omega
  | cons s ss ih =>
      intro n hshape hn
      have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
      have hsz : size ss > 0 := size_pos hss
      simp only [size] at hn
      have hr : n % size ss < size ss := Nat.mod_lt n hsz
      have hq : n / size ss < s := (Nat.div_lt_iff_lt_mul hsz).mpr hn
      obtain ⟨cs, hcs, hcs_eq⟩ := ih hss hr
      refine ⟨(n / size ss) :: cs, validCoords.cons hq hcs, ?_⟩
      simp only [rowMajorStrides, offset]
      rw [hcs_eq]
      have hdiv := Nat.div_add_mod n (size ss)
      rw [Nat.mul_comm] at hdiv
      exact hdiv

theorem rowMajor_cosize_eq_size :
    ∀ {shape : List Nat},
      validShape shape →
      cosize shape (rowMajorStrides shape) = size shape := by
  intro shape
  induction shape with
  | nil =>
      intro _
      simp [cosize, maxOffset, size]
  | cons s ss ih =>
      intro hshape
      have hs : s > 0 := hshape s (List.mem_cons_self ..)
      have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
      have hih := ih hss
      unfold cosize at hih ⊢
      simp only [rowMajorStrides, maxOffset, size]
      have h1 : 1 + ((s - 1) * size ss + maxOffset ss (rowMajorStrides ss))
          = (s - 1) * size ss + (1 + maxOffset ss (rowMajorStrides ss)) := by omega
      rw [h1, hih]
      have h2 : (s - 1) * size ss + size ss = ((s - 1) + 1) * size ss := by
        rw [Nat.add_mul, Nat.one_mul]
      rw [h2, Nat.sub_add_cancel hs]

theorem colMajorStridesAux_eq_map (acc : Nat) :
    ∀ (shape : List Nat),
      colMajorStridesAux acc shape = (colMajorStrides shape).map (acc * ·) := by
  intro shape
  induction shape generalizing acc with
  | nil => simp [colMajorStrides, colMajorStridesAux]
  | cons s ss ih =>
      simp only [colMajorStrides, colMajorStridesAux, List.map_cons, Nat.mul_one]
      congr 1
      rw [ih (acc * s), ih (1 * s), List.map_map]
      apply List.map_congr_left
      intro x _
      simp [Nat.mul_assoc]

theorem offset_map_mul (k : Nat) :
    ∀ (ds cs : List Nat),
      offset (ds.map (k * ·)) cs = k * offset ds cs := by
  intro ds
  induction ds with
  | nil =>
      intro cs
      simp [offset]
  | cons d ds ih =>
      intro cs
      cases cs with
      | nil => simp [offset]
      | cons c cs =>
          simp only [List.map_cons, offset]
          rw [ih cs, Nat.mul_add]
          have hmul : c * (k * d) = k * (c * d) := by
            rw [← Nat.mul_assoc, Nat.mul_comm c k, Nat.mul_assoc]
          rw [hmul]

theorem maxOffset_map_mul (k : Nat) :
    ∀ (shape ds : List Nat),
      maxOffset shape (ds.map (k * ·)) = k * maxOffset shape ds := by
  intro shape
  induction shape with
  | nil =>
      intro ds
      simp [maxOffset]
  | cons s ss ih =>
      intro ds
      cases ds with
      | nil => simp [maxOffset]
      | cons d ds =>
          simp only [List.map_cons, maxOffset]
          rw [ih ds, Nat.mul_add]
          have hmul : (s - 1) * (k * d) = k * ((s - 1) * d) := by
            rw [← Nat.mul_assoc, Nat.mul_comm (s - 1) k, Nat.mul_assoc]
          rw [hmul]

theorem colMajorStrides_cons (s : Nat) (ss : List Nat) :
    colMajorStrides (s :: ss) = 1 :: (colMajorStrides ss).map (s * ·) := by
  unfold colMajorStrides
  simp only [colMajorStridesAux, Nat.one_mul]
  rw [colMajorStridesAux_eq_map s ss]
  rfl

theorem colMajor_offset_lt_size :
    ∀ {shape c : List Nat},
      validShape shape →
      validCoords shape c →
      offset (colMajorStrides shape) c < size shape := by
  intro shape
  induction shape with
  | nil =>
      intro c _ hc
      cases hc
      simp [colMajorStrides, colMajorStridesAux, offset, size]
  | cons s ss ih =>
      intro c hshape hc
      cases hc with
      | cons hx hcs =>
          rename_i x cs
          have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
          have hsub : offset (colMajorStrides ss) cs < size ss := ih hss hcs
          rw [colMajorStrides_cons]
          simp only [offset, Nat.mul_one, offset_map_mul, size]
          have hle : offset (colMajorStrides ss) cs + 1 ≤ size ss := hsub
          have hmul : s * (offset (colMajorStrides ss) cs + 1) ≤ s * size ss :=
            Nat.mul_le_mul_left s hle
          rw [Nat.mul_add, Nat.mul_one] at hmul
          omega

theorem colMajor_injective :
    ∀ {shape c1 c2 : List Nat},
      validShape shape →
      validCoords shape c1 →
      validCoords shape c2 →
      offset (colMajorStrides shape) c1 = offset (colMajorStrides shape) c2 →
      c1 = c2 := by
  intro shape
  induction shape with
  | nil =>
      intro c1 c2 _ hc1 hc2 _
      cases hc1; cases hc2; rfl
  | cons s ss ih =>
      intro c1 c2 hshape hc1 hc2 heq
      cases hc1 with
      | cons hx1 hcs1 =>
          cases hc2 with
          | cons hx2 hcs2 =>
              rename_i x1 cs1 x2 cs2
              have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
              rw [colMajorStrides_cons] at heq
              simp only [offset, Nat.mul_one, offset_map_mul] at heq
              have hr_eq : offset (colMajorStrides ss) cs1 = offset (colMajorStrides ss) cs2 := by
                rcases Nat.lt_trichotomy (offset (colMajorStrides ss) cs1)
                    (offset (colMajorStrides ss) cs2) with hlt | hsame | hgt
                · have hstep : s * (offset (colMajorStrides ss) cs1 + 1) ≤
                      s * offset (colMajorStrides ss) cs2 :=
                    Nat.mul_le_mul_left s hlt
                  rw [Nat.mul_add, Nat.mul_one] at hstep
                  omega
                · exact hsame
                · have hstep : s * (offset (colMajorStrides ss) cs2 + 1) ≤
                      s * offset (colMajorStrides ss) cs1 :=
                    Nat.mul_le_mul_left s hgt
                  rw [Nat.mul_add, Nat.mul_one] at hstep
                  omega
              rw [hr_eq] at heq
              have hx_eq : x1 = x2 := by omega
              subst hx_eq
              have hcs_eq := ih hss hcs1 hcs2 hr_eq
              subst hcs_eq
              rfl

theorem colMajor_bijective :
    ∀ {shape : List Nat} {n : Nat},
      validShape shape →
      n < size shape →
      ∃ c, validCoords shape c ∧ offset (colMajorStrides shape) c = n := by
  intro shape
  induction shape with
  | nil =>
      intro n _ hn
      simp only [size] at hn
      refine ⟨[], validCoords.nil, ?_⟩
      simp only [colMajorStrides, colMajorStridesAux, offset]
      omega
  | cons s ss ih =>
      intro n hshape hn
      have hs : s > 0 := hshape s (List.mem_cons_self ..)
      have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
      simp only [size] at hn
      have hr : n % s < s := Nat.mod_lt n hs
      have hq : n / s < size ss := by
        refine (Nat.div_lt_iff_lt_mul hs).mpr ?_
        rw [Nat.mul_comm]
        exact hn
      obtain ⟨cs, hcs, hcs_eq⟩ := ih hss hq
      refine ⟨(n % s) :: cs, validCoords.cons hr hcs, ?_⟩
      rw [colMajorStrides_cons]
      simp only [offset, Nat.mul_one, offset_map_mul]
      rw [hcs_eq]
      have hdiv := Nat.div_add_mod n s
      omega

theorem colMajor_cosize_eq_size :
    ∀ {shape : List Nat},
      validShape shape →
      cosize shape (colMajorStrides shape) = size shape := by
  intro shape
  induction shape with
  | nil =>
      intro _
      simp [cosize, maxOffset, size]
  | cons s ss ih =>
      intro hshape
      have hs : s > 0 := hshape s (List.mem_cons_self ..)
      have hss : validShape ss := fun d hd => hshape d (List.mem_cons_of_mem s hd)
      have hih := ih hss
      unfold cosize at hih ⊢
      rw [colMajorStrides_cons]
      simp only [maxOffset, Nat.mul_one, maxOffset_map_mul, size]
      have h1 : 1 + ((s - 1) + s * maxOffset ss (colMajorStrides ss))
          = s + s * maxOffset ss (colMajorStrides ss) := by omega
      rw [h1]
      have h2 : s + s * maxOffset ss (colMajorStrides ss)
          = s * (1 + maxOffset ss (colMajorStrides ss)) := by
        rw [Nat.mul_add, Nat.mul_one]
      rw [h2, hih]

theorem padded2D_injective {rows cols pad r1 c1 r2 c2 : Nat}
    (_hrows : rows > 0) (_hcols : cols > 0)
    (_hr1 : r1 < rows) (hc1 : c1 < cols)
    (_hr2 : r2 < rows) (hc2 : c2 < cols)
    (heq : r1 * (cols + pad) + c1 = r2 * (cols + pad) + c2) :
    r1 = r2 ∧ c1 = c2 := by
  have hr : r1 = r2 := by
    rcases Nat.lt_trichotomy r1 r2 with hlt | hsame | hgt
    · have hstep : (r1 + 1) * (cols + pad) ≤ r2 * (cols + pad) :=
        Nat.mul_le_mul_right (cols + pad) hlt
      rw [Nat.add_mul, Nat.one_mul] at hstep
      omega
    · exact hsame
    · have hstep : (r2 + 1) * (cols + pad) ≤ r1 * (cols + pad) :=
        Nat.mul_le_mul_right (cols + pad) hgt
      rw [Nat.add_mul, Nat.one_mul] at hstep
      omega
  subst hr
  exact ⟨rfl, by omega⟩

theorem padded2D_range {rows cols pad r c : Nat}
    (_hrows : rows > 0) (hcols : cols > 0)
    (hr : r < rows) (hc : c < cols) :
    r * (cols + pad) + c < cosize [rows, cols] [cols + pad, 1] ∧
      cosize [rows, cols] [cols + pad, 1] = (rows - 1) * (cols + pad) + cols := by
  have hcos : cosize [rows, cols] [cols + pad, 1] = (rows - 1) * (cols + pad) + cols := by
    simp only [cosize, maxOffset, Nat.mul_one, Nat.add_zero]
    omega
  refine ⟨?_, hcos⟩
  rw [hcos]
  have hrle : r ≤ rows - 1 := Nat.le_sub_one_of_lt hr
  have hmul : r * (cols + pad) ≤ (rows - 1) * (cols + pad) :=
    Nat.mul_le_mul_right (cols + pad) hrle
  omega

theorem tile2D_equiv {m n sm sn tm tn om on im in_ : Nat}
    (_htm : tm > 0) (_htn : tn > 0)
    (_hdm : tm ∣ m) (_hdn : tn ∣ n)
    (_hom : om < m / tm) (_hon : on < n / tn)
    (_him : im < tm) (_hin : in_ < tn) :
    offset [sm * tm, sn * tn] [om, on] + offset [sm, sn] [im, in_] =
      offset [sm, sn] [om * tm + im, on * tn + in_] := by
  simp only [offset, Nat.add_zero]
  have h1 : om * (sm * tm) = (om * tm) * sm := by
    rw [Nat.mul_comm sm tm, ← Nat.mul_assoc]
  have h2 : on * (sn * tn) = (on * tn) * sn := by
    rw [Nat.mul_comm sn tn, ← Nat.mul_assoc]
  rw [h1, h2, Nat.add_mul, Nat.add_mul]
  omega

theorem radix_sorted_injective_aux :
    ∀ (ps : List (Nat × Nat)) (span : Nat) (c1 c2 : List Nat) (r1 r2 : Nat),
      radixSortedOk ps span →
      r1 < span →
      r2 < span →
      validCoords (ps.map Prod.snd) c1 →
      validCoords (ps.map Prod.snd) c2 →
      r1 + offset (ps.map Prod.fst) c1 = r2 + offset (ps.map Prod.fst) c2 →
      r1 = r2 ∧ c1 = c2 := by
  intro ps
  induction ps with
  | nil =>
      intro span c1 c2 r1 r2 _ _ _ hc1 hc2 heq
      cases hc1; cases hc2
      simp only [List.map_nil, offset, Nat.add_zero] at heq
      exact ⟨heq, rfl⟩
  | cons p rest ih =>
      rcases p with ⟨d, s⟩
      intro span c1 c2 r1 r2 hok hr1 hr2 hc1 hc2 heq
      rcases hok with ⟨hs, hd_ge, hrest⟩
      cases hc1 with
      | cons hx1 hcs1 =>
          cases hc2 with
          | cons hx2 hcs2 =>
              rename_i x1 cs1 x2 cs2
              simp only [List.map_cons, offset] at heq
              have hle1 : x1 ≤ s - 1 := Nat.le_sub_one_of_lt hx1
              have hle2 : x2 ≤ s - 1 := Nat.le_sub_one_of_lt hx2
              have hm1 : x1 * d ≤ (s - 1) * d := Nat.mul_le_mul_right d hle1
              have hm2 : x2 * d ≤ (s - 1) * d := Nat.mul_le_mul_right d hle2
              have hr1' : r1 + x1 * d < span + (s - 1) * d := by omega
              have hr2' : r2 + x2 * d < span + (s - 1) * d := by omega
              have heq' : (r1 + x1 * d) + offset (rest.map Prod.fst) cs1 =
                  (r2 + x2 * d) + offset (rest.map Prod.fst) cs2 := by omega
              obtain ⟨hrx_eq, hcs_eq⟩ := ih (span + (s - 1) * d) cs1 cs2 (r1 + x1 * d) (r2 + x2 * d)
                hrest hr1' hr2' hcs1 hcs2 heq'
              subst hcs_eq
              by_cases hs1 : s = 1
              · subst hs1
                have hx10 : x1 = 0 := by omega
                have hx20 : x2 = 0 := by omega
                subst hx10; subst hx20
                exact ⟨by omega, rfl⟩
              · have hsgt : s > 1 := by omega
                have hd : d ≥ span := hd_ge hsgt
                have hx_eq : x1 = x2 := by
                  rcases Nat.lt_trichotomy x1 x2 with hlt | hsame | hgt
                  · have hstep : (x1 + 1) * d ≤ x2 * d := Nat.mul_le_mul_right d hlt
                    rw [Nat.add_mul, Nat.one_mul] at hstep
                    omega
                  · exact hsame
                  · have hstep : (x2 + 1) * d ≤ x1 * d := Nat.mul_le_mul_right d hgt
                    rw [Nat.add_mul, Nat.one_mul] at hstep
                    omega
                subst hx_eq
                exact ⟨by omega, rfl⟩

theorem radix_sorted_injective {ps : List (Nat × Nat)} {c1 c2 : List Nat}
    (hok : radixSortedOk ps 1)
    (hc1 : validCoords (ps.map Prod.snd) c1)
    (hc2 : validCoords (ps.map Prod.snd) c2)
    (heq : offset (ps.map Prod.fst) c1 = offset (ps.map Prod.fst) c2) :
    c1 = c2 := by
  have h := radix_sorted_injective_aux ps 1 c1 c2 0 0 hok (by omega) (by omega) hc1 hc2 (by omega)
  exact h.2

theorem byteOffset_aligned (stride c : List Nat) (elemBytes : Nat) :
    elemBytes ∣ byteOffset stride c elemBytes := by
  exact ⟨offset stride c, by simp [byteOffset, Nat.mul_comm]⟩

theorem byteOffset_end_le_cosize {shape stride c : List Nat} {elemBytes : Nat}
    (hlen : shape.length = stride.length)
    (hshape : validShape shape)
    (hc : validCoords shape c) :
    byteOffset stride c elemBytes + elemBytes ≤ cosize shape stride * elemBytes := by
  have hlt : offset stride c < cosize shape stride := offset_lt_cosize hlen hshape hc
  have hle : offset stride c + 1 ≤ cosize shape stride := hlt
  have hmul : (offset stride c + 1) * elemBytes ≤ cosize shape stride * elemBytes :=
    Nat.mul_le_mul_right elemBytes hle
  rw [Nat.add_mul, Nat.one_mul] at hmul
  exact hmul

theorem zeroStride_aliases :
    ∃ c1 c2, validCoords [2] c1 ∧ validCoords [2] c2 ∧ c1 ≠ c2 ∧
      offset [0] c1 = offset [0] c2 := by
  refine ⟨[0], [1], ?_, ?_, ?_, ?_⟩
  · exact validCoords.cons (by omega) validCoords.nil
  · exact validCoords.cons (by omega) validCoords.nil
  · decide
  · rfl

theorem negativeStride_not_nonneg :
    ∃ c, validCoords [2] c ∧ offsetInt [-1] c < 0 := by
  refine ⟨[1], ?_, ?_⟩
  · exact validCoords.cons (by omega) validCoords.nil
  · decide

end Mica.Layout
