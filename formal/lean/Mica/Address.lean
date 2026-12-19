namespace Mica.Address

/-- High 32 bits of unsigned 32x32->64 multiplication (`s_mul_hi_u32` / `v_mul_hi_u32`). -/
def mulHiU32 (a b : BitVec 32) : BitVec 32 :=
  ((a.zeroExtend 64 * b.zeroExtend 64) >>> 32).truncate 32

/-- Unsigned 32-bit addition carry-out into `SCC` (`s_add_u32`). -/
def sAddU32Carry (a b : BitVec 32) : Bool :=
  decide (a.toNat + b.toNat ≥ 2 ^ 32)

/-- Signed 32-bit addition overflow flag into `SCC` (`s_add_i32`). -/
def sAddI32SignedOverflow (a b : BitVec 32) : Bool :=
  decide (a.toInt + b.toInt < -(2 ^ 31 : Int) ∨ a.toInt + b.toInt ≥ (2 ^ 31 : Int))

/-- Signed 24-bit multiply (`v_mul_i32_i24`): sign-extends low 24 bits of each operand to 32 bits. -/
def mulI32I24 (a b : BitVec 32) : BitVec 32 :=
  (a.truncate 24).signExtend 32 * (b.truncate 24).signExtend 32

theorem append32_toNat (hi lo : BitVec 32) :
    ((hi ++ lo : BitVec 64)).toNat = hi.toNat * 2 ^ 32 + lo.toNat := by
  rw [BitVec.toNat_append, ← Nat.shiftLeft_add_eq_or_of_lt lo.isLt, Nat.shiftLeft_eq]

theorem mul64_split_exact (a b : BitVec 32) :
    (mulHiU32 a b ++ (a * b) : BitVec 64) = a.zeroExtend 64 * b.zeroExtend 64 := by
  apply BitVec.eq_of_toNat_eq
  rw [append32_toNat]
  unfold mulHiU32
  have ha : a.toNat < 2 ^ 32 := a.isLt
  have hb : b.toNat < 2 ^ 32 := b.isLt
  have hprod_lt : a.toNat * b.toNat < 2 ^ 64 := by
    have h1 : a.toNat * b.toNat < 2 ^ 32 * 2 ^ 32 := Nat.mul_lt_mul'' ha hb
    simpa using h1
  have hdiv_lt : (a.toNat * b.toNat) / 2 ^ 32 < 2 ^ 32 := by
    refine (Nat.div_lt_iff_lt_mul (by decide : 0 < 2 ^ 32)).mpr ?_
    simpa using hprod_lt
  have h64 : (a.zeroExtend 64 * b.zeroExtend 64).toNat = a.toNat * b.toNat := by
    simp only [BitVec.toNat_mul, BitVec.zeroExtend, BitVec.toNat_setWidth]
    have ha64 : a.toNat % 2 ^ 64 = a.toNat := Nat.mod_eq_of_lt (by omega)
    have hb64 : b.toNat % 2 ^ 64 = b.toNat := Nat.mod_eq_of_lt (by omega)
    rw [ha64, hb64, Nat.mod_eq_of_lt hprod_lt]
  have hhi : (((a.zeroExtend 64 * b.zeroExtend 64) >>> 32).truncate 32).toNat =
      (a.toNat * b.toNat) / 2 ^ 32 := by
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      h64, Nat.shiftRight_eq_div_pow]
    exact Nat.mod_eq_of_lt hdiv_lt
  have hlo : (a * b).toNat = (a.toNat * b.toNat) % 2 ^ 32 := by
    rw [BitVec.toNat_mul]
  rw [hhi, hlo, h64]
  have hdiv := Nat.div_add_mod (a.toNat * b.toNat) (2 ^ 32)
  rw [Nat.mul_comm] at hdiv
  exact hdiv

theorem add64_with_carry_exact (aLo aHi bLo bHi : BitVec 32) :
    let carry := sAddU32Carry aLo bLo
    let rLo := aLo + bLo
    let rHi := aHi + bHi + (if carry then 1 else 0)
    (rHi ++ rLo : BitVec 64) = (aHi ++ aLo) + (bHi ++ bLo) := by
  dsimp only
  apply BitVec.eq_of_toNat_eq
  have haLo : aLo.toNat < 2 ^ 32 := aLo.isLt
  have hbLo : bLo.toNat < 2 ^ 32 := bLo.isLt
  have haHi : aHi.toNat < 2 ^ 32 := aHi.isLt
  have hbHi : bHi.toNat < 2 ^ 32 := bHi.isLt
  have h1 : (1 : BitVec 32).toNat = 1 := rfl
  have h0 : (0 : BitVec 32).toNat = 0 := rfl
  unfold sAddU32Carry
  by_cases hcarry : aLo.toNat + bLo.toNat ≥ 2 ^ 32
  · simp only [hcarry, decide_true, ↓reduceIte, append32_toNat, BitVec.toNat_add, h1]
    omega
  · simp only [hcarry, decide_false, Bool.false_eq_true, ↓reduceIte, append32_toNat,
      BitVec.toNat_add, h0]
    omega

theorem signExtend24_exact_of_bounds {x : BitVec 32}
    (hlo : -8388608 ≤ x.toInt) (hhi : x.toInt < 8388608) :
    (x.truncate 24).signExtend 32 = x := by
  apply BitVec.eq_of_toInt_eq
  rw [BitVec.toInt_signExtend, BitVec.truncate, BitVec.toInt_setWidth]
  have hmin : min 32 24 = 24 := by decide
  rw [hmin]
  rw [BitVec.toInt_eq_toNat_cond] at hlo hhi ⊢
  simp only [Int.bmod]
  have hxlt : x.toNat < 2 ^ 32 := x.isLt
  split at hlo <;> split at hhi <;> omega

theorem mul24_signed_exact {a b : BitVec 32}
    (ha_lo : -8388608 ≤ a.toInt) (ha_hi : a.toInt < 8388608)
    (hb_lo : -8388608 ≤ b.toInt) (hb_hi : b.toInt < 8388608) :
    mulI32I24 a b = a * b := by
  unfold mulI32I24
  rw [signExtend24_exact_of_bounds ha_lo ha_hi, signExtend24_exact_of_bounds hb_lo hb_hi]

theorem mul24_signed_truncation_counterexample :
    mulI32I24 (BitVec.ofNat 32 (1 <<< 23)) (BitVec.ofNat 32 1) ≠
      BitVec.ofNat 32 (1 <<< 23) * BitVec.ofNat 32 1 := by
  decide

theorem mubuf_active_access_in_bounds {base size voff width align k : Nat}
    (hbuf : base + size ≤ 2 ^ 64)
    (hoff : voff + width ≤ size)
    (halign : align ∣ voff)
    (hk : k < width) :
    base + voff + k < base + size ∧ base + voff + k < 2 ^ 64 ∧ align ∣ voff := by
  exact ⟨by omega, by omega, halign⟩

theorem s_add_i32_carry_counterexample :
    ∃ a b : BitVec 32, sAddI32SignedOverflow a b ≠ sAddU32Carry a b := by
  refine ⟨BitVec.ofNat 32 0x40000000, BitVec.ofNat 32 0x40000000, ?_⟩
  decide

end Mica.Address
