import Lean.Meta.Basic
import Lean.Meta.ExprDefEq
import Lean.Util.CollectAxioms
import Lean.Data.Json
import Mica.Soundness
import Mica.SpecLock

/-!
# Axiom & Specification-Lock Auditor (`Mica.AuditAxioms`)

Run via `lake env lean Mica/AuditAxioms.lean`.
Verifies every theorem listed in `formal/specs/required_theorems.json`:
1. Present in the environment as a kernel `thmInfo` (never `axiomInfo`).
2. Definitionally equal (`Lean.Meta.isDefEq`) to its locked statement in `Mica.SpecLock`.
3. Uses exclusively allowed standard axioms (`propext`, `Classical.choice`, `Quot.sound`);
   rejects `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, and any custom axiom.
4. Prints a machine-readable JSON audit report to stdout.
-/

open Lean Meta

namespace Mica.AuditAxioms

private def allowedAxioms : List Name :=
  [`propext, `Classical.choice, `Quot.sound]

private def requiredEntries : List (Name × Name) := [
  (`Mica.Layout.offset_lt_cosize, `Mica.SpecLock.spec_Layout_offset_lt_cosize),
  (`Mica.Layout.maxCoord_offset_eq_cosize, `Mica.SpecLock.spec_Layout_maxCoord_offset_eq_cosize),
  (`Mica.Layout.rowMajor_offset_lt_size, `Mica.SpecLock.spec_Layout_rowMajor_offset_lt_size),
  (`Mica.Layout.rowMajor_injective, `Mica.SpecLock.spec_Layout_rowMajor_injective),
  (`Mica.Layout.rowMajor_bijective, `Mica.SpecLock.spec_Layout_rowMajor_bijective),
  (`Mica.Layout.rowMajor_cosize_eq_size, `Mica.SpecLock.spec_Layout_rowMajor_cosize_eq_size),
  (`Mica.Layout.colMajor_offset_lt_size, `Mica.SpecLock.spec_Layout_colMajor_offset_lt_size),
  (`Mica.Layout.colMajor_injective, `Mica.SpecLock.spec_Layout_colMajor_injective),
  (`Mica.Layout.colMajor_bijective, `Mica.SpecLock.spec_Layout_colMajor_bijective),
  (`Mica.Layout.colMajor_cosize_eq_size, `Mica.SpecLock.spec_Layout_colMajor_cosize_eq_size),
  (`Mica.Layout.padded2D_injective, `Mica.SpecLock.spec_Layout_padded2D_injective),
  (`Mica.Layout.padded2D_range, `Mica.SpecLock.spec_Layout_padded2D_range),
  (`Mica.Layout.tile2D_equiv, `Mica.SpecLock.spec_Layout_tile2D_equiv),
  (`Mica.Layout.radix_sorted_injective, `Mica.SpecLock.spec_Layout_radix_sorted_injective),
  (`Mica.Layout.radixSortedOkBool_eq_true_iff, `Mica.SpecLock.spec_Layout_radixSortedOkBool_eq_true_iff),
  (`Mica.Layout.byteOffset_aligned, `Mica.SpecLock.spec_Layout_byteOffset_aligned),
  (`Mica.Layout.byteOffset_end_le_cosize, `Mica.SpecLock.spec_Layout_byteOffset_end_le_cosize),
  (`Mica.Layout.zeroStride_aliases, `Mica.SpecLock.spec_Layout_zeroStride_aliases),
  (`Mica.Layout.negativeStride_not_nonneg, `Mica.SpecLock.spec_Layout_negativeStride_not_nonneg),
  (`Mica.Swizzle.swizzle_zero_bits, `Mica.SpecLock.spec_Swizzle_swizzle_zero_bits),
  (`Mica.Swizzle.swizzle_involution_of_disjoint, `Mica.SpecLock.spec_Swizzle_swizzle_involution_of_disjoint),
  (`Mica.Swizzle.swizzle_not_involution_when_overlapping, `Mica.SpecLock.spec_Swizzle_swizzle_not_involution_when_overlapping),
  (`Mica.Swizzle.swizzle_injective_of_ne, `Mica.SpecLock.spec_Swizzle_swizzle_injective_of_ne),
  (`Mica.Swizzle.swizzle_left_inv, `Mica.SpecLock.spec_Swizzle_swizzle_left_inv),
  (`Mica.Swizzle.swizzle_right_inv, `Mica.SpecLock.spec_Swizzle_swizzle_right_inv),
  (`Mica.Swizzle.swizzle_preserves_alignment, `Mica.SpecLock.spec_Swizzle_swizzle_preserves_alignment),
  (`Mica.Swizzle.swizzle_erases_bits_when_eq, `Mica.SpecLock.spec_Swizzle_swizzle_erases_bits_when_eq),
  (`Mica.Swizzle.swizzle_counterexample_span_12, `Mica.SpecLock.spec_Swizzle_swizzle_counterexample_span_12),
  (`Mica.Swizzle.swizzledLayout_injective, `Mica.SpecLock.spec_Swizzle_swizzledLayout_injective),
  (`Mica.Swizzle.swizzledLayout_bytesRequired_covers, `Mica.SpecLock.spec_Swizzle_swizzledLayout_bytesRequired_covers),
  (`Mica.Swizzle.gemm_v3_gfx942_conflict_free, `Mica.SpecLock.spec_Swizzle_gemm_v3_gfx942_conflict_free),
  (`Mica.Swizzle.gemm_v3_gfx950_conflict_free, `Mica.SpecLock.spec_Swizzle_gemm_v3_gfx950_conflict_free),
  (`Mica.Swizzle.gemm_v3_unswizzled_gfx942_conflicts, `Mica.SpecLock.spec_Swizzle_gemm_v3_unswizzled_gfx942_conflicts),
  (`Mica.Swizzle.gemm_v3_unswizzled_gfx950_conflicts, `Mica.SpecLock.spec_Swizzle_gemm_v3_unswizzled_gfx950_conflicts),
  (`Mica.Address.mul64_split_exact, `Mica.SpecLock.spec_Address_mul64_split_exact),
  (`Mica.Address.add64_with_carry_exact, `Mica.SpecLock.spec_Address_add64_with_carry_exact),
  (`Mica.Address.mul24_signed_exact, `Mica.SpecLock.spec_Address_mul24_signed_exact),
  (`Mica.Address.mul24_signed_truncation_counterexample, `Mica.SpecLock.spec_Address_mul24_signed_truncation_counterexample),
  (`Mica.Address.mubuf_active_access_in_bounds, `Mica.SpecLock.spec_Address_mubuf_active_access_in_bounds),
  (`Mica.Address.s_add_i32_carry_counterexample, `Mica.SpecLock.spec_Address_s_add_i32_carry_counterexample),
  (`Mica.RegAlloc.intervalsDisjoint_iff, `Mica.SpecLock.spec_RegAlloc_intervalsDisjoint_iff),
  (`Mica.RegAlloc.checkAllocation_sound_disjoint, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_disjoint),
  (`Mica.RegAlloc.checkAllocation_sound_bounds, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_bounds),
  (`Mica.RegAlloc.checkAllocation_sound_align, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_align),
  (`Mica.RegAlloc.checkAllocation_sound_pinned, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_pinned),
  (`Mica.RegAlloc.checkAllocation_sound_phys_disjoint, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_phys_disjoint),
  (`Mica.RegAlloc.checkAllocation_sound_async_disjoint, `Mica.SpecLock.spec_RegAlloc_checkAllocation_sound_async_disjoint),
  (`Mica.RegAlloc.checkRewrite_sound, `Mica.SpecLock.spec_RegAlloc_checkRewrite_sound)
]

private def lockedDefs : List (Name × Name) := [
  (`Mica.Layout.validShape, `Mica.SpecLock.lock_Layout_validShape),
  (`Mica.Layout.offset, `Mica.SpecLock.lock_Layout_offset),
  (`Mica.Layout.cosize, `Mica.SpecLock.lock_Layout_cosize),
  (`Mica.Layout.byteOffset, `Mica.SpecLock.lock_Layout_byteOffset),
  (`Mica.Swizzle.swizzleTerm, `Mica.SpecLock.lock_Swizzle_swizzleTerm),
  (`Mica.Swizzle.swizzle, `Mica.SpecLock.lock_Swizzle_swizzle),
  (`Mica.Swizzle.swizzleInv, `Mica.SpecLock.lock_Swizzle_swizzleInv),
  (`Mica.Swizzle.gemmV3WorstConflict, `Mica.SpecLock.lock_Swizzle_gemmV3WorstConflict),
  (`Mica.Address.mulHiU32, `Mica.SpecLock.lock_Address_mulHiU32),
  (`Mica.RegAlloc.intervalsDisjoint, `Mica.SpecLock.lock_RegAlloc_intervalsDisjoint),
  (`Mica.RegAlloc.checkValue, `Mica.SpecLock.lock_RegAlloc_checkValue),
  (`Mica.RegAlloc.checkInterferenceEdge, `Mica.SpecLock.lock_RegAlloc_checkInterferenceEdge),
  (`Mica.RegAlloc.checkRewrite, `Mica.SpecLock.lock_RegAlloc_checkRewrite),
  (`Mica.RegAlloc.checkAllocation, `Mica.SpecLock.lock_RegAlloc_checkAllocation),
  (`Mica.Layout.validShapeBool, `Mica.SpecLock.lock_Layout_validShapeBool),
  (`Mica.Layout.offsetInt, `Mica.SpecLock.lock_Layout_offsetInt),
  (`Mica.Layout.size, `Mica.SpecLock.lock_Layout_size),
  (`Mica.Layout.maxOffset, `Mica.SpecLock.lock_Layout_maxOffset),
  (`Mica.Layout.rowMajorStrides, `Mica.SpecLock.lock_Layout_rowMajorStrides),
  (`Mica.Layout.colMajorStridesAux, `Mica.SpecLock.lock_Layout_colMajorStridesAux),
  (`Mica.Layout.colMajorStrides, `Mica.SpecLock.lock_Layout_colMajorStrides),
  (`Mica.Layout.rowMajor, `Mica.SpecLock.lock_Layout_rowMajor),
  (`Mica.Layout.colMajor, `Mica.SpecLock.lock_Layout_colMajor),
  (`Mica.Layout.padded2D, `Mica.SpecLock.lock_Layout_padded2D),
  (`Mica.Layout.tile2D, `Mica.SpecLock.lock_Layout_tile2D),
  (`Mica.Layout.radixSortedOk, `Mica.SpecLock.lock_Layout_radixSortedOk),
  (`Mica.Layout.radixSortedOkBool, `Mica.SpecLock.lock_Layout_radixSortedOkBool),
  (`Mica.Layout.allValidCoords, `Mica.SpecLock.lock_Layout_allValidCoords),
  (`Mica.Swizzle.swizzleIter, `Mica.SpecLock.lock_Swizzle_swizzleIter),
  (`Mica.Swizzle.swizzleInvAux, `Mica.SpecLock.lock_Swizzle_swizzleInvAux),
  (`Mica.Swizzle.maxSwizzledByteOffset, `Mica.SpecLock.lock_Swizzle_maxSwizzledByteOffset),
  (`Mica.Swizzle.bytesRequired, `Mica.SpecLock.lock_Swizzle_bytesRequired),
  (`Mica.Swizzle.insertBankDw, `Mica.SpecLock.lock_Swizzle_insertBankDw),
  (`Mica.Swizzle.recordLaneDwords, `Mica.SpecLock.lock_Swizzle_recordLaneDwords),
  (`Mica.Swizzle.phaseMaxWays, `Mica.SpecLock.lock_Swizzle_phaseMaxWays),
  (`Mica.Swizzle.chunkListGo, `Mica.SpecLock.lock_Swizzle_chunkListGo),
  (`Mica.Swizzle.chunkList, `Mica.SpecLock.lock_Swizzle_chunkList),
  (`Mica.Swizzle.analyzeLdsBanks, `Mica.SpecLock.lock_Swizzle_analyzeLdsBanks),
  (`Mica.Swizzle.gemmV3LaneOffset, `Mica.SpecLock.lock_Swizzle_gemmV3LaneOffset),
  (`Mica.Swizzle.gemmV3RawOffsets, `Mica.SpecLock.lock_Swizzle_gemmV3RawOffsets),
  (`Mica.Swizzle.gemmV3SwizzledOffsets, `Mica.SpecLock.lock_Swizzle_gemmV3SwizzledOffsets),
  (`Mica.Address.sAddU32Carry, `Mica.SpecLock.lock_Address_sAddU32Carry),
  (`Mica.Address.sAddI32SignedOverflow, `Mica.SpecLock.lock_Address_sAddI32SignedOverflow),
  (`Mica.Address.mulI32I24, `Mica.SpecLock.lock_Address_mulI32I24),
  (`Mica.RegAlloc.RegRange.contains, `Mica.SpecLock.lock_RegAlloc_RegRange_contains),
  (`Mica.RegAlloc.intervalsDisjointBool, `Mica.SpecLock.lock_RegAlloc_intervalsDisjointBool),
  (`Mica.RegAlloc.checkPhysBlock, `Mica.SpecLock.lock_RegAlloc_checkPhysBlock),
  (`Mica.RegAlloc.checkAsyncPair, `Mica.SpecLock.lock_RegAlloc_checkAsyncPair),
  (`Mica.RegAlloc.findValue, `Mica.SpecLock.lock_RegAlloc_findValue),
  (`Mica.RegAlloc.operandImage, `Mica.SpecLock.lock_RegAlloc_operandImage)
]

private def runAudit : MetaM Unit := do
  let env ← getEnv
  let mut defRecords : Array Json := #[]
  for (implName, lockName) in lockedDefs do
    let some implInfo := env.find? implName
      | throwError "AUDIT FAILED: locked definition `{implName}` missing from environment"
    let some implVal := implInfo.value?
      | throwError "AUDIT FAILED: `{implName}` has no definition body"
    let some lockInfo := env.find? lockName
      | throwError "AUDIT FAILED: lock reference `{lockName}` missing from Mica.SpecLock"
    let some lockVal := lockInfo.value?
      | throwError "AUDIT FAILED: lock reference `{lockName}` has no definition body"
    let eqOk ← isDefEq implVal lockVal
    if !eqOk then
      throwError "AUDIT FAILED: definition `{implName}` diverged from locked spec `{lockName}`"
    defRecords := defRecords.push (Json.str implName.toString)
  let mut records : Array Json := #[]
  for (thmName, specName) in requiredEntries do
    let some cinfo := env.find? thmName
      | throwError "AUDIT FAILED: required theorem `{thmName}` does not exist in environment"
    let ConstantInfo.thmInfo thmInfo := cinfo
      | throwError "AUDIT FAILED: `{thmName}` is not a kernel theorem (`thmInfo`)"
    if !thmInfo.levelParams.isEmpty then
      throwError "AUDIT FAILED: `{thmName}` has unexpected universe parameters"
    let some specCInfo := env.find? specName
      | throwError "AUDIT FAILED: locked spec `{specName}` missing from Mica.SpecLock"
    let some specVal := specCInfo.value?
      | throwError "AUDIT FAILED: locked spec `{specName}` has no definition body"
    let eqOk ← isDefEq thmInfo.type specVal
    if !eqOk then
      throwError "AUDIT FAILED: `{thmName}` type does not match locked spec `{specName}`"
    let axioms ← collectAxioms thmName
    let bad := axioms.filter fun ax => !allowedAxioms.contains ax
    if !bad.isEmpty then
      let badStr := ", ".intercalate (bad.toList.map toString)
      throwError "AUDIT FAILED: `{thmName}` depends on disallowed axioms: {badStr}"
    let axJson := Json.arr (axioms.map (fun ax => Json.str ax.toString))
    let recJson := Json.mkObj [
      ("name", Json.str thmName.toString),
      ("kind", Json.str "theorem"),
      ("spec_locked", Json.bool true),
      ("axioms", axJson)
    ]
    records := records.push recJson
  let report := Json.mkObj [
    ("status", Json.str "ok"),
    ("spec_version", Json.str "mica.formal.v1"),
    ("lean_toolchain", Json.str "leanprover/lean4:v4.37.1"),
    ("allowed_axioms", Json.arr (allowedAxioms.toArray.map (fun ax => Json.str ax.toString))),
    ("locked_def_count", Json.num defRecords.size),
    ("locked_defs", Json.arr defRecords),
    ("theorem_count", Json.num records.size),
    ("theorems", Json.arr records)
  ]
  IO.println report.pretty

#eval show MetaM Unit from runAudit

end Mica.AuditAxioms
