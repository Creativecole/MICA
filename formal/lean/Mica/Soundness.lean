import Mica.Layout
import Mica.Swizzle
import Mica.Address
import Mica.RegAlloc

namespace Mica.Soundness

export Mica.Layout (
  offset_lt_cosize
  maxCoord_offset_eq_cosize
  rowMajor_offset_lt_size
  rowMajor_injective
  rowMajor_bijective
  rowMajor_cosize_eq_size
  colMajor_offset_lt_size
  colMajor_injective
  colMajor_bijective
  colMajor_cosize_eq_size
  padded2D_injective
  padded2D_range
  tile2D_equiv
  radixSortedOkBool_eq_true_iff
  radix_sorted_injective
  byteOffset_aligned
  byteOffset_end_le_cosize
  zeroStride_aliases
  negativeStride_not_nonneg
)

export Mica.Swizzle (
  swizzle_zero_bits
  swizzle_involution_of_disjoint
  swizzle_not_involution_when_overlapping
  swizzle_injective_of_ne
  swizzle_left_inv
  swizzle_right_inv
  swizzle_preserves_alignment
  swizzle_erases_bits_when_eq
  swizzle_counterexample_span_12
  swizzledLayout_injective
  swizzledLayout_bytesRequired_covers
  gemm_v3_gfx942_conflict_free
  gemm_v3_gfx950_conflict_free
  gemm_v3_unswizzled_gfx942_conflicts
  gemm_v3_unswizzled_gfx950_conflicts
)

export Mica.Address (
  mul64_split_exact
  add64_with_carry_exact
  mul24_signed_exact
  mul24_signed_truncation_counterexample
  mubuf_active_access_in_bounds
  s_add_i32_carry_counterexample
)

export Mica.RegAlloc (
  intervalsDisjoint_iff
  checkAllocation_sound_disjoint
  checkAllocation_sound_bounds
  checkAllocation_sound_align
  checkAllocation_sound_pinned
  checkAllocation_sound_phys_disjoint
  checkAllocation_sound_async_disjoint
  checkRewrite_sound
)

end Mica.Soundness
