import Lean.Data.Json
import Mica.Layout
import Mica.Swizzle

open Lean

namespace Mica.LayoutCheckCli

private def natToJson (n : Nat) : Json := Json.num n

private def jsonField? (j : Json) (key : String) : Option Json :=
  match j with
  | Json.obj kvs => kvs.get? key
  | _ => none

private def getRequiredString (j : Json) (key : String) : Except String String :=
  match jsonField? j key with
  | some (Json.str s) => .ok s
  | some _ => .error s!"field `{key}` must be a string"
  | none => .error s!"missing required field `{key}`"

private def getIntFromJson (v : Json) (ctx : String) : Except String Int :=
  match v with
  | Json.num n =>
      if n.exponent == 0 then .ok n.mantissa
      else .error s!"{ctx} must be an integer"
  | _ => .error s!"{ctx} must be an integer"

private def getRequiredInt (j : Json) (key : String) : Except String Int :=
  match jsonField? j key with
  | some v => getIntFromJson v s!"field `{key}`"
  | none => .error s!"missing required field `{key}`"

private def getOptionalInt (j : Json) (key : String) : Except String (Option Int) :=
  match jsonField? j key with
  | none => .ok none
  | some Json.null => .ok none
  | some v => return some (← getIntFromJson v s!"field `{key}`")

private def getOptionalBool (j : Json) (key : String) : Except String (Option Bool) :=
  match jsonField? j key with
  | none => .ok none
  | some Json.null => .ok none
  | some (Json.bool b) => .ok (some b)
  | some _ => .error s!"field `{key}` must be a boolean"

private def getIntList (v : Json) (ctx : String) : Except String (List Int) :=
  match v with
  | Json.arr arr => do
      let mut out : Array Int := #[]
      for item in arr do
        out := out.push (← getIntFromJson item s!"element of {ctx}")
      return out.toList
  | _ => .error s!"{ctx} must be a JSON array of integers"

private def getRequiredIntList (j : Json) (key : String) : Except String (List Int) :=
  match jsonField? j key with
  | some v => getIntList v s!"field `{key}`"
  | none => .error s!"missing required field `{key}`"

private def isPow2 (n : Nat) : Bool :=
  n > 0 && (n &&& (n - 1)) == 0

private def sortPairs (ps : List (Nat × Nat)) : List (Nat × Nat) :=
  let arr := ps.toArray.qsort fun a b =>
    if a.1 != b.1 then a.1 < b.1 else a.2 < b.2
  arr.toList

private def hasDuplicates (xs : Array Nat) : Bool := Id.run do
  if xs.size ≤ 1 then
    return false
  let sorted := xs.qsort (· < ·)
  for i in [1:sorted.size] do
    if sorted[i]! == sorted[i - 1]! then
      return true
  return false

private def checkAffineInjective (shape stride : List Nat) : (Bool × Bool × String) :=
  let sorted := sortPairs (stride.zip shape)
  let radixOk := Mica.Layout.radixSortedOkBool sorted 1
  if radixOk then
    (true, true, "radix_sorted")
  else
    let total := Mica.Layout.size shape
    if total ≤ 262144 then
      let coords := Mica.Layout.allValidCoords shape
      let offs := coords.toArray.map (Mica.Layout.offset stride)
      let inj := !hasDuplicates offs
      (false, inj, "exhaustive_enumeration")
    else
      (false, false, "unverified_too_large")

private def validateLayoutMode (j : Json) : Except String (Bool × Json) := do
  let shapeInt ← getRequiredIntList j "shape"
  let strideInt ← getRequiredIntList j "stride"
  let elemBytesInt := (← getOptionalInt j "elem_bytes").getD 1
  let expectedSize? ← getOptionalInt j "expected_size"
  let expectedCosize? ← getOptionalInt j "expected_cosize"
  let allowAliasing := (← getOptionalBool j "allow_aliasing").getD false

  let mut errors : Array String := #[]
  if shapeInt.length != strideInt.length then
    errors := errors.push "shape and stride rank mismatch"
  if shapeInt.any (· ≤ 0) then
    errors := errors.push "all shape extents must be positive"
  if strideInt.any (· < 0) then
    errors := errors.push "negative strides require a shifted origin"
  if elemBytesInt ≤ 0 then
    errors := errors.push "elem_bytes must be positive"

  if !errors.isEmpty then
    let res := Json.mkObj [
      ("valid", Json.bool false),
      ("mode", Json.str "layout"),
      ("errors", Json.arr (errors.map Json.str))
    ]
    return (false, res)

  let shape := shapeInt.map Int.toNat
  let stride := strideInt.map Int.toNat
  let elemBytes := elemBytesInt.toNat
  let sz := Mica.Layout.size shape
  let cosz := Mica.Layout.cosize shape stride
  let (radixOk, injective, injMethod) := checkAffineInjective shape stride

  if !injective && !allowAliasing then
    errors := errors.push "layout aliases elements"
  if let some expSz := expectedSize? then
    if expSz < 0 || expSz.toNat != sz then
      errors := errors.push s!"expected_size mismatch: expected {expSz}, computed {sz}"
  if let some expCosz := expectedCosize? then
    if expCosz < 0 || expCosz.toNat != cosz then
      errors := errors.push s!"expected_cosize mismatch: expected {expCosz}, computed {cosz}"

  let ok := errors.isEmpty
  let res := Json.mkObj [
    ("valid", Json.bool ok),
    ("mode", Json.str "layout"),
    ("size", Json.num sz),
    ("cosize", Json.num cosz),
    ("byte_span", Json.num (cosz * elemBytes)),
    ("radix_sorted_ok", Json.bool radixOk),
    ("injective", Json.bool injective),
    ("injectivity_method", Json.str injMethod),
    ("errors", Json.arr (errors.map Json.str))
  ]
  return (ok, res)

private structure SampleCoord where
  coords : List Int
  expectedOffset? : Option Int

private def parseSampleCoords (j : Json) : Except String (List SampleCoord) := do
  match jsonField? j "sample_coords" with
  | none => return []
  | some Json.null => return []
  | some (Json.arr arr) => do
      let mut out : Array SampleCoord := #[]
      for item in arr do
        match item with
        | Json.arr _ =>
            let cs ← getIntList item "sample_coords entry"
            out := out.push { coords := cs, expectedOffset? := none }
        | Json.obj _ =>
            let cs ← getRequiredIntList item "coords"
            let exp1 ← getOptionalInt item "expected_offset"
            let exp2 ← getOptionalInt item "expected_byte_offset"
            let exp3 ← getOptionalInt item "offset"
            let exp := exp1.orElse fun () => exp2.orElse fun () => exp3
            out := out.push { coords := cs, expectedOffset? := exp }
        | _ => throw "each sample_coords entry must be an array or object"
      return out.toList
  | some _ => throw "field `sample_coords` must be a JSON array"

private def validateSwizzledLayoutMode (j : Json) : Except String (Bool × Json) := do
  let shapeInt ← getRequiredIntList j "shape"
  let strideInt ← getRequiredIntList j "stride"
  let bitsInt ← getRequiredInt j "bits"
  let baseInt ← getRequiredInt j "base"
  let shiftInt ← getRequiredInt j "shift"
  let elemBytesInt := (← getOptionalInt j "elem_bytes").getD 2
  let expectedBytesReq? ← getOptionalInt j "expected_bytes_required"
  let sampleCoords ← parseSampleCoords j

  let mut errors : Array String := #[]
  if shapeInt.length != strideInt.length then
    errors := errors.push "shape and stride rank mismatch"
  if shapeInt.any (· ≤ 0) then
    errors := errors.push "all shape extents must be positive"
  if strideInt.any (· < 0) then
    errors := errors.push "negative strides require a shifted origin"
  if bitsInt < 0 || baseInt < 0 || shiftInt < 0 then
    errors := errors.push "swizzle parameters must be non-negative"
  if elemBytesInt ≤ 0 || !isPow2 elemBytesInt.toNat then
    errors := errors.push "element width must be a positive power of two"

  if !errors.isEmpty then
    let res := Json.mkObj [
      ("valid", Json.bool false),
      ("mode", Json.str "swizzled_layout"),
      ("errors", Json.arr (errors.map Json.str))
    ]
    return (false, res)

  let shape := shapeInt.map Int.toNat
  let stride := strideInt.map Int.toNat
  let bits := bitsInt.toNat
  let base := baseInt.toNat
  let shift := shiftInt.toNat
  let elemBytes := elemBytesInt.toNat
  let log2Elem := Nat.log2 elemBytes

  let swizzleBijective := bits == 0 || base != shift
  let alignmentPreserved := bits == 0 || log2Elem ≤ base
  let isInvolution := bits == 0 || base + bits ≤ shift || shift + bits ≤ base

  if !swizzleBijective then
    errors := errors.push "XOR would erase address bits (bits > 0 and base == shift)"
  if !alignmentPreserved then
    errors := errors.push "swizzle may misalign elements (base < log2(elem_bytes))"

  let (radixOk, affineInj, injMethod) := checkAffineInjective shape stride
  if !affineInj then
    errors := errors.push "layout aliases elements"

  let total := Mica.Layout.size shape
  let bytesReq :=
    if bits == 0 then
      Mica.Layout.cosize shape stride * elemBytes
    else if total ≤ 262144 then
      Mica.Swizzle.bytesRequired shape stride bits base shift elemBytes
    else
      Mica.Layout.cosize shape stride * elemBytes

  if bits != 0 && total > 262144 then
    errors := errors.push "layout too large for exact swizzled bytes_required enumeration"

  let mut inverseChecked := swizzleBijective
  if swizzleBijective && total ≤ 262144 then
    for c in Mica.Layout.allValidCoords shape do
      let raw := Mica.Layout.offset stride c * elemBytes
      let swz := Mica.Swizzle.swizzle bits base shift raw
      let inv := Mica.Swizzle.swizzleInv bits base shift swz
      if inv != raw then
        inverseChecked := false
  if swizzleBijective && !inverseChecked then
    errors := errors.push "swizzle inverse roundtrip failed"

  let mut sampleResults : Array Json := #[]
  for sc in sampleCoords do
    if sc.coords.length != shape.length || sc.coords.any (· < 0) then
      errors := errors.push s!"sample coord rank/sign invalid: {sc.coords}"
    else
      let cNat := sc.coords.map Int.toNat
      let inBounds := (cNat.zip shape).all fun (ci, si) => ci < si
      if !inBounds then
        errors := errors.push s!"sample coord out of bounds: {cNat}"
      else
        let raw := Mica.Layout.offset stride cNat * elemBytes
        let swz := Mica.Swizzle.swizzle bits base shift raw
        let inv := Mica.Swizzle.swizzleInv bits base shift swz
        if swizzleBijective && inv != raw then
          errors := errors.push s!"sample coord inverse mismatch at {cNat}"
        if swz + elemBytes > bytesReq then
          errors := errors.push s!"sample coord exceeds bytes_required at {cNat}"
        if let some exp := sc.expectedOffset? then
          if exp < 0 || exp.toNat != swz then
            errors := errors.push s!"sample coord {cNat}: expected offset {exp}, computed {swz}"
        sampleResults := sampleResults.push (Json.mkObj [
          ("coords", Json.arr (cNat.toArray.map natToJson)),
          ("raw_byte_offset", Json.num raw),
          ("swizzled_byte_offset", Json.num swz),
          ("inverse_roundtrip", Json.bool (inv == raw))
        ])

  if let some expReq := expectedBytesReq? then
    if expReq < 0 || expReq.toNat != bytesReq then
      errors := errors.push s!"expected_bytes_required mismatch: expected {expReq}, computed {bytesReq}"

  let ok := errors.isEmpty
  let res := Json.mkObj [
    ("valid", Json.bool ok),
    ("mode", Json.str "swizzled_layout"),
    ("size", Json.num total),
    ("cosize", Json.num (Mica.Layout.cosize shape stride)),
    ("bytes_required", Json.num bytesReq),
    ("radix_sorted_ok", Json.bool radixOk),
    ("injective", Json.bool (affineInj && swizzleBijective)),
    ("injectivity_method", Json.str injMethod),
    ("swizzle_bijective", Json.bool swizzleBijective),
    ("alignment_preserved", Json.bool alignmentPreserved),
    ("is_involution", Json.bool isInvolution),
    ("inverse_roundtrip_ok", Json.bool inverseChecked),
    ("samples", Json.arr sampleResults),
    ("errors", Json.arr (errors.map Json.str))
  ]
  return (ok, res)

private def validateLdsBanksMode (j : Json) : Except String (Bool × Json) := do
  let offsInt ← getRequiredIntList j "byte_offsets"
  let banksInt := (← getOptionalInt j "banks").getD 32
  let accessBytesInt := (← getOptionalInt j "access_bytes").getD 4
  let phaseLanesInt := (← getOptionalInt j "phase_lanes").getD 32
  let expectedMaxWay? ← getOptionalInt j "expected_max_way"
  let expectedConflictFree? ← getOptionalBool j "expected_conflict_free"

  let mut errors : Array String := #[]
  if offsInt.isEmpty then
    errors := errors.push "byte_offsets must be non-empty"
  if offsInt.any (· < 0) then
    errors := errors.push "byte_offsets must be non-negative"
  if offsInt.any (fun x => x ≥ 0 && x % 4 != 0) then
    errors := errors.push "byte_offsets must be 4-byte aligned"
  if banksInt ≤ 0 then
    errors := errors.push "banks must be positive"
  if accessBytesInt ≤ 0 || accessBytesInt % 4 != 0 then
    errors := errors.push "access_bytes must be a positive multiple of 4"
  if phaseLanesInt ≤ 0 then
    errors := errors.push "phase_lanes must be positive"

  if !errors.isEmpty then
    let res := Json.mkObj [
      ("valid", Json.bool false),
      ("mode", Json.str "lds_banks"),
      ("errors", Json.arr (errors.map Json.str))
    ]
    return (false, res)

  let offs := offsInt.map Int.toNat
  let banks := banksInt.toNat
  let accessBytes := accessBytesInt.toNat
  let phaseLanes := phaseLanesInt.toNat
  let rep := Mica.Swizzle.analyzeLdsBanks offs banks accessBytes phaseLanes

  if let some expWay := expectedMaxWay? then
    if expWay < 0 || expWay.toNat != rep.maxWayConflict then
      errors := errors.push s!"expected_max_way mismatch: expected {expWay}, computed {rep.maxWayConflict}"
  if let some expCf := expectedConflictFree? then
    if expCf != rep.conflictFree then
      errors := errors.push s!"expected_conflict_free mismatch: expected {expCf}, computed {rep.conflictFree}"

  let ok := errors.isEmpty
  let res := Json.mkObj [
    ("valid", Json.bool ok),
    ("mode", Json.str "lds_banks"),
    ("banks", Json.num rep.banks),
    ("access_bytes", Json.num rep.accessBytes),
    ("phase_lanes", Json.num rep.phaseLanes),
    ("max_way_conflict", Json.num rep.maxWayConflict),
    ("conflict_free", Json.bool rep.conflictFree),
    ("phase_details", Json.arr (rep.phaseDetails.toArray.map natToJson)),
    ("errors", Json.arr (errors.map Json.str))
  ]
  return (ok, res)

private def dispatchJson (j : Json) : Except String (Bool × Json) := do
  let mode ← getRequiredString j "mode"
  match mode with
  | "layout" => validateLayoutMode j
  | "swizzled_layout" => validateSwizzledLayoutMode j
  | "lds_banks" => validateLdsBanksMode j
  | other => .error s!"unsupported mode `{other}` (expected layout, swizzled_layout, or lds_banks)"

private def runSelfTest : IO UInt32 := do
  let gemm942Swz := Mica.Swizzle.gemmV3SwizzledOffsets 0 256
  let gemm942Raw := Mica.Swizzle.gemmV3RawOffsets 0 256
  let cases : List (String × Bool × Json) := [
    ("layout_row_major_valid", true, Json.mkObj [
      ("mode", Json.str "layout"),
      ("shape", Json.arr #[Json.num 4, Json.num 8]),
      ("stride", Json.arr #[Json.num 8, Json.num 1]),
      ("elem_bytes", Json.num 2),
      ("expected_size", Json.num 32),
      ("expected_cosize", Json.num 32)
    ]),
    ("layout_zero_stride_rejected", false, Json.mkObj [
      ("mode", Json.str "layout"),
      ("shape", Json.arr #[Json.num 2]),
      ("stride", Json.arr #[Json.num 0]),
      ("elem_bytes", Json.num 2)
    ]),
    ("layout_negative_stride_rejected", false, Json.mkObj [
      ("mode", Json.str "layout"),
      ("shape", Json.arr #[Json.num 2]),
      ("stride", Json.arr #[Json.num (-1)]),
      ("elem_bytes", Json.num 2)
    ]),
    ("swizzled_span_12_valid", true, Json.mkObj [
      ("mode", Json.str "swizzled_layout"),
      ("shape", Json.arr #[Json.num 2]),
      ("stride", Json.arr #[Json.num 1]),
      ("bits", Json.num 1),
      ("base", Json.num 3),
      ("shift", Json.num 1),
      ("elem_bytes", Json.num 2),
      ("expected_bytes_required", Json.num 12),
      ("sample_coords", Json.arr #[
        Json.mkObj [("coords", Json.arr #[Json.num 0]), ("expected_offset", Json.num 0)],
        Json.mkObj [("coords", Json.arr #[Json.num 1]), ("expected_offset", Json.num 10)]
      ])
    ]),
    ("swizzled_overlapping_non_involution_valid", true, Json.mkObj [
      ("mode", Json.str "swizzled_layout"),
      ("shape", Json.arr #[Json.num 8]),
      ("stride", Json.arr #[Json.num 1]),
      ("bits", Json.num 2),
      ("base", Json.num 1),
      ("shift", Json.num 2),
      ("elem_bytes", Json.num 2)
    ]),
    ("swizzled_erasing_bits_rejected", false, Json.mkObj [
      ("mode", Json.str "swizzled_layout"),
      ("shape", Json.arr #[Json.num 4]),
      ("stride", Json.arr #[Json.num 1]),
      ("bits", Json.num 1),
      ("base", Json.num 1),
      ("shift", Json.num 1),
      ("elem_bytes", Json.num 2)
    ]),
    ("swizzled_misaligned_rejected", false, Json.mkObj [
      ("mode", Json.str "swizzled_layout"),
      ("shape", Json.arr #[Json.num 4]),
      ("stride", Json.arr #[Json.num 1]),
      ("bits", Json.num 1),
      ("base", Json.num 0),
      ("shift", Json.num 2),
      ("elem_bytes", Json.num 2)
    ]),
    ("lds_gemm_v3_gfx942_conflict_free", true, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr (gemm942Swz.toArray.map natToJson)),
      ("banks", Json.num 32),
      ("access_bytes", Json.num 8),
      ("phase_lanes", Json.num 32),
      ("expected_max_way", Json.num 1)
    ]),
    ("lds_gemm_v3_gfx950_conflict_free", true, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr (gemm942Swz.toArray.map natToJson)),
      ("banks", Json.num 64),
      ("access_bytes", Json.num 8),
      ("phase_lanes", Json.num 64),
      ("expected_max_way", Json.num 1)
    ]),
    ("lds_gemm_v3_unswizzled_gfx942_16way", true, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr (gemm942Raw.toArray.map natToJson)),
      ("banks", Json.num 32),
      ("access_bytes", Json.num 8),
      ("phase_lanes", Json.num 32),
      ("expected_max_way", Json.num 16)
    ]),
    ("lds_gemm_v3_unswizzled_gfx950_8way", true, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr (gemm942Raw.toArray.map natToJson)),
      ("banks", Json.num 64),
      ("access_bytes", Json.num 8),
      ("phase_lanes", Json.num 64),
      ("expected_max_way", Json.num 8)
    ]),
    ("lds_broadcast_conflict_free", true, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr #[Json.num 0, Json.num 0, Json.num 0, Json.num 0]),
      ("banks", Json.num 32),
      ("access_bytes", Json.num 4),
      ("phase_lanes", Json.num 32),
      ("expected_max_way", Json.num 1),
      ("expected_conflict_free", Json.bool true)
    ]),
    ("lds_banks_misaligned_reject", false, Json.mkObj [
      ("mode", Json.str "lds_banks"),
      ("byte_offsets", Json.arr #[Json.num 0, Json.num 2]),
      ("banks", Json.num 32),
      ("access_bytes", Json.num 4),
      ("phase_lanes", Json.num 32)
    ])
  ]

  let mut passed : Nat := 0
  let mut failed : Nat := 0
  let mut results : Array Json := #[]
  for (name, expectValid, payload) in cases do
    match dispatchJson payload with
    | .ok (actualValid, detail) =>
        let ok := actualValid == expectValid
        if ok then passed := passed + 1 else failed := failed + 1
        results := results.push (Json.mkObj [
          ("name", Json.str name),
          ("passed", Json.bool ok),
          ("expected_valid", Json.bool expectValid),
          ("actual_valid", Json.bool actualValid),
          ("detail", detail)
        ])
    | .error err =>
        failed := failed + 1
        results := results.push (Json.mkObj [
          ("name", Json.str name),
          ("passed", Json.bool false),
          ("error", Json.str err)
        ])

  let summary := Json.mkObj [
    ("valid", Json.bool (failed == 0)),
    ("mode", Json.str "self_test"),
    ("passed", Json.num passed),
    ("failed", Json.num failed),
    ("cases", Json.arr results)
  ]
  IO.println summary.pretty
  return if failed == 0 then 0 else 1

end Mica.LayoutCheckCli

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--self-test"] => Mica.LayoutCheckCli.runSelfTest
  | [] | ["-"] =>
      let input ← (← IO.getStdin).readToEnd
      match Json.parse input with
      | .error err =>
          IO.println (Json.mkObj [("valid", Json.bool false), ("error", Json.str s!"JSON parse error: {err}")]).pretty
          return 2
      | .ok j =>
          match Mica.LayoutCheckCli.dispatchJson j with
          | .error err =>
              IO.println (Json.mkObj [("valid", Json.bool false), ("error", Json.str err)]).pretty
              return 2
          | .ok (ok, out) =>
              IO.println out.pretty
              return if ok then 0 else 1
  | [path] =>
      let input ← try
        IO.FS.readFile path
      catch e =>
        IO.println (Json.mkObj [("valid", Json.bool false), ("error", Json.str s!"failed to read `{path}`: {e}")]).pretty
        return 2
      match Json.parse input with
      | .error err =>
          IO.println (Json.mkObj [("valid", Json.bool false), ("error", Json.str s!"JSON parse error: {err}")]).pretty
          return 2
      | .ok j =>
          match Mica.LayoutCheckCli.dispatchJson j with
          | .error err =>
              IO.println (Json.mkObj [("valid", Json.bool false), ("error", Json.str err)]).pretty
              return 2
          | .ok (ok, out) =>
              IO.println out.pretty
              return if ok then 0 else 1
  | _ =>
      IO.println (Json.mkObj [
        ("valid", Json.bool false),
        ("error", Json.str "usage: mica-layout-check [--self-test | - | <spec.json>]")
      ]).pretty
      return 2
