//! Recognition of explicitly padded argument tables in external COV5 objects.
use super::{field, MpValue};

// Some assembly kernels put every argument at a 16-byte boundary and
// describe every remaining byte as explicit padding. A zero descriptor
// size alone cannot distinguish this layout from a broken COV5 object.
pub(super) fn padded_slots(meta: &MpValue, size: usize) -> bool {
    let Some(MpValue::Array(specs)) = meta.get(".args") else {
        return false;
    };
    if size == 0 || size > 65536 || size % 16 != 0 {
        return false;
    }
    let mut end = 0;
    for spec in specs {
        if end >= size || field(spec, ".offset") != Ok(end) {
            return false;
        }
        let Ok(width) = field(spec, ".size") else {
            return false;
        };
        let kind = spec.get(".value_kind").and_then(MpValue::as_str);
        let name = spec.get(".name").and_then(MpValue::as_str);
        let valid = if end % 16 == 0 {
            matches!(name, Some(n) if !n.is_empty() && n != "pad")
                && matches!(
                    (kind, width),
                    (Some("global_buffer"), 8) | (Some("by_value"), 4)
                )
        } else {
            name == Some("pad")
                && kind == Some("by_value")
                && matches!(width, 4 | 8)
                && end % 16 + width <= 16
        };
        if !valid {
            return false;
        }
        end += width;
    }
    end == size
}

#[cfg(test)]
mod tests {
    use super::*;
    use MpValue::{Array, Map, Str, UInt};

    fn arg(name: &str, offset: u64, width: u64, kind: &str) -> MpValue {
        Map([
            (".name".into(), Str(name.into())),
            (".offset".into(), UInt(offset)),
            (".size".into(), UInt(width)),
            (".value_kind".into(), Str(kind.into())),
        ]
        .into())
    }

    #[test]
    fn every_slot_needs_one_argument_and_explicit_padding() {
        let args = vec![
            arg("x", 0, 8, "global_buffer"),
            arg("pad", 8, 8, "by_value"),
            arg("row_pad", 16, 4, "by_value"),
            arg("pad", 20, 4, "by_value"),
            arg("pad", 24, 4, "by_value"),
            arg("pad", 28, 4, "by_value"),
        ];
        let table = |args| Map([(".args".into(), Array(args))].into());
        assert!(padded_slots(&table(args.clone()), 32));
        assert!(!padded_slots(&table(args.clone()), 48));
        assert!(!padded_slots(&table(args[..5].to_vec()), 32));
        for (i, invalid) in [
            (0, arg("pad", 0, 8, "global_buffer")),
            (1, arg("value_pad", 8, 8, "by_value")),
            (1, arg("pad", 8, 8, "global_buffer")),
            (2, arg("width", 16, 4, "global_buffer")),
            (3, arg("pad", 24, 4, "by_value")),
            (4, arg("pad", 20, 4, "by_value")),
            (5, arg("pad", 28, 8, "by_value")),
        ] {
            let mut bad = args.clone();
            bad[i] = invalid;
            assert!(!padded_slots(&table(bad), 32));
        }
    }
}
