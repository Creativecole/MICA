//! Compact bitmask over CDNA physical register files (`s`, `v`, `a`) and hazard special regs.

use mica_ir::RegFile;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RegMask {
    s: [u64; 2],
    v: [u64; 4],
    a: [u64; 4],
    special: u8,
}

impl RegMask {
    pub(super) const M0: u8 = 1 << 0;
    pub(super) const VCC: u8 = 1 << 1;
    pub(super) const EXEC: u8 = 1 << 2;
    pub(super) const VCCZ: u8 = 1 << 3;
    pub(super) const EXECZ: u8 = 1 << 4;

    #[inline]
    pub(super) fn insert_phys(&mut self, file: RegFile, idx: u16) {
        let i = usize::from(idx);
        match file {
            RegFile::S if i < 128 => self.s[i / 64] |= 1u64 << (i % 64),
            RegFile::V if i < 256 => self.v[i / 64] |= 1u64 << (i % 64),
            RegFile::A if i < 256 => self.a[i / 64] |= 1u64 << (i % 64),
            _ => {}
        }
    }

    #[inline]
    pub(super) fn insert_special(&mut self, bit: u8) {
        self.special |= bit;
    }

    #[inline]
    pub(super) fn has_special(&self, bit: u8) -> bool {
        (self.special & bit) != 0
    }

    #[inline]
    pub(super) fn has_any_v(&self) -> bool {
        (self.v[0] | self.v[1] | self.v[2] | self.v[3]) != 0
    }

    #[inline]
    pub(super) fn has_any_a(&self) -> bool {
        (self.a[0] | self.a[1] | self.a[2] | self.a[3]) != 0
    }

    #[inline]
    pub(super) fn has_any_s(&self) -> bool {
        (self.s[0] | self.s[1]) != 0
    }

    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        ((self.special & other.special) != 0)
            || ((self.s[0] & other.s[0]) | (self.s[1] & other.s[1])) != 0
            || ((self.v[0] & other.v[0])
                | (self.v[1] & other.v[1])
                | (self.v[2] & other.v[2])
                | (self.v[3] & other.v[3]))
                != 0
            || ((self.a[0] & other.a[0])
                | (self.a[1] & other.a[1])
                | (self.a[2] & other.a[2])
                | (self.a[3] & other.a[3]))
                != 0
    }

    #[inline]
    pub(super) fn intersects_v(&self, other: &Self) -> bool {
        ((self.v[0] & other.v[0])
            | (self.v[1] & other.v[1])
            | (self.v[2] & other.v[2])
            | (self.v[3] & other.v[3]))
            != 0
    }

    #[inline]
    pub(super) fn intersects_a(&self, other: &Self) -> bool {
        ((self.a[0] & other.a[0])
            | (self.a[1] & other.a[1])
            | (self.a[2] & other.a[2])
            | (self.a[3] & other.a[3]))
            != 0
    }

    #[inline]
    pub(super) fn intersects_s(&self, other: &Self) -> bool {
        ((self.s[0] & other.s[0]) | (self.s[1] & other.s[1])) != 0
    }
}
