//! Compact `u64`-word dense bitset for independent register-allocation validation.

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct BitSet(Vec<u64>);

impl BitSet {
    pub(crate) fn new(words: usize) -> Self {
        Self(vec![0u64; words])
    }

    pub(crate) fn clear_all(&mut self) {
        self.0.fill(0);
    }

    pub(crate) fn copy_from(&mut self, other: &Self) {
        self.0.copy_from_slice(&other.0);
    }

    #[inline]
    pub(crate) fn set(&mut self, idx: usize) {
        self.0[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(crate) fn clear(&mut self, idx: usize) {
        self.0[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub(crate) fn contains(&self, idx: usize) -> bool {
        (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    pub(crate) fn or_assign(&mut self, other: &Self) {
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }

    pub(crate) fn or_masked(&mut self, other: &Self, mask: &Self) {
        for ((a, &b), &m) in self.0.iter_mut().zip(&other.0).zip(&mask.0) {
            *a |= b & m;
        }
    }

    pub(crate) fn for_each_one(&self, mut f: impl FnMut(usize)) {
        for (wi, &w0) in self.0.iter().enumerate() {
            let mut w = w0;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                f((wi << 6) | b);
                w &= w - 1;
            }
        }
    }

    pub(crate) fn for_each_one_masked(&self, mask: &Self, mut f: impl FnMut(usize)) {
        for (wi, (&w0, &m)) in self.0.iter().zip(&mask.0).enumerate() {
            let mut w = w0 & m;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                f((wi << 6) | b);
                w &= w - 1;
            }
        }
    }

    pub(crate) fn count_ones_above(&self, min_exclusive: usize) -> usize {
        let start = min_exclusive + 1;
        let first_w = start >> 6;
        if first_w >= self.0.len() {
            return 0;
        }
        let mut total = (self.0[first_w] & (!0u64 << (start & 63))).count_ones() as usize;
        for &w in &self.0[(first_w + 1)..] {
            total += w.count_ones() as usize;
        }
        total
    }

    pub(crate) fn for_each_one_above(&self, min_exclusive: usize, mut f: impl FnMut(usize)) {
        let start = min_exclusive + 1;
        let first_w = start >> 6;
        if first_w >= self.0.len() {
            return;
        }
        for (wi, &w0) in self.0.iter().enumerate().skip(first_w) {
            let mut w = w0;
            if wi == first_w {
                w &= !0u64 << (start & 63);
            }
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                f((wi << 6) | b);
                w &= w - 1;
            }
        }
    }
}
