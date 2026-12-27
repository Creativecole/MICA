//! Virtual device memory abstraction supporting both direct sequential execution
//! and isolated per-workgroup recording for safe multi-core parallel replay.

use std::collections::HashMap;

const PAGE_SIZE: usize = 4096;

/// One committed byte-range write (1..=4 bytes) recorded by a parallel workgroup.
#[derive(Clone, Copy)]
pub(crate) struct GlobalWrite {
    pub buf: u16,
    pub offset: u32,
    pub data: [u8; 4],
    pub len: u8,
}

/// Recorded output and access envelope of one parallel workgroup.
pub(crate) struct WgMemResult {
    pub writes: Vec<GlobalWrite>,
    pub read_bounds: Vec<Option<(usize, usize)>>,
    pub write_bounds: Vec<Option<(usize, usize)>>,
}

/// Isolated memory view for a single workgroup executing concurrently.
pub(crate) struct WgMem<'a> {
    base: &'a [Vec<u8>],
    writes: Vec<GlobalWrite>,
    read_bounds: Vec<Option<(usize, usize)>>,
    write_bounds: Vec<Option<(usize, usize)>>,
    /// Populated lazily only when this workgroup writes to a buffer and later reads it.
    overlay: Option<HashMap<(u16, u32), [u8; PAGE_SIZE]>>,
    written_mask: u64,
    written_overflow: bool,
}

impl<'a> WgMem<'a> {
    pub(crate) fn new(base: &'a [Vec<u8>]) -> Self {
        let n = base.len();
        Self {
            base,
            writes: Vec::new(),
            read_bounds: vec![None; n],
            write_bounds: vec![None; n],
            overlay: None,
            written_mask: 0,
            written_overflow: false,
        }
    }

    #[inline]
    fn record_bound(slot: &mut Option<(usize, usize)>, start: usize, end: usize) {
        match slot {
            Some((lo, hi)) => {
                if start < *lo {
                    *lo = start;
                }
                if end > *hi {
                    *hi = end;
                }
            }
            None => *slot = Some((start, end)),
        }
    }

    #[inline]
    fn has_written(&self, buf: usize) -> bool {
        if buf < 64 {
            (self.written_mask & (1u64 << buf)) != 0
        } else {
            self.written_overflow
        }
    }

    #[inline]
    fn mark_written(&mut self, buf: usize) {
        if buf < 64 {
            self.written_mask |= 1u64 << buf;
        } else {
            self.written_overflow = true;
        }
    }

    #[inline]
    pub(crate) fn buf_len(&self, buf: usize) -> Option<usize> {
        self.base.get(buf).map(Vec::len)
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, buf: usize, start: usize, len: usize) -> Option<[u8; 16]> {
        let mem = self.base.get(buf)?;
        let end = start.checked_add(len)?;
        if end > mem.len() || len > 16 {
            return None;
        }
        Self::record_bound(&mut self.read_bounds[buf], start, end);
        let mut out = [0u8; 16];
        out[..len].copy_from_slice(&mem[start..end]);
        if self.has_written(buf) {
            if let Some(overlay) = &self.overlay {
                let mut pos = 0;
                while pos < len {
                    let addr = start + pos;
                    let page_idx = (addr / PAGE_SIZE) as u32;
                    let in_page = addr % PAGE_SIZE;
                    let take = (PAGE_SIZE - in_page).min(len - pos);
                    if let Some(page) = overlay.get(&(buf as u16, page_idx)) {
                        out[pos..pos + take].copy_from_slice(&page[in_page..in_page + take]);
                    }
                    pos += take;
                }
            }
        }
        Some(out)
    }

    #[inline]
    pub(crate) fn read_u32(&mut self, buf: usize, start: usize) -> Option<u32> {
        let mem = self.base.get(buf)?;
        let end = start.checked_add(4)?;
        if end > mem.len() {
            return None;
        }
        Self::record_bound(&mut self.read_bounds[buf], start, end);
        if self.has_written(buf) {
            if let Some(overlay) = &self.overlay {
                let page_idx = (start / PAGE_SIZE) as u32;
                let in_page = start % PAGE_SIZE;
                if in_page + 4 <= PAGE_SIZE {
                    if let Some(page) = overlay.get(&(buf as u16, page_idx)) {
                        return Some(u32::from_le_bytes(
                            page[in_page..in_page + 4].try_into().unwrap(),
                        ));
                    }
                } else {
                    let b = self.read_bytes(buf, start, 4)?;
                    return Some(u32::from_le_bytes(b[..4].try_into().unwrap()));
                }
            }
        }
        Some(u32::from_le_bytes(mem[start..end].try_into().unwrap()))
    }

    #[inline]
    pub(crate) fn write_bytes(&mut self, buf: usize, start: usize, data: &[u8]) -> bool {
        let Some(mem) = self.base.get(buf) else {
            return false;
        };
        let Some(end) = start.checked_add(data.len()) else {
            return false;
        };
        if end > mem.len() || data.len() > 4 {
            return false;
        }
        Self::record_bound(&mut self.write_bounds[buf], start, end);
        let mut raw = [0u8; 4];
        raw[..data.len()].copy_from_slice(data);
        self.writes.push(GlobalWrite {
            buf: buf as u16,
            offset: start as u32,
            data: raw,
            len: data.len() as u8,
        });
        self.mark_written(buf);
        let overlay = self.overlay.get_or_insert_with(HashMap::new);
        let mut pos = 0;
        while pos < data.len() {
            let addr = start + pos;
            let page_idx = (addr / PAGE_SIZE) as u32;
            let in_page = addr % PAGE_SIZE;
            let take = (PAGE_SIZE - in_page).min(data.len() - pos);
            let page = overlay.entry((buf as u16, page_idx)).or_insert_with(|| {
                let mut p = [0u8; PAGE_SIZE];
                let p_start = (page_idx as usize) * PAGE_SIZE;
                let p_end = (p_start + PAGE_SIZE).min(mem.len());
                let copy_len = p_end - p_start;
                p[..copy_len].copy_from_slice(&mem[p_start..p_end]);
                p
            });
            page[in_page..in_page + take].copy_from_slice(&data[pos..pos + take]);
            pos += take;
        }
        true
    }

    pub(crate) fn finish(self) -> WgMemResult {
        WgMemResult {
            writes: self.writes,
            read_bounds: self.read_bounds,
            write_bounds: self.write_bounds,
        }
    }
}

/// Memory backend used during Wave64 execution.
pub(crate) enum MemSpace<'a> {
    Direct(&'a mut [Vec<u8>]),
    Parallel(WgMem<'a>),
}

impl MemSpace<'_> {
    #[inline]
    pub(crate) fn buf_len(&self, buf: usize) -> Option<usize> {
        match self {
            Self::Direct(b) => b.get(buf).map(Vec::len),
            Self::Parallel(w) => w.buf_len(buf),
        }
    }

    #[inline]
    pub(crate) fn read_u32(&mut self, buf: usize, start: usize) -> Option<u32> {
        match self {
            Self::Direct(b) => {
                let src = b.get(buf)?.get(start..start + 4)?;
                Some(u32::from_le_bytes(src.try_into().unwrap()))
            }
            Self::Parallel(w) => w.read_u32(buf, start),
        }
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, buf: usize, start: usize, len: usize) -> Option<[u8; 16]> {
        match self {
            Self::Direct(b) => {
                let src = b.get(buf)?.get(start..start.checked_add(len)?)?;
                let mut out = [0u8; 16];
                out[..len].copy_from_slice(src);
                Some(out)
            }
            Self::Parallel(w) => w.read_bytes(buf, start, len),
        }
    }

    #[inline]
    pub(crate) fn write_bytes(&mut self, buf: usize, start: usize, data: &[u8]) -> bool {
        match self {
            Self::Direct(b) => {
                let Some(dst) = b.get_mut(buf).and_then(|m| {
                    let end = start.checked_add(data.len())?;
                    m.get_mut(start..end)
                }) else {
                    return false;
                };
                dst.copy_from_slice(data);
                true
            }
            Self::Parallel(w) => w.write_bytes(buf, start, data),
        }
    }

    #[inline]
    pub(crate) fn can_access(&self, buf: usize, start: usize, len: usize) -> bool {
        self.buf_len(buf)
            .and_then(|n| start.checked_add(len).map(|end| end <= n))
            .unwrap_or(false)
    }
}

/// Returns true if any earlier workgroup's write range overlaps a later workgroup's read range.
pub(crate) fn has_inter_wg_raw_conflict(results: &[WgMemResult], num_buffers: usize) -> bool {
    for buf in 0..num_buffers {
        let mut prior_write: Option<(usize, usize)> = None;
        for res in results {
            if let (Some((wlo, whi)), Some((rlo, rhi))) = (prior_write, res.read_bounds[buf]) {
                if wlo < rhi && rlo < whi {
                    return true;
                }
            }
            if let Some((wlo, whi)) = res.write_bounds[buf] {
                prior_write = Some(match prior_write {
                    Some((lo, hi)) => (lo.min(wlo), hi.max(whi)),
                    None => (wlo, whi),
                });
            }
        }
    }
    false
}

/// Returns true if any two distinct waves in a barrier-synchronized workgroup have
/// overlapping global write-read or write-write ranges (regardless of wave order).
pub(crate) fn has_intra_wg_barrier_global_conflict(
    results: &[WgMemResult],
    num_buffers: usize,
) -> bool {
    for buf in 0..num_buffers {
        for (i, ri) in results.iter().enumerate() {
            let Some((wlo, whi)) = ri.write_bounds[buf] else {
                continue;
            };
            for (j, rj) in results.iter().enumerate() {
                if i == j {
                    continue;
                }
                if let Some((rlo, rhi)) = rj.read_bounds[buf] {
                    if wlo < rhi && rlo < whi {
                        return true;
                    }
                }
                if let Some((w2lo, w2hi)) = rj.write_bounds[buf] {
                    if wlo < w2hi && w2lo < whi {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Commits recorded parallel workgroup writes in exact grid order.
pub(crate) fn commit_writes(buffers: &mut [Vec<u8>], results: &[WgMemResult]) {
    for res in results {
        for w in &res.writes {
            let start = w.offset as usize;
            let len = w.len as usize;
            buffers[w.buf as usize][start..start + len].copy_from_slice(&w.data[..len]);
        }
    }
}

/// Merges wave memory results in wave order, preserving both read and write bounds.
pub(crate) fn merge_wave_mem_results(results: Vec<WgMemResult>, num_buffers: usize) -> WgMemResult {
    let total_writes: usize = results.iter().map(|r| r.writes.len()).sum();
    let mut writes = Vec::with_capacity(total_writes);
    let mut read_bounds = vec![None; num_buffers];
    let mut write_bounds = vec![None; num_buffers];
    let union_bound = |dst: &mut Option<(usize, usize)>, src: Option<(usize, usize)>| {
        if let Some((slo, shi)) = src {
            *dst = Some(match *dst {
                Some((dlo, dhi)) => (dlo.min(slo), dhi.max(shi)),
                None => (slo, shi),
            });
        }
    };
    for mut res in results {
        writes.append(&mut res.writes);
        for buf in 0..num_buffers {
            union_bound(&mut read_bounds[buf], res.read_bounds[buf]);
            union_bound(&mut write_bounds[buf], res.write_bounds[buf]);
        }
    }
    WgMemResult {
        writes,
        read_bounds,
        write_bounds,
    }
}
