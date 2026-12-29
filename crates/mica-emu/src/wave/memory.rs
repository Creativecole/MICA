//! Alternate execution holds stores until VM retirement and checks for
//! overlapping accesses between queues that have no common ordering.
use super::{VmOp, Wave};
use crate::mem::MemSpace;
use std::collections::VecDeque;

struct Store {
    buffer: usize,
    start: usize,
    data: [u8; 4],
    len: usize,
}

impl Store {
    fn overlaps(&self, buffer: usize, start: usize) -> bool {
        self.buffer == buffer && self.start < start + 4 && start < self.start + self.len
    }
}

#[derive(Clone, Copy)]
struct ScratchStore {
    lane: usize,
    start: usize,
    data: [u8; 4],
    len: usize,
}

#[derive(Default)]
pub(crate) struct PendingMemory {
    stores: VecDeque<Vec<Store>>,
    scratch_stores: VecDeque<Vec<ScratchStore>>,
    scalar: Vec<(usize, usize)>,
    reads: VecDeque<Vec<usize>>,
    /// Per-LDS-word reference counts for O(1) async hazard checks during alternate replay.
    dma_pending_cnt: Vec<u16>,
    ds_read_pending_cnt: Vec<u16>,
    ds_write_pending_cnt: Vec<u16>,
}

impl PendingMemory {
    pub(crate) fn with_lds_words(lds_words: usize) -> Self {
        Self {
            stores: VecDeque::new(),
            scratch_stores: VecDeque::new(),
            scalar: Vec::new(),
            reads: VecDeque::new(),
            dma_pending_cnt: vec![0u16; lds_words],
            ds_read_pending_cnt: vec![0u16; lds_words],
            ds_write_pending_cnt: vec![0u16; lds_words],
        }
    }

    #[inline]
    pub(super) fn push_scratch_store(
        &mut self,
        lane: usize,
        start: usize,
        data: [u8; 4],
        len: usize,
    ) {
        if let Some(batch) = self.scratch_stores.back_mut() {
            batch.push(ScratchStore {
                lane,
                start,
                data,
                len,
            });
        }
    }

    #[inline]
    pub(super) fn read_u32_overlay(&self, buffer: usize, start: usize, fallback: u32) -> u32 {
        let mut out = fallback.to_le_bytes();
        let end = start + 4;
        for batch in &self.stores {
            for s in batch {
                if s.buffer != buffer {
                    continue;
                }
                let s_end = s.start + s.len;
                let lo = start.max(s.start);
                let hi = end.min(s_end);
                if lo < hi {
                    out[lo - start..hi - start]
                        .copy_from_slice(&s.data[lo - s.start..hi - s.start]);
                }
            }
        }
        u32::from_le_bytes(out)
    }

    #[inline]
    pub(super) fn overlay_scratch(&self, lane: usize, start: usize, out: &mut [u8]) {
        let end = start + out.len();
        for batch in &self.scratch_stores {
            for s in batch {
                if s.lane != lane {
                    continue;
                }
                let s_end = s.start + s.len;
                let lo = start.max(s.start);
                let hi = end.min(s_end);
                if lo < hi {
                    out[lo - start..hi - start]
                        .copy_from_slice(&s.data[lo - s.start..hi - s.start]);
                }
            }
        }
    }

    pub(super) fn scalar_load(&mut self, buffer: usize, start: usize) -> Result<(), String> {
        if self
            .stores
            .iter()
            .flatten()
            .any(|s| s.overlaps(buffer, start))
        {
            return Err(format!(
                "SMEM load overlaps pending VM store at buffer {buffer} byte {start}"
            ));
        }
        self.scalar.push((buffer, start));
        Ok(())
    }

    pub(super) fn retire_lgkm(&mut self, n: usize) {
        if n == 0 {
            self.scalar.clear();
        }
        while self.reads.len() > n {
            if let Some(batch) = self.reads.pop_front() {
                for idx in batch {
                    self.ds_read_pending_cnt[idx] -= 1;
                }
            }
        }
    }

    #[inline]
    pub(super) fn begin_read(&mut self) {
        self.reads.push_back(Vec::new());
    }

    #[inline]
    pub(super) fn read(&mut self, index: usize) {
        self.ds_read_pending_cnt[index] += 1;
        self.reads
            .back_mut()
            .expect("DS read in progress")
            .push(index);
    }

    #[inline]
    pub(super) fn record_ds_write(&mut self, index: usize) {
        if let Some(slot) = self.ds_write_pending_cnt.get_mut(index) {
            *slot += 1;
        }
    }

    #[inline]
    pub(super) fn clear_ds_writes(&mut self, writes: &[(usize, super::LdsWord)]) {
        for &(index, _) in writes {
            if let Some(slot) = self.ds_write_pending_cnt.get_mut(index) {
                *slot = slot.saturating_sub(1);
            }
        }
    }

    #[inline]
    pub(super) fn record_dma_writes(&mut self, writes: &[(usize, super::LdsWord)]) {
        for &(index, _) in writes {
            if let Some(slot) = self.dma_pending_cnt.get_mut(index) {
                *slot += 1;
            }
        }
    }

    #[inline]
    pub(super) fn clear_dma_writes(&mut self, writes: &[(usize, super::LdsWord)]) {
        for &(index, _) in writes {
            if let Some(slot) = self.dma_pending_cnt.get_mut(index) {
                *slot = slot.saturating_sub(1);
            }
        }
    }

    pub(super) fn retire_store(&mut self, buffers: &mut MemSpace<'_>, scratch: &mut [Vec<u8>]) {
        for s in self
            .stores
            .pop_front()
            .expect("one batch per store instruction")
        {
            let _ = buffers.write_bytes(s.buffer, s.start, &s.data[..s.len]);
        }
        if let Some(sbatch) = self.scratch_stores.pop_front() {
            for s in sbatch {
                scratch[s.lane][s.start..s.start + s.len].copy_from_slice(&s.data[..s.len]);
            }
        }
    }
}

impl Wave {
    #[inline]
    pub(super) fn begin_store(&mut self) {
        if let Some(mem) = &mut self.pending {
            mem.stores.push_back(Vec::new());
            mem.scratch_stores.push_back(Vec::new());
        }
    }

    #[inline]
    pub(super) fn store_direct(
        &mut self,
        buffer: usize,
        start: usize,
        value: u32,
        len: usize,
        buffers: &mut MemSpace<'_>,
    ) -> Result<(), String> {
        let data = value.to_le_bytes();
        if let Some(mem) = &mut self.pending {
            let s = Store {
                buffer,
                start,
                data,
                len,
            };
            if mem.scalar.iter().any(|&(b, p)| s.overlaps(b, p)) {
                return Err(format!(
                    "VM store overlaps pending SMEM load at buffer {buffer} byte {start}"
                ));
            }
            mem.stores.back_mut().expect("store in progress").push(s);
        } else if !buffers.write_bytes(buffer, start, &data[..len]) {
            return Err(format!("buffer {buffer} out of bounds at {start}"));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn check_dma(&self, index: usize) -> Result<(), String> {
        if let Some(mem) = &self.pending {
            if mem.ds_read_pending_cnt.get(index).copied().unwrap_or(0) != 0
                || mem.ds_write_pending_cnt.get(index).copied().unwrap_or(0) != 0
            {
                return Err(format!(
                    "DMA overlaps pending DS access at LDS byte {}",
                    index * 4
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn check_ds(&self, index: usize, width: usize) -> Result<(), String> {
        if let Some(mem) = &self.pending {
            let end = (index + width).min(mem.dma_pending_cnt.len());
            if mem.dma_pending_cnt[index..end].iter().any(|&c| c != 0) {
                return Err(format!(
                    "DS access overlaps pending DMA at LDS byte {}",
                    index * 4
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn retire_vm(&mut self, n: usize, buffers: &mut MemSpace<'_>) {
        while self.vm.len() > n {
            match self.vm.pop_front() {
                Some(VmOp::BufferDword(d, mask, file)) => self.retire(d..d + 1, mask, file),
                Some(VmOp::Load(range, mask, file)) => self.retire(range, mask, file),
                Some(VmOp::AtomicLoad(range, mask, file)) => {
                    self.retire(range, mask, file);
                    if let Some(mem) = &mut self.pending {
                        mem.retire_store(buffers, &mut self.scratch);
                    }
                }
                Some(VmOp::ToLds(words)) => {
                    if let Some(mem) = &mut self.pending {
                        mem.clear_dma_writes(&words);
                    }
                    for (idx, word) in words {
                        self.write_local(idx, word);
                    }
                }
                Some(VmOp::Store) => {
                    if let Some(mem) = &mut self.pending {
                        mem.retire_store(buffers, &mut self.scratch);
                    }
                }
                None => break,
            }
        }
    }
}
