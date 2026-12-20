//! Alternate execution holds stores until VM retirement and checks for
//! overlapping accesses between queues that have no common ordering.
use super::{VmOp, Wave};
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

#[derive(Default)]
pub(crate) struct PendingMemory {
    stores: VecDeque<Vec<Store>>,
    scalar: Vec<(usize, usize)>,
    reads: VecDeque<Vec<usize>>,
}

impl PendingMemory {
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
            self.reads.pop_front();
        }
    }
    pub(super) fn begin_read(&mut self) {
        self.reads.push_back(Vec::new());
    }
    pub(super) fn read(&mut self, index: usize) {
        self.reads
            .back_mut()
            .expect("DS read in progress")
            .push(index);
    }
    pub(super) fn retire_store(&mut self, buffers: &mut [Vec<u8>]) {
        for s in self
            .stores
            .pop_front()
            .expect("one batch per store instruction")
        {
            buffers[s.buffer][s.start..s.start + s.len].copy_from_slice(&s.data[..s.len]);
        }
    }
}

impl Wave {
    pub(super) fn begin_store(&mut self) {
        if let Some(mem) = &mut self.pending {
            mem.stores.push_back(Vec::new());
        }
    }
    pub(super) fn store(
        &mut self,
        buffer: usize,
        start: usize,
        dst: &mut [u8],
        value: u32,
    ) -> Result<(), String> {
        let data = value.to_le_bytes();
        if let Some(mem) = &mut self.pending {
            let s = Store {
                buffer,
                start,
                data,
                len: dst.len(),
            };
            if mem.scalar.iter().any(|&(b, p)| s.overlaps(b, p)) {
                return Err(format!(
                    "VM store overlaps pending SMEM load at buffer {buffer} byte {start}"
                ));
            }
            mem.stores.back_mut().expect("store in progress").push(s);
        } else {
            dst.copy_from_slice(&data[..dst.len()]);
        }
        Ok(())
    }
    pub(super) fn check_dma(&self, index: usize) -> Result<(), String> {
        if let Some(mem) = &self.pending {
            if mem.reads.iter().flatten().any(|&i| i == index)
                || self.ds_writes.iter().any(|w| w.0 == index)
            {
                return Err(format!(
                    "DMA overlaps pending DS access at LDS byte {}",
                    index * 4
                ));
            }
        }
        Ok(())
    }
    pub(super) fn check_ds(&self, index: usize, width: usize) -> Result<(), String> {
        if self.pending.is_some()
            && self.vm.iter().any(|op| match op {
                VmOp::ToLds(xs) => xs.iter().any(|(i, _)| (index..index + width).contains(i)),
                _ => false,
            })
        {
            return Err(format!(
                "DS access overlaps pending DMA at LDS byte {}",
                index * 4
            ));
        }
        Ok(())
    }
    pub(super) fn retire_vm(&mut self, n: usize, buffers: &mut [Vec<u8>]) {
        while self.vm.len() > n {
            match self.vm.pop_front() {
                Some(VmOp::Load(range, mask, file)) => self.retire(range, mask, file),
                Some(VmOp::ToLds(words)) => self.local.extend(words),
                Some(VmOp::Store) => {
                    if let Some(mem) = &mut self.pending {
                        mem.retire_store(buffers);
                    }
                }
                None => break,
            }
        }
    }
}
