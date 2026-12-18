//! 2 MB HugePage (`MAP_HUGETLB`) DMA Arena with `mlock` and 4096-byte aligned ping-pong slots.
//!
//! Reduces TLB entries for a 256 MB DMA arena from 65,536 (4 KB pages) to 128 (2 MB pages),
//! preventing TLB thrashing on a single-core CPU.

use std::ptr::NonNull;
use std::slice;

pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024; // 2 MB HugePage
pub const DEFAULT_ARENA_BYTES: usize = 256 * 1024 * 1024; // 256 MB DMA Arena (128 HugePages)
pub const LBA_ALIGN: usize = 4096;

/// DMA memory arena backed by 2 MB HugePages (`MAP_HUGETLB`) or 2 MB-aligned Transparent HugePages
/// (`MADV_HUGEPAGE`) with `mlock`.
pub struct HugeArena {
    ptr: NonNull<u8>,
    size: usize,
    is_hugepage: bool,
    is_thp: bool,
    is_locked: bool,
}

// SAFETY: HugeArena owns an exclusive mmap region and manages its lifetime via Drop.
unsafe impl Send for HugeArena {}
unsafe impl Sync for HugeArena {}

impl HugeArena {
    /// Allocates the default 256 MB DMA arena.
    pub fn allocate() -> Option<Self> {
        Self::allocate_with_size(DEFAULT_ARENA_BYTES)
    }

    /// Allocates a DMA arena of `size` bytes, aligned to 2 MB whenever possible so Linux
    /// backs all full 2 MB regions with 2 MB TLB entries (`MAP_HUGETLB` or `MADV_HUGEPAGE`),
    /// pinned in RAM with `mlock`.
    pub fn allocate_with_size(requested_bytes: usize) -> Option<Self> {
        if requested_bytes == 0 {
            return None;
        }
        let size = (requested_bytes + LBA_ALIGN - 1) & !(LBA_ALIGN - 1);

        // Try explicit 2 MB HugePages first (MAP_HUGETLB)
        let mut is_hugepage = true;
        let mut is_thp = false;
        let mut raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB,
                -1,
                0,
            )
        };

        if raw == libc::MAP_FAILED {
            is_hugepage = false;
            if size >= HUGE_PAGE_SIZE {
                // Over-allocate by 2 MB, align base to 2 MB boundary, trim slack, and advise MADV_HUGEPAGE
                let alloc_len = size + HUGE_PAGE_SIZE;
                let base = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        alloc_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                if base != libc::MAP_FAILED {
                    let raw_addr = base as usize;
                    let aligned_addr = (raw_addr + HUGE_PAGE_SIZE - 1) & !(HUGE_PAGE_SIZE - 1);
                    let prefix = aligned_addr - raw_addr;
                    let suffix = (raw_addr + alloc_len) - (aligned_addr + size);
                    unsafe {
                        if prefix > 0 {
                            libc::munmap(base, prefix);
                        }
                        if suffix > 0 {
                            libc::munmap((aligned_addr + size) as *mut libc::c_void, suffix);
                        }
                        let madv = libc::madvise(
                            aligned_addr as *mut libc::c_void,
                            size,
                            libc::MADV_HUGEPAGE,
                        );
                        is_thp = madv == 0 && aligned_addr.is_multiple_of(HUGE_PAGE_SIZE);
                    }
                    raw = aligned_addr as *mut libc::c_void;
                }
            } else {
                raw = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        size,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
            }
        }

        if raw == libc::MAP_FAILED {
            return None;
        }

        // Pin pages in physical RAM so the kernel never swaps them out
        let lock_res = unsafe { libc::mlock(raw, size) };
        let is_locked = lock_res == 0;

        NonNull::new(raw as *mut u8).map(|ptr| Self {
            ptr,
            size,
            is_hugepage,
            is_thp,
            is_locked,
        })
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn is_hugepage(&self) -> bool {
        self.is_hugepage
    }

    #[inline]
    pub fn is_thp(&self) -> bool {
        self.is_thp
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.is_locked
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Splits the arena into `num_slots` disjoint 4096-byte LBA-aligned raw DMA regions.
    #[inline]
    pub fn sub_slot_raw(&self, slot_id: usize, num_slots: usize) -> (*mut u8, usize) {
        let slots = num_slots.max(1);
        let stride = (self.size / slots) & !(LBA_ALIGN - 1);
        let offset = (slot_id % slots) * stride;
        (unsafe { self.ptr.as_ptr().add(offset) }, stride)
    }

    /// Returns a 4096-byte aligned mutable slice for a ping-pong DMA slot (`slot_id` 0 or 1).
    pub fn ping_pong_slot_mut(&mut self, slot_id: usize, needed_bytes: usize) -> Option<&mut [u8]> {
        let half = (self.size / 2) & !(LBA_ALIGN - 1);
        if needed_bytes > half {
            return None;
        }
        let offset = (slot_id % 2) * half;
        // SAFETY: offset + needed_bytes <= self.size and exclusively borrowed via &mut self
        Some(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), needed_bytes) })
    }

    /// Returns an immutable slice for a ping-pong DMA slot (`slot_id` 0 or 1).
    pub fn ping_pong_slot(&self, slot_id: usize, len: usize) -> Option<&[u8]> {
        let half = (self.size / 2) & !(LBA_ALIGN - 1);
        if len > half {
            return None;
        }
        let offset = (slot_id % 2) * half;
        Some(unsafe { slice::from_raw_parts(self.ptr.as_ptr().add(offset), len) })
    }
}

impl Drop for HugeArena {
    fn drop(&mut self) {
        unsafe {
            if self.is_locked {
                libc::munlock(self.ptr.as_ptr() as *mut libc::c_void, self.size);
            }
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_allocates_and_splits_ping_pong_slots() {
        let mut arena = HugeArena::allocate_with_size(4 * 1024 * 1024).expect("arena alloc");
        assert_eq!(arena.size(), 4 * 1024 * 1024);
        assert_eq!((arena.as_ptr() as usize) % LBA_ALIGN, 0);
        assert_eq!((arena.as_ptr() as usize) % HUGE_PAGE_SIZE, 0);
        assert!(arena.is_hugepage() || arena.is_thp());

        {
            let slot0 = arena.ping_pong_slot_mut(0, 4096).expect("slot0");
            slot0[0] = 0xAB;
            slot0[4095] = 0xCD;
        }
        {
            let slot1 = arena.ping_pong_slot_mut(1, 4096).expect("slot1");
            slot1[0] = 0x12;
        }

        assert_eq!(arena.ping_pong_slot(0, 4096).unwrap()[0], 0xAB);
        assert_eq!(arena.ping_pong_slot(1, 4096).unwrap()[0], 0x12);
    }
}
