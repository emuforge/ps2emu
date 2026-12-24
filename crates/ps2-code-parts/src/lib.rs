//! The memory for compiled code, filled part by part and then around again.
//!
//! When a part is full, the next one is emptied and filled anew. So only the oldest blocks go
//! at a time, and they are compiled again one by one, as the program comes to them.

#![deny(unsafe_code)]
#![cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]

use std::ops::Range;

use forge_jit_memory::CodeMemory;

/// The most bytes that one block takes.
pub const MOST_FOR_BLOCK: usize = 32 * 1024;

#[derive(Default)]
struct Part {
    /// The key and the code of each block.
    blocks: Vec<(u32, *const u8)>,
    /// Where the direct jumps of these blocks lead.
    targets: Vec<u32>,
}

/// What was in a part that is filled anew.
pub struct Dropped {
    /// The addresses of its code.
    code: Range<usize>,
    /// The key and the code of each block.
    pub blocks: Vec<(u32, *const u8)>,
    /// Where its direct jumps lead, each address once.
    pub targets: Vec<u32>,
}

impl Dropped {
    /// Whether `code` is in the part.
    #[must_use]
    pub fn contains(&self, code: *const u8) -> bool {
        self.code.contains(&(code as usize))
    }
}

/// The memory and its parts.
pub struct CodeParts {
    /// Used directly only for the code that stays, which [`Self::begin`] ends.
    pub memory: CodeMemory,
    /// How much of it stays.
    kept: usize,
    part_len: usize,
    parts: Vec<Part>,
    /// The part that is being filled, and the next free place in the memory.
    now: usize,
    at: usize,
    /// Whether all parts have been filled once.
    around: bool,
}

impl CodeParts {
    /// `count` parts of `part_len` bytes, a power of two.
    ///
    /// # Errors
    /// When the system gives no memory for code.
    ///
    /// # Panics
    /// When there are fewer than two parts, or a block does not fit into one.
    pub fn new(count: usize, part_len: usize) -> std::io::Result<Self> {
        assert!(count > 1 && part_len > MOST_FOR_BLOCK && part_len.is_power_of_two());
        let memory = CodeMemory::new(count * part_len)?;
        let parts = std::iter::repeat_with(Part::default).take(count).collect();
        Ok(Self { memory, kept: 0, part_len, parts, now: 0, at: 0, around: false })
    }

    /// What was pushed to `memory` stays, and the blocks follow it.
    pub fn begin(&mut self) {
        self.parts.fill_with(Part::default);
        self.now = 0;
        self.kept = self.memory.used();
        self.at = self.kept;
        self.around = false;
    }

    /// Makes room for a block. Gives what was in the place that is used from here on: no jump
    /// may lead there any more when the next block is pushed.
    pub fn make_room(&mut self) -> Option<Dropped> {
        if self.at + MOST_FOR_BLOCK <= (self.now + 1) * self.part_len {
            return None;
        }
        if !self.around {
            self.memory.align(self.part_len);
        }
        self.now += 1;
        if self.now == self.parts.len() {
            self.now = 0;
            self.around = true;
        }
        self.at = if self.now == 0 { self.kept } else { self.now * self.part_len };
        if !self.around {
            return None;
        }
        let Part { blocks, mut targets } = std::mem::take(&mut self.parts[self.now]);
        targets.sort_unstable();
        targets.dedup();
        let start = self.start() as usize;
        let code = start + self.at..start + (self.now + 1) * self.part_len;
        Some(Dropped { code, blocks, targets })
    }

    /// Where the memory begins.
    fn start(&self) -> *const u8 {
        self.memory.next().wrapping_sub(self.memory.used())
    }

    /// Copies the code of a block into the current part and gives its address, or `None` when
    /// it does not fit.
    #[allow(unsafe_code)]
    pub fn push(&mut self, code: &[u8]) -> Option<*const u8> {
        let at = self.at.next_multiple_of(16);
        if at + code.len() > (self.now + 1) * self.part_len {
            return None;
        }
        let to = self.start().wrapping_add(at);
        if self.around {
            // SAFETY: compiled code does not run while blocks are compiled, and nothing leads
            // to what was here: the caller unlinked what `make_room` gave.
            let written = unsafe { self.memory.patch(to, code) };
            debug_assert!(written);
        } else {
            self.memory.align(16);
            let pushed = self.memory.push(code)?;
            debug_assert_eq!(pushed, to);
        }
        self.at = at + code.len();
        Some(to)
    }

    /// Notes the block that was pushed last: its key, such as its address in the program, and
    /// the keys that its direct jumps lead to.
    pub fn note(&mut self, key: u32, code: *const u8, targets: impl Iterator<Item = u32>) {
        let part = &mut self.parts[self.now];
        part.blocks.push((key, code));
        part.targets.extend(targets);
    }
}
