//! Fixed-capacity word ring buffer for a single SIF DMA FIFO.
//!
//! No heap allocation occurs while the emulator runs. The Emotion Engine side
//! pushes and pops 128-bit quadwords (four little-endian 32-bit words); the
//! I/O processor side pushes and pops 32-bit words.

use forge_state::{StateIo, Stateful};
use ps2_types::dma::Qword;

/// Guess for each SIF FIFO's capacity, in 32-bit words (8 quadwords, 128 bytes).
///
/// Not known: ps2tek ("SIF DMA") documents the SIF0 and SIF1 FIFOs without
/// stating their depth. A hardware test that fills a FIFO while the opposite
/// DMA channel is stopped, or ps2autotests' `sif/` suite, would settle the
/// exact depth.
pub const FIFO_WORDS: usize = 32;

/// Fixed-capacity ring buffer of 32-bit words for one SIF port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fifo {
    data: [u32; FIFO_WORDS],
    head: u32,
    len: u32,
}

impl Default for Fifo {
    fn default() -> Self {
        Self::new()
    }
}

impl Fifo {
    /// Creates an empty FIFO.
    #[must_use]
    pub const fn new() -> Self {
        Self { data: [0; FIFO_WORDS], head: 0, len: 0 }
    }

    /// Clears all buffered words.
    pub const fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Number of 32-bit words currently buffered.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the FIFO holds no words.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of free 32-bit word slots.
    #[must_use]
    pub const fn free_words(&self) -> usize {
        FIFO_WORDS - self.len as usize
    }

    /// Number of whole 128-bit quadwords available to read.
    #[must_use]
    pub const fn available_qwords(&self) -> usize {
        self.len as usize / 4
    }

    /// Number of whole 128-bit quadwords that can be written.
    #[must_use]
    pub const fn free_qwords(&self) -> usize {
        self.free_words() / 4
    }

    /// Pushes one 32-bit word if space is available.
    pub fn push_word(&mut self, word: u32) -> bool {
        if self.free_words() == 0 {
            return false;
        }
        let tail = (self.head as usize + self.len as usize) % FIFO_WORDS;
        self.data[tail] = word;
        self.len += 1;
        true
    }

    /// Pops the oldest 32-bit word if non-empty.
    pub fn pop_word(&mut self) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let word = self.data[self.head as usize];
        self.head = ((self.head as usize + 1) % FIFO_WORDS) as u32;
        self.len -= 1;
        Some(word)
    }

    /// Pushes as many 32-bit words from `src` as fit, returning the count pushed.
    pub fn push_words(&mut self, src: &[u32]) -> usize {
        let count = src.len().min(self.free_words());
        for &word in &src[..count] {
            let tail = (self.head as usize + self.len as usize) % FIFO_WORDS;
            self.data[tail] = word;
            self.len += 1;
        }
        count
    }

    /// Pops up to `dst.len()` 32-bit words into `dst`, returning the count popped.
    pub fn pop_words(&mut self, dst: &mut [u32]) -> usize {
        let count = dst.len().min(self.len());
        for slot in &mut dst[..count] {
            *slot = self.data[self.head as usize];
            self.head = ((self.head as usize + 1) % FIFO_WORDS) as u32;
            self.len -= 1;
        }
        count
    }

    /// Pushes as many 128-bit quadwords (little-endian word order) as fit,
    /// returning the number of quadwords pushed.
    pub fn push_qwords(&mut self, src: &[Qword]) -> usize {
        let count = src.len().min(self.free_qwords());
        for &qw in &src[..count] {
            let words = [qw as u32, (qw >> 32) as u32, (qw >> 64) as u32, (qw >> 96) as u32];
            let pushed = self.push_words(&words);
            debug_assert_eq!(pushed, 4);
        }
        count
    }

    /// Pops up to `dst.len()` whole 128-bit quadwords (little-endian word order)
    /// into `dst`, returning the number of quadwords popped.
    pub fn pop_qwords(&mut self, dst: &mut [Qword]) -> usize {
        let count = dst.len().min(self.available_qwords());
        for slot in &mut dst[..count] {
            let mut words = [0u32; 4];
            let popped = self.pop_words(&mut words);
            debug_assert_eq!(popped, 4);
            *slot = u128::from(words[0])
                | (u128::from(words[1]) << 32)
                | (u128::from(words[2]) << 64)
                | (u128::from(words[3]) << 96);
        }
        count
    }
}

impl Stateful for Fifo {
    fn state(&mut self, io: &mut StateIo) {
        self.data.state(io);
        self.head.state(io);
        self.len.state(io);
        if io.loading() && (self.head as usize >= FIFO_WORDS || self.len as usize > FIFO_WORDS) {
            io.fail("SIF FIFO head or length out of range");
            self.head = 0;
            self.len = 0;
        }
    }
}
