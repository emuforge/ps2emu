//! A list of words that can live in memory that somebody lends, such as a GPU's buffer.

use std::ops::Deref;

/// Works like a `Vec<u32>`. While it fits, it is in the memory from [`Self::lend`], and moves
/// to its own when it does not.
#[derive(Debug, Default)]
pub struct WordList {
    /// All of it can be written, so its length is the room there is.
    own: Vec<u32>,
    lent: Option<&'static mut [u32]>,
    in_lent: bool,
    len: usize,
}

impl WordList {
    /// An empty list with room for `words` in its own memory.
    #[must_use]
    pub fn with_capacity(words: usize) -> Self {
        Self { own: vec![0; words], ..Self::default() }
    }

    /// Empties the list and goes on in `words`.
    pub fn lend(&mut self, words: &'static mut [u32]) {
        *self = Self { lent: Some(words), in_lent: true, ..Self::default() };
    }

    /// Gives back what was lent, which holds the list if [`Self::is_in_lent`] says so. The
    /// list is empty then, and as it was otherwise.
    pub fn take_lent(&mut self) -> Option<&'static mut [u32]> {
        if std::mem::take(&mut self.in_lent) {
            self.len = 0;
        }
        self.lent.take()
    }

    /// Whether the words are in lent memory.
    #[must_use]
    pub const fn is_in_lent(&self) -> bool {
        self.in_lent
    }

    /// Empties the list, which goes on in lent memory if there is some.
    pub fn clear(&mut self) {
        self.len = 0;
        if self.lent.is_some() && !self.in_lent {
            self.in_lent = true;
            self.own = Vec::new();
        }
    }

    /// Drops all but the first `len` words.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    #[inline(always)]
    fn space(&mut self) -> &mut [u32] {
        match &mut self.lent {
            Some(lent) if self.in_lent => lent,
            _ => &mut self.own,
        }
    }

    #[cold]
    fn make_room(&mut self, words: usize) {
        let room = words.next_power_of_two().max(1024);
        if self.in_lent {
            self.own = vec![0; room];
            if let Some(lent) = &self.lent {
                self.own[..self.len].copy_from_slice(&lent[..self.len]);
            }
            self.in_lent = false;
        } else {
            self.own.resize(room, 0);
        }
    }

    /// Adds `words` words, which hold anything until the caller has written them.
    #[inline(always)]
    pub fn grow(&mut self, words: usize) -> &mut [u32] {
        let (start, end) = (self.len, self.len + words);
        if end > self.space().len() {
            self.make_room(end);
        }
        self.len = end;
        &mut self.space()[start..end]
    }

    /// Adds `words` at the end.
    #[inline(always)]
    pub fn extend_from_slice(&mut self, words: &[u32]) {
        self.grow(words.len()).copy_from_slice(words);
    }

    /// Adds little-endian words. Bytes after the last whole one are left out.
    pub fn extend_from_bytes(&mut self, bytes: &[u8]) {
        let words = bytes.as_chunks::<4>().0;
        for (to, from) in self.grow(words.len()).iter_mut().zip(words) {
            *to = u32::from_le_bytes(*from);
        }
    }
}

impl Deref for WordList {
    type Target = [u32];

    #[inline(always)]
    fn deref(&self) -> &[u32] {
        match &self.lent {
            Some(lent) if self.in_lent => &lent[..self.len],
            _ => &self.own[..self.len],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_the_same_in_lent_memory_and_after_it_outgrows_it() {
        let mut list = WordList::default();
        let mut same = Vec::new();
        list.lend(Box::leak(Box::new([9; 10])));
        for round in 0..3u32 {
            for i in 0..=round * 6 {
                list.extend_from_slice(&[i, round]);
                same.extend_from_slice(&[i, round]);
                assert_eq!(&*list, &same[..]);
                assert_eq!(list.is_in_lent(), same.len() <= 10);
            }
            list.truncate(1);
            assert_eq!(&*list, &same[..1]);
            list.clear();
            same.clear();
            assert!(list.is_empty() && list.is_in_lent());
        }
        list.extend_from_bytes(&[1, 2, 3, 4, 5]);
        assert_eq!(&*list, [0x0403_0201]);
        assert_eq!(list.take_lent().map(|w| w.len()), Some(10));
        assert!(list.is_empty() && list.take_lent().is_none());
    }
}
