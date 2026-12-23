//! Stores of interpreted instructions, which may write to compiled code.

const RAM_LEN: usize = 32 << 20;

/// The last store of an interpreted instruction.
#[derive(Default)]
pub struct LastStore {
    pub phys: u32,
    bytes: u8,
}

impl LastStore {
    /// The words of main RAM that it wrote.
    pub fn words(&self) -> std::ops::Range<usize> {
        let (from, len) = (self.phys as usize, usize::from(self.bytes));
        if len == 0 || from + len > RAM_LEN {
            return 0..0;
        }
        from / 4..(from + len).div_ceil(4)
    }
}

impl ps2_ee::StepObserver for LastStore {
    fn on_data_write(&mut self, phys: u32, _value: u128, bytes: u8) {
        *self = Self { phys, bytes };
    }
}
