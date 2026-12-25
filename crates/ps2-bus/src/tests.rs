//! Unit tests for `ps2-bus`: every register, DMAC transfer mode and tag ID,
//! INTC and DMAC interrupts, all four timers, savestate layout pinning, and
//! `lazy_matches_stepped` equivalence for timers and the DMAC.

use super::*;
use ps2_types::dma::{Direction, DmaPeer, EeChannel, Qword};
use ps2_types::sched::{NEVER, lazy_matches_stepped};

/// Helper to assemble a 128-bit DMAtag (ps2tek, "DMAC Chain Mode").
const fn make_tag(qwc: u16, pce: u8, id: u8, irq: bool, addr: u32, upper: u64) -> Qword {
    let low = (qwc as u32)
        | (((pce as u32) & 0x3) << 26)
        | (((id as u32) & 0x7) << 28)
        | (if irq { 1u32 << 31 } else { 0 });
    (low as u128) | ((addr as u128) << 32) | ((upper as u128) << 64)
}

/// Deterministic mock `DmaPeer` for external DMAC channel tests and
/// `lazy_matches_stepped` verification.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MockPeer {
    channel: EeChannel,
    dreq_ready: bool,
    tte_accept: bool,
    max_per_call: usize,
    tx_log: Vec<Qword>,
    tx_cycles: Vec<Cycle>,
    tte_log: Vec<u64>,
    rx_queue: Vec<Qword>,
    rx_cursor: usize,
    end_count: u32,
    last_end_cycle: Cycle,
}

impl MockPeer {
    fn sink(channel: EeChannel) -> Self {
        Self {
            channel,
            dreq_ready: true,
            tte_accept: true,
            max_per_call: usize::MAX,
            tx_log: Vec::new(),
            tx_cycles: Vec::new(),
            tte_log: Vec::new(),
            rx_queue: Vec::new(),
            rx_cursor: 0,
            end_count: 0,
            last_end_cycle: 0,
        }
    }

    fn source(channel: EeChannel, qwords: Vec<Qword>) -> Self {
        Self { rx_queue: qwords, ..Self::sink(channel) }
    }
}

impl DmaPeer for MockPeer {
    fn dreq(&mut self, _now: Cycle) -> bool {
        self.dreq_ready
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        if !self.dreq_ready {
            return 0;
        }
        let limit = data.len().min(self.max_per_call);
        match dir {
            Direction::ToPeer => {
                self.tx_log.extend_from_slice(&data[..limit]);
                self.tx_cycles.push(now);
                limit
            }
            Direction::FromPeer => {
                let avail = self.rx_queue.len().saturating_sub(self.rx_cursor);
                let n = limit.min(avail);
                data[..n].copy_from_slice(&self.rx_queue[self.rx_cursor..self.rx_cursor + n]);
                self.rx_cursor += n;
                n
            }
        }
    }

    fn transfer_tag_upper(&mut self, upper: u64, _now: Cycle) -> bool {
        if !self.dreq_ready || !self.tte_accept {
            return false;
        }
        self.tte_log.push(upper);
        true
    }

    fn end(&mut self, now: Cycle) {
        self.end_count += 1;
        self.last_end_cycle = now;
    }
}

impl DmaPeers for MockPeer {
    fn peer(&mut self, channel: EeChannel) -> Option<&mut dyn DmaPeer> {
        if channel == self.channel { Some(self) } else { None }
    }
}

/// Pairs a `Bus` with a `MockPeer` and implements `Timed` so external DMAC
/// transfers can be verified directly with `ps2_types::sched::lazy_matches_stepped`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BusWithPeer {
    bus: Bus,
    peer: MockPeer,
}

impl Timed for BusWithPeer {
    fn next_event(&self) -> Cycle {
        self.bus.next_event()
    }

    fn catch_up(&mut self, to: Cycle) {
        self.bus.catch_up_with_peers(to, &mut self.peer);
    }
}

// ---------------------------------------------------------------------------
// Savestate layout & round-trip
// ---------------------------------------------------------------------------

#[test]
fn the_saved_layout_of_the_bus_is_pinned() {
    let mut io = StateIo::probe();
    Bus::default().state_section(&mut io);
    let channel_shape = "4,4,4,4,4,4,4,1,1,1,8,1,1,1,1,";
    let expected = format!(
        "EBUSv4{{8,seq(1,)seq(1,){}8,{}{}{}1,4,4,2,2,2,2,8,8,8,8,}}",
        "4,".repeat(3),
        "4,".repeat(8),
        channel_shape.repeat(10),
        "4,".repeat(16),
    );
    assert_eq!(io.shape(), expected);
}

#[test]
fn a_bus_savestate_round_trips_and_rejects_invalid_memory_lengths() {
    let mut original = Bus::new(0xA5, true);
    original.write32(0x0000_0020, 0x1122_3344, 0);
    original.scratchpad(0)[0..4].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    original.write32(0x1000_F010, 0x0204, 0);
    original.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    original.write32(0x1000_0020, 0x1234, 0);
    original.mch_ricm = 0x0021_005F;
    original.mch_drd = 0x08C0;
    original.rdram_init = [0x08C0, 0x08C1];
    original.rdram_devid = [0x0010, 0x0020];

    let mut save_io = StateIo::save();
    original.state_section(&mut save_io);
    assert_eq!(save_io.failed(), None);
    let bytes = save_io.into_bytes();

    let mut loaded = Bus::new(0, false);
    loaded.write8(0x1000_F180, b'X', 0);
    assert_eq!(loaded.kputchar_output(), b"X");
    let mut load_io = StateIo::load(bytes);
    loaded.state_section(&mut load_io);
    assert_eq!(load_io.failed(), None);
    assert!(loaded.kputchar_output().is_empty());
    assert!(loaded == original, "loaded bus state differs from original");

    // A savestate with empty RAM (from Bus::default) must be rejected on load.
    let mut bad_save = StateIo::save();
    Bus::default().state_section(&mut bad_save);
    let mut target = Bus::new(0, false);
    let mut bad_load = StateIo::load(bad_save.into_bytes());
    target.state_section(&mut bad_load);
    assert!(bad_load.failed().is_some());
}

#[test]
fn ebus_v1_savestate_loads_with_rdram_defaults() {
    let mut source = Bus::new(0x5A, true);
    source.at = 1234;
    source.write32(0x0000_0040, 0xCAFE_BABE, 1234);
    source.scratchpad(1234)[0..4].copy_from_slice(&0x1357_2468u32.to_le_bytes());
    source.write32(0x1000_E000, dmac::D_CTRL_DMAE, 1234);
    source.write32(EeChannel::Gif.base() + dmac::MADR_OFFSET, 0x0000_1200, 1234);
    source.write32(0x1000_0020, 0x4321, 1234);
    source.intc_stat = 0x0015;
    source.intc_mask = 0x0005;
    source.raised = 0x0002;

    let mut save_v1 = StateIo::save();
    save_v1.section(SECTION, 1, |io, _| {
        io.io(&mut source.at);
        io.io(&mut source.ram);
        io.io(&mut source.scratchpad);
        io.io(&mut source.intc_stat);
        io.io(&mut source.intc_mask);
        io.io(&mut source.raised);
        io.io(&mut source.dmac);
        io.io(&mut source.channels);
        io.io(&mut source.timers);
        io.io(&mut source.pal);
    });
    assert_eq!(save_v1.failed(), None);
    let v1_bytes = save_v1.into_bytes();

    let mut loaded = Bus::new(0, false);
    loaded.mch_ricm = 0x1234_5678;
    loaded.mch_drd = 0x9ABC_DEF0;
    loaded.rdram_init = [0x08C0, 0x08C1];
    loaded.rdram_devid = [0x0001, 0x0002];
    loaded.write8(0x1000_F180, b'Z', 0);
    assert_eq!(loaded.kputchar_output(), b"Z");

    let mut load_io = StateIo::load(v1_bytes);
    loaded.state_section(&mut load_io);
    assert_eq!(load_io.failed(), None);
    assert!(loaded.kputchar_output().is_empty());

    assert_eq!(loaded.at, source.at);
    assert!(loaded.ram == source.ram, "loaded v1 RAM differs from source");
    assert!(loaded.scratchpad == source.scratchpad, "loaded v1 scratchpad differs from source");
    assert_eq!(loaded.intc_stat, source.intc_stat);
    assert_eq!(loaded.intc_mask, source.intc_mask);
    assert_eq!(loaded.raised, source.raised);
    assert_eq!(loaded.dmac, source.dmac);
    assert_eq!(loaded.channels, source.channels);
    assert_eq!(loaded.timers, source.timers);
    assert_eq!(loaded.pal, source.pal);

    assert_eq!(loaded.mch_ricm, 0);
    assert_eq!(loaded.mch_drd, 0);
    assert_eq!(loaded.rdram_init, [0x1F; 2]);
    assert_eq!(loaded.rdram_devid, [0; 2]);
    assert!(loaded == source, "loaded v1 bus differs from source");

    // A v1 section with invalid RAM length must still be rejected on load.
    let mut bad_v1_src = Bus::default();
    let mut bad_v1_save = StateIo::save();
    bad_v1_save.section(SECTION, 1, |io, _| {
        io.io(&mut bad_v1_src.at);
        io.io(&mut bad_v1_src.ram);
        io.io(&mut bad_v1_src.scratchpad);
        io.io(&mut bad_v1_src.intc_stat);
        io.io(&mut bad_v1_src.intc_mask);
        io.io(&mut bad_v1_src.raised);
        io.io(&mut bad_v1_src.dmac);
        io.io(&mut bad_v1_src.channels);
        io.io(&mut bad_v1_src.timers);
        io.io(&mut bad_v1_src.pal);
    });
    let mut bad_v1_target = Bus::new(0, false);
    let mut bad_v1_load = StateIo::load(bad_v1_save.into_bytes());
    bad_v1_target.state_section(&mut bad_v1_load);
    assert!(bad_v1_load.failed().is_some());

    // Unsupported section versions (0 and > VERSION) fail cleanly.
    for bad_version in [0u32, VERSION + 1] {
        let mut bad_save = StateIo::save();
        bad_save.section(SECTION, bad_version, |io, _| io.io(&mut Bus::default()));
        let mut target = Bus::new(0, false);
        let mut bad_load = StateIo::load(bad_save.into_bytes());
        target.state_section(&mut bad_load);
        assert!(bad_load.failed().is_some());
    }
}

// ---------------------------------------------------------------------------
// Physical memory map: RAM, scratchpad, ROM, gaps, misc registers
// ---------------------------------------------------------------------------

#[test]
fn main_ram_supports_all_access_widths_and_power_on_fill() {
    let mut bus = Bus::new(0xCC, false);
    assert_eq!(bus.read8(0x0000_0000, 0).0, 0xCC);
    assert_eq!(bus.read32(0x01FF_FFFC, 0).0, 0xCCCC_CCCC);

    bus.write8(0x10, 0x12, 0);
    assert_eq!(bus.read8(0x10, 0).0, 0x12);

    bus.write16(0x20, 0x3456, 0);
    assert_eq!(bus.read16(0x20, 0).0, 0x3456);

    bus.write32(0x30, 0x789A_BCDE, 0);
    assert_eq!(bus.read32(0x30, 0).0, 0x789A_BCDE);

    bus.write64(0x40, 0x0123_4567_89AB_CDEF, 0);
    assert_eq!(bus.read64(0x40, 0).0, 0x0123_4567_89AB_CDEF);

    bus.write128(0x50, 0xFEDC_BA98_7654_3210_0011_2233_4455_6677, 0);
    assert_eq!(bus.read128(0x50, 0).0, 0xFEDC_BA98_7654_3210_0011_2233_4455_6677);
}

#[test]
fn bios_rom_is_readable_and_ignores_writes_and_gaps_return_zero() {
    let mut bus = Bus::new(0, false);
    bus.load_rom(&[0x78, 0x56, 0x34, 0x12]);
    assert_eq!(bus.read32(0x1FC0_0000, 0).0, 0x1234_5678);
    bus.write32(0x1FC0_0000, 0xDEAD_BEEF, 0);
    assert_eq!(bus.read32(0x1FC0_0000, 0).0, 0x1234_5678);

    // Physical gap past 32 MB main RAM returns 0 and ignores writes.
    bus.write32(0x0200_0000, 0x1234_5678, 0);
    assert_eq!(bus.read32(0x0200_0000, 0).0, 0);
    // Unmapped I/O gap at 10004000h returns 0.
    bus.write32(0x1000_4000, 0x1234_5678, 0);
    assert_eq!(bus.read32(0x1000_4000, 0).0, 0);
}

#[test]
fn kputchar_captures_bytes_without_allocating_and_mch_registers_return_zero() {
    let mut bus = Bus::new(0, false);
    for &b in b"PS2\n" {
        bus.write8(0x1000_F180, b, 0);
    }
    // Stray sub-word writes to 1000F181h..1000F183h do not append bytes.
    bus.write8(0x1000_F181, b'?', 0);
    bus.write8(0x1000_F182, b'?', 0);
    bus.write8(0x1000_F183, b'?', 0);
    assert_eq!(bus.kputchar_output(), b"PS2\n");
    bus.clear_kputchar();
    assert!(bus.kputchar_output().is_empty());

    // MCH_RICM (1000F430h) and MCH_DRD (1000F440h): Direct RDRAM daisy-chain
    // enumeration reports two 16 MB devices (32 MB total) on INIT (0x21) reads.
    bus.write32(0x1000_F440, 0x085F, 0);
    bus.write32(0x1000_F430, 0x8021_0060, 0); // Broadcast SWR INIT = 0x085F (SDEVID=0x1F, SRP=0)
    assert_eq!(bus.read32(0x1000_F430, 0).0, 0);
    bus.write32(0x1000_F430, 0xB021_F01F, 0); // SRD INIT from SDEV=0x1F -> chip 0
    assert_eq!(bus.read32(0x1000_F440, 0).0, 0x085F);
    bus.write32(0x1000_F440, 0x08C0, 0);
    bus.write32(0x1000_F430, 0x8021_005F, 0); // SWR INIT = 0x08C0 (SDEVID=0, SRP=1) to chip 0
    bus.write32(0x1000_F430, 0xB021_F01F, 0); // SRD INIT from SDEV=0x1F -> chip 1
    assert_eq!(bus.read32(0x1000_F440, 0).0, 0x085F);
    bus.write32(0x1000_F440, 0x08C0, 0);
    bus.write32(0x1000_F430, 0x8021_005F, 0); // SWR INIT = 0x08C0 to chip 1
    bus.write32(0x1000_F430, 0xB021_F01F, 0); // SRD INIT from SDEV=0x1F -> no more chips
    assert_eq!(bus.read32(0x1000_F440, 0).0, 0);
}

#[test]
fn kputchar_drains_and_streams_more_than_cap_without_changing_savestate_layout() {
    assert_eq!(KPUTCHAR_CAP, 4096);
    let mut bus = Bus::new(0, false);
    assert_eq!(bus.kputchar_len(), 0);

    // Stream 6000 bytes across multiple drains (> KPUTCHAR_CAP) with zero loss.
    let total = 6000usize;
    let mut expected = Vec::with_capacity(total);
    let mut drained = Vec::new();
    for i in 0..total {
        let byte = b'A' + (i % 26) as u8;
        expected.push(byte);
        bus.write8(0x1000_F180, byte, 0);
        if bus.kputchar_len() >= KPUTCHAR_CAP / 2 {
            let n = bus.drain_kputchar_into(&mut drained);
            assert_eq!(n, KPUTCHAR_CAP / 2);
            assert_eq!(bus.kputchar_len(), 0);
            assert!(bus.kputchar_output().is_empty());
        }
    }
    let tail = bus.drain_kputchar_into(&mut drained);
    assert_eq!(tail, total % (KPUTCHAR_CAP / 2));
    assert_eq!(bus.kputchar_len(), 0);
    assert_eq!(bus.drain_kputchar_into(&mut drained), 0);
    assert_eq!(drained, expected);

    // Draining leaves `kputchar_buf` clean and keeps the EBUS savestate layout pinned.
    assert_eq!(bus, Bus::new(0, false));
    let mut io = StateIo::probe();
    Bus::default().state_section(&mut io);
    let channel_shape = "4,4,4,4,4,4,4,1,1,1,8,1,1,1,1,";
    let expected_shape = format!(
        "EBUSv4{{8,seq(1,)seq(1,){}8,{}{}{}1,4,4,2,2,2,2,8,8,8,8,}}",
        "4,".repeat(3),
        "4,".repeat(8),
        channel_shape.repeat(10),
        "4,".repeat(16),
    );
    assert_eq!(io.shape(), expected_shape);
}

#[test]
fn ebus_v2_savestate_loads_with_immediate_int0_default() {
    let mut source = Bus::new(0x33, false);
    source.at = 500;
    source.intc_stat = 1 << (EeIrq::VblankStart as u32);
    source.intc_mask = 1 << (EeIrq::VblankStart as u32);
    source.mch_ricm = 0x0021_0040;
    source.mch_drd = 0x0000_08C0;
    source.rdram_init = [0x08C0, 0x08C1];
    source.rdram_devid = [0x0010, 0x0011];

    let mut save_v2 = StateIo::save();
    save_v2.section(SECTION, 2, |io, _| {
        io.io(&mut source.at);
        io.io(&mut source.ram);
        io.io(&mut source.scratchpad);
        io.io(&mut source.intc_stat);
        io.io(&mut source.intc_mask);
        io.io(&mut source.raised);
        io.io(&mut source.dmac);
        io.io(&mut source.channels);
        io.io(&mut source.timers);
        io.io(&mut source.pal);
        io.io(&mut source.mch_ricm);
        io.io(&mut source.mch_drd);
        io.io(&mut source.rdram_init);
        io.io(&mut source.rdram_devid);
    });
    assert_eq!(save_v2.failed(), None);

    let mut loaded = Bus::new(0, true);
    loaded.int0_assert_at = 9999;
    let mut load_io = StateIo::load(save_v2.into_bytes());
    loaded.state_section(&mut load_io);
    assert_eq!(load_io.failed(), None);
    assert_eq!(loaded.int0_assert_at, 0);
    assert!(loaded.int0_asserted());
    assert_eq!(loaded.mch_ricm, source.mch_ricm);
    assert_eq!(loaded.rdram_devid, source.rdram_devid);
    assert!(loaded == source);
}

// ---------------------------------------------------------------------------
// INTC registers: INTC_STAT (1000F000h) and INTC_MASK (1000F010h)
// ---------------------------------------------------------------------------

#[test]
fn intc_stat_latches_raised_lines_and_clears_on_write_one() {
    let mut bus = Bus::new(0, false);
    let mut lines = Lines::default();
    lines.raise_ee(EeIrq::Gs);
    lines.raise_ee(EeIrq::VblankStart);
    lines.raise_ee(EeIrq::Vu0Watchdog);
    bus.absorb_lines(&mut lines, 0);

    let expected = (1 << 0) | (1 << 2) | (1 << 14);
    assert_eq!(bus.read32(0x1000_F000, 0).0, expected);

    // Writing 0 leaves bits alone; writing 1 clears only the specified bit.
    bus.write32(0x1000_F000, 0, 0);
    assert_eq!(bus.read32(0x1000_F000, 0).0, expected);
    bus.write32(0x1000_F000, 1 << 2, 0);
    assert_eq!(bus.read32(0x1000_F000, 0).0, (1 << 0) | (1 << 14));

    // Sub-word write to byte 0 clears bit 0 without touching bit 14.
    bus.write8(0x1000_F000, 1, 0);
    assert_eq!(bus.read32(0x1000_F000, 0).0, 1 << 14);
}

#[test]
fn intc_mask_toggles_on_write_one_and_drives_int0() {
    let mut bus = Bus::new(0, false);
    bus.raise_irq(EeIrq::Timer2, 0);
    assert!(!bus.int0_asserted());

    // Toggle Timer2 mask on -> bits 15..31 masked off; INT0 propagates after
    // INT0_PROPAGATION_CYCLES (8 EE cycles = 4 bus cycles).
    bus.write32(0x1000_F010, 0xFFFF_0000 | (1 << (EeIrq::Timer2 as u32)), 0);
    assert_eq!(bus.read32(0x1000_F010, 0).0, 1 << (EeIrq::Timer2 as u32));
    assert!(!bus.int0_asserted());
    assert_eq!(bus.next_event(), intc::INT0_PROPAGATION_CYCLES);
    bus.catch_up(intc::INT0_PROPAGATION_CYCLES - 1);
    assert!(!bus.int0_asserted());
    bus.catch_up(intc::INT0_PROPAGATION_CYCLES);
    assert!(bus.int0_asserted());
    assert_eq!(bus.next_event(), NEVER);

    // Toggle Timer2 mask off again -> INT0 deasserted immediately.
    bus.write32(0x1000_F010, 1 << (EeIrq::Timer2 as u32), intc::INT0_PROPAGATION_CYCLES);
    assert_eq!(bus.read32(0x1000_F010, intc::INT0_PROPAGATION_CYCLES).0, 0);
    assert!(!bus.int0_asserted());
}

#[test]
fn int0_propagation_delay_matches_stepped_and_preserves_second_irq_deadline() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_0020, 10, 0);
    bus.write32(0x1000_0010, timer::MODE_ZRET | timer::MODE_CUE | timer::MODE_CMPE, 0);
    bus.write32(0x1000_F010, (1 << (EeIrq::Timer0 as u32)) | (1 << (EeIrq::VblankStart as u32)), 0);

    // Lazy vs single-cycle stepping must agree across both the timer match at 20
    // and the INT0 propagation edge at 28.
    assert!(lazy_matches_stepped(&bus, 0, 40));

    // A second unmasked IRQ arriving during the propagation window must not push
    // the INT0 deadline back.
    bus.catch_up(20);
    assert_eq!(bus.next_event(), 20 + intc::INT0_PROPAGATION_CYCLES);
    bus.raise_irq(EeIrq::VblankStart, 24);
    assert_eq!(bus.next_event(), 20 + intc::INT0_PROPAGATION_CYCLES);
    bus.catch_up(20 + intc::INT0_PROPAGATION_CYCLES);
    assert!(bus.int0_asserted());
}

// ---------------------------------------------------------------------------
// EE Timer registers: Tn_COUNT, Tn_MODE, Tn_COMP, Tn_HOLD (all 4 timers)
// ---------------------------------------------------------------------------

#[test]
fn timer_count_comp_mode_and_hold_registers_work_on_all_four_timers() {
    let mut bus = Bus::new(0, false);
    for n in 0u32..4 {
        let base = 0x1000_0000 + n * timer::TIMER_STRIDE;

        // Tn_COUNT is 16-bit RW.
        bus.write32(base + timer::COUNT_OFFSET, 0xABCD_1234, 0);
        assert_eq!(bus.read32(base + timer::COUNT_OFFSET, 0).0, 0x1234);

        // Tn_COMP is 16-bit RW.
        bus.write32(base + timer::COMP_OFFSET, 0xFFFF_5678, 0);
        assert_eq!(bus.read32(base + timer::COMP_OFFSET, 0).0, 0x5678);

        // Tn_MODE keeps bits 0..9 and masks upper unused bits.
        bus.write32(base + timer::MODE_OFFSET, 0xFFFF_F3FF, 0);
        assert_eq!(bus.read32(base + timer::MODE_OFFSET, 0).0, 0x03FF);
        bus.write32(base + timer::MODE_OFFSET, 0, 0);

        // Tn_HOLD exists on timers 0 and 1 only.
        bus.write32(base + timer::HOLD_OFFSET, 0x9999_4321, 0);
        let expected_hold = if n < 2 { 0x4321 } else { 0 };
        assert_eq!(bus.read32(base + timer::HOLD_OFFSET, 0).0, expected_hold);
    }
}

#[test]
fn timer_clocks_count_bus_bus16_bus256_and_hblank_in_ntsc_and_pal() {
    // NTSC: bus=2, /16=32, /256=512, HBLANK=18740 EE cycles.
    let mut ntsc = Bus::new(0, false);
    for n in 0u32..4 {
        let base = 0x1000_0000 + n * timer::TIMER_STRIDE;
        ntsc.write32(base + timer::MODE_OFFSET, timer::MODE_CUE | n, 0);
    }
    let at = timer::NTSC_EE_PER_LINE * 2; // 37_480 EE cycles
    assert_eq!(ntsc.read32(0x1000_0000, at).0, (at / 2) as u32 & 0xFFFF);
    assert_eq!(ntsc.read32(0x1000_0800, at).0, (at / 32) as u32 & 0xFFFF);
    assert_eq!(ntsc.read32(0x1000_1000, at).0, (at / 512) as u32 & 0xFFFF);
    assert_eq!(ntsc.read32(0x1000_1800, at).0, 2);

    // PAL HBLANK = 9436 * 2 = 18_872 EE cycles.
    let mut pal = Bus::new(0, true);
    pal.write32(0x1000_0010, timer::MODE_CUE | 3, 0);
    assert_eq!(pal.read32(0x1000_0000, timer::PAL_EE_PER_LINE * 3).0, 3);
}

#[test]
fn timer_compare_overflow_zret_and_edge_triggered_irq_work() {
    let mut bus = Bus::new(0, false);
    // Timer 0: COMP = 10, ZRET + CUE + CMPE.
    bus.write32(0x1000_0020, 10, 0);
    bus.write32(0x1000_0010, timer::MODE_ZRET | timer::MODE_CUE | timer::MODE_CMPE, 0);
    bus.write32(0x1000_F010, 1 << (EeIrq::Timer0 as u32), 0);

    // First match at 20 EE cycles (10 bus ticks): EQUF becomes 1, count resets to 0, IRQ fires.
    assert_eq!(bus.next_event(), 20);
    bus.catch_up(20);
    assert_eq!(bus.read32(0x1000_0000, 20).0, 0);
    assert_ne!(bus.read32(0x1000_0010, 20).0 & timer::MODE_EQUF, 0);
    assert!(!bus.int0_asserted());
    assert_eq!(bus.next_event(), 20 + intc::INT0_PROPAGATION_CYCLES);
    bus.catch_up(20 + intc::INT0_PROPAGATION_CYCLES);
    assert!(bus.int0_asserted());

    // Acknowledge INTC_STAT WITHOUT clearing EQUF: a second match at cycle 40
    // MUST NOT raise another IRQ (edge-triggered on 0->1 of EQUF).
    bus.write32(0x1000_F000, 1 << (EeIrq::Timer0 as u32), 28);
    assert!(!bus.int0_asserted());
    assert_eq!(bus.next_event(), NEVER);
    bus.catch_up(40);
    assert!(!bus.int0_asserted());

    // Clear EQUF via byte write to byte 1 of T0_MODE (preserving low config byte):
    // next match at cycle 60 raises IRQ again and asserts INT0 at cycle 68.
    bus.write8(0x1000_0011, (timer::MODE_EQUF >> 8) as u8 | (timer::MODE_CMPE >> 8) as u8, 40);
    assert_eq!(bus.read32(0x1000_0010, 40).0 & timer::MODE_EQUF, 0);
    assert_eq!(bus.next_event(), 60);
    bus.catch_up(60);
    assert!(!bus.int0_asserted());
    bus.catch_up(60 + intc::INT0_PROPAGATION_CYCLES);
    assert!(bus.int0_asserted());

    // Timer 1: overflow FFFFh -> 0000h sets OVFF and raises Timer1 IRQ.
    bus.write32(0x1000_0800, 0xFFFE, 68);
    bus.write32(0x1000_0810, timer::MODE_CUE | timer::MODE_OVFE, 68);
    assert_eq!(bus.next_event(), 72);
    bus.catch_up(72);
    assert_eq!(bus.read32(0x1000_0800, 72).0, 0);
    assert_ne!(bus.read32(0x1000_0810, 72).0 & timer::MODE_OVFF, 0);
    assert_ne!(bus.read32(0x1000_F000, 72).0 & (1 << (EeIrq::Timer1 as u32)), 0);
}

#[test]
fn sbus_interrupt_latches_t0_and_t1_hold_only() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_0010, timer::MODE_CUE, 0);
    bus.write32(0x1000_0810, timer::MODE_CUE | 1, 0); // /16
    bus.write32(0x1000_1010, timer::MODE_CUE, 0);

    // At cycle 64: T0 == 32, T1 == 2, T2 == 32.
    bus.raise_irq(EeIrq::Sbus, 64);
    assert_eq!(bus.read32(0x1000_0030, 64).0, 32);
    assert_eq!(bus.read32(0x1000_0830, 64).0, 2);
    // Timer 2 has no HOLD register.
    assert_eq!(bus.read32(0x1000_1030, 64).0, 0);
}

// ---------------------------------------------------------------------------
// DMAC registers: every channel register and every global register
// ---------------------------------------------------------------------------

#[test]
fn every_dmac_channel_register_respects_its_mask_and_channel_availability() {
    let mut bus = Bus::new(0, false);
    for ch in EeChannel::ALL {
        let base = ch.base();

        // CHCR: masks unused bits 1 and 9..15; leave STR=0 so no transfer starts.
        bus.write32(base + dmac::CHCR_OFFSET, 0xFFFF_FEFF, 0);
        assert_eq!(bus.read32(base + dmac::CHCR_OFFSET, 0).0, 0xFFFF_00FD);

        // MADR & TADR: lower 4 bits cleared; bit 31 cleared on SPR channels, preserved elsewhere.
        bus.write32(base + dmac::MADR_OFFSET, 0x8000_123F, 0);
        let expected_madr = if dmac::has_sadr(ch) { 0x0000_1230 } else { 0x8000_1230 };
        assert_eq!(bus.read32(base + dmac::MADR_OFFSET, 0).0, expected_madr);
        bus.write32(base + dmac::TADR_OFFSET, 0x8000_456F, 0);
        assert_eq!(bus.read32(base + dmac::TADR_OFFSET, 0).0, 0x8000_4560);

        // QWC: 16-bit quadword count.
        bus.write32(base + dmac::QWC_OFFSET, 0xDEAD_BEEF, 0);
        assert_eq!(bus.read32(base + dmac::QWC_OFFSET, 0).0, 0xBEEF);

        // ASR0 & ASR1: VIF0, VIF1, GIF only.
        bus.write32(base + dmac::ASR0_OFFSET, 0x8000_AAA7, 0);
        bus.write32(base + dmac::ASR1_OFFSET, 0x8000_BBB9, 0);
        if dmac::has_asr(ch) {
            assert_eq!(bus.read32(base + dmac::ASR0_OFFSET, 0).0, 0x8000_AAA0);
            assert_eq!(bus.read32(base + dmac::ASR1_OFFSET, 0).0, 0x8000_BBB0);
        } else {
            assert_eq!(bus.read32(base + dmac::ASR0_OFFSET, 0).0, 0);
            assert_eq!(bus.read32(base + dmac::ASR1_OFFSET, 0).0, 0);
        }

        // SADR: SPR_FROM and SPR_TO only (bits 4..13).
        bus.write32(base + dmac::SADR_OFFSET, 0xFFFF_FFFF, 0);
        if dmac::has_sadr(ch) {
            assert_eq!(bus.read32(base + dmac::SADR_OFFSET, 0).0, 0x0000_3FF0);
        } else {
            assert_eq!(bus.read32(base + dmac::SADR_OFFSET, 0).0, 0);
        }
    }
}

#[test]
fn d_ctrl_d_sqwc_d_rbsr_d_rbor_d_stadr_and_d_enable_work_as_documented() {
    let mut bus = Bus::new(0, false);

    // D_ENABLER starts at 0x1201 (SCPH-39001 boot value) and is read-only.
    assert_eq!(bus.read32(0x1000_F520, 0).0, dmac::D_ENABLER_BOOT);
    bus.write32(0x1000_F520, 0xFFFF_FFFF, 0);
    assert_eq!(bus.read32(0x1000_F520, 0).0, dmac::D_ENABLER_BOOT);

    // D_ENABLEW writes all 32 bits; bit 16 disables DMAC even with D_CTRL.DMAE set.
    bus.write32(0x1000_E000, 0xFFFF_FFFF, 0);
    assert_eq!(bus.read32(0x1000_E000, 0).0, 0x0000_07FF);
    assert!(bus.dmac.enabled());
    bus.write32(0x1000_F590, dmac::D_ENABLE_DISABLED | 0x1234, 0);
    assert_eq!(bus.read32(0x1000_F520, 0).0, dmac::D_ENABLE_DISABLED | 0x1234);
    assert!(!bus.dmac.enabled());

    // D_SQWC keeps bits 0..7 and 16..23.
    bus.write32(0x1000_E030, 0xFFFF_FFFF, 0);
    assert_eq!(bus.read32(0x1000_E030, 0).0, 0x00FF_00FF);

    // D_RBSR and D_RBOR keep bits 4..30.
    bus.write32(0x1000_E040, 0xFFFF_FFFF, 0);
    assert_eq!(bus.read32(0x1000_E040, 0).0, 0x7FFF_FFF0);
    bus.write32(0x1000_E050, 0xFFFF_FFFF, 0);
    assert_eq!(bus.read32(0x1000_E050, 0).0, 0x7FFF_FFF0);

    // D_STADR is 32-bit RW.
    bus.write32(0x1000_E060, 0x1234_5678, 0);
    assert_eq!(bus.read32(0x1000_E060, 0).0, 0x1234_5678);
}

#[test]
fn d_stat_and_d_pcr_drive_int1_buserr_and_cpcond0() {
    let mut bus = Bus::new(0, false);

    // D_STAT status bits are W1C, mask bits are W1T.
    bus.dmac.stat = (1 << 0) | (1 << 2);
    assert!(!bus.int1_asserted());

    // Toggle channel 2 mask bit (bit 18) via 16-bit write to high halfword:
    // low halfword status bits must NOT be cleared!
    bus.write16(0x1000_E012, 1 << 2, 0);
    assert_eq!(bus.read32(0x1000_E010, 0).0, (1 << 18) | (1 << 2) | (1 << 0));
    assert!(bus.int1_asserted());

    // Clear channel 2 status via 16-bit write to low halfword: mask bit stays set!
    bus.write16(0x1000_E010, 1 << 2, 0);
    assert_eq!(bus.read32(0x1000_E010, 0).0, (1 << 18) | (1 << 0));
    assert!(!bus.int1_asserted());

    // BUSERR (bit 15) is unmaskable and asserts INT1 even with all masks 0.
    bus.write16(0x1000_E012, 1 << 2, 0); // mask off
    bus.dmac.stat |= dmac::D_STAT_BEIS;
    assert!(bus.int1_asserted());
    bus.write32(0x1000_E010, dmac::D_STAT_BEIS, 0);
    assert!(!bus.int1_asserted());

    // D_PCR drives CPCOND0: (~D_PCR[9:0] | D_STAT[9:0]) & 0x3FF == 0x3FF.
    bus.write32(0x1000_E020, (1 << 0) | (1 << 2), 0);
    assert!(!bus.cpcond0()); // ch2 stat is 0
    bus.dmac.stat |= 1 << 2;
    assert!(bus.cpcond0()); // both ch0 and ch2 stat are 1
    // Priority control enable (bit 31) gates channels without bit (16 + ch) set.
    bus.write32(0x1000_E020, dmac::D_PCR_PCE | (1 << 16), 0);
    assert!(bus.dmac.channel_permitted(EeChannel::Vif0));
    assert!(!bus.dmac.channel_permitted(EeChannel::Gif));
}

// ---------------------------------------------------------------------------
// DMAC transfer modes: normal, interleave, source chain, dest chain, MFIFO
// ---------------------------------------------------------------------------

#[test]
fn spr_to_and_spr_from_move_quadwords_in_normal_and_interleave_modes() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // Fill 4 quadwords in RAM at 0x100..0x140.
    for i in 0u128..4 {
        bus.write128(0x100 + (i as u32) * 16, 0x1000 + i, 0);
    }

    // Normal mode SPR_TO (ch 9): 4 quadwords RAM 0x100 -> scratchpad 0x20.
    let spr_to = EeChannel::SprTo.base();
    bus.write32(spr_to + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(spr_to + dmac::SADR_OFFSET, 0x20, 0);
    bus.write32(spr_to + dmac::QWC_OFFSET, 4, 0);
    bus.write32(spr_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    assert_eq!(bus.next_event(), 8);
    bus.catch_up(8);

    assert_eq!(bus.read32(spr_to + dmac::QWC_OFFSET, 8).0, 0);
    assert_eq!(bus.read32(spr_to + dmac::CHCR_OFFSET, 8).0 & dmac::CHCR_STR, 0);
    assert_ne!(bus.read32(0x1000_E010, 8).0 & (1 << 9), 0);
    for i in 0usize..4 {
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&bus.scratchpad(8)[0x20 + i * 16..0x30 + i * 16]);
        assert_eq!(Qword::from_le_bytes(bytes), 0x1000 + i as u128);
    }

    // Interleave mode SPR_FROM (ch 8): TQWC=2, SQWC=1 -> transfer 2 qwords, skip 1, transfer 2.
    bus.write32(0x1000_E030, (2 << 16) | 1, 8);
    let spr_from = EeChannel::SprFrom.base();
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x200, 8);
    bus.write32(spr_from + dmac::SADR_OFFSET, 0x20, 8);
    bus.write32(spr_from + dmac::QWC_OFFSET, 4, 8);
    bus.write32(spr_from + dmac::CHCR_OFFSET, (2 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 8);
    bus.catch_up(16);

    assert_eq!(bus.read128(0x200, 16).0, 0x1000);
    assert_eq!(bus.read128(0x210, 16).0, 0x1001);
    assert_eq!(bus.read128(0x220, 16).0, 0); // skipped by SQWC=1
    assert_eq!(bus.read128(0x230, 16).0, 0x1002);
    assert_eq!(bus.read128(0x240, 16).0, 0x1003);
}

#[test]
fn a_timer_that_was_read_ahead_of_the_bus_counts_the_same_after_a_load() {
    let mut original = Bus::new(0, false);
    original.write32(0x1000_1810, timer::MODE_CUE, 0);
    assert_eq!(original.fast_read_timer_count(3, 1_000).map(|(count, _)| count), Some(500));
    assert!(original.at < 1_000);

    let mut save = StateIo::save();
    original.state_section(&mut save);
    let mut loaded = Bus::default();
    let mut load = StateIo::load(save.into_bytes());
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);

    for bus in [&mut original, &mut loaded] {
        assert_eq!(bus.fast_read_timer_count(3, 1_100).map(|(count, _)| count), Some(550));
    }
}

#[test]
fn a_scratchpad_access_catches_up_only_dma_that_uses_the_scratchpad() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    let gif = EeChannel::Gif.base();
    bus.write32(gif + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 64, 0);
    bus.write32(gif + dmac::CHCR_OFFSET, dmac::CHCR_DIR | dmac::CHCR_STR, 0);
    bus.scratchpad(8);
    assert_eq!(bus.at, 0);

    let spr_to = EeChannel::SprTo.base();
    bus.write32(spr_to + dmac::MADR_OFFSET, 0x100, 8);
    bus.write32(spr_to + dmac::QWC_OFFSET, 64, 8);
    bus.write32(spr_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 8);
    bus.scratchpad(16);
    assert_eq!(bus.at, 16);
}

/// A linear congruential generator: the same numbers in every run.
struct Numbers(u64);

impl Numbers {
    fn below(&mut self, limit: u32) -> u32 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(limit)) as u32
    }
}

#[test]
fn scratchpad_dma_that_waits_does_the_same_as_dma_that_is_caught_up() {
    let mut waited = 0;
    for seed in 0..400 {
        let mut n = Numbers(seed);
        let mut buses = [Bus::new(0, false), Bus::new(0, false)];
        // Three chains of source tags with data behind them: `cnt`, `cnt`, `end`.
        let mut tag_at = 0x8000;
        for id in [1u32, 1, 7] {
            let qwc = n.below(24);
            for bus in &mut buses {
                bus.write32(tag_at, (id << 28) | qwc, 0);
            }
            tag_at += 16 + qwc * 16;
        }
        let ram_seed = n.below(255);
        for bus in &mut buses {
            for at in (0x8000..0xC000).filter(|at| at % 16 >= 4) {
                bus.ram[at] = (at as u32 * 31 + ram_seed) as u8;
            }
            for (at, byte) in bus.scratchpad.iter_mut().enumerate() {
                *byte = (at as u32 * 7 + ram_seed) as u8;
            }
        }
        let timer_irq = n.below(3) == 0;
        let compare = 100 + n.below(200);
        let registers = [
            (EeChannel::SprFrom, 0x10_0000 + n.below(64) * 16),
            (EeChannel::SprTo, 0x8000 + n.below(64) * 16),
        ];
        let which = 1 + n.below(3);
        let mode = [0u32, 1, 2][n.below(3) as usize];
        let (sadr, qwc) = (n.below(1024) * 16, 1 + n.below(120));
        for bus in &mut buses {
            bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
            bus.write32(0x1000_E000 + dmac::D_SQWC_OFFSET, (3 << 16) | 2, 0); //: 3 quadwords, then 2 left out
            bus.write32(0x1000_E010, 0x0300_0000, 0); // D_STAT: both channels raise INT1
            if timer_irq {
                bus.write32(0x1000_F010, 1 << 9, 0);
                bus.write32(0x1000_0020, compare, 0);
                bus.write32(0x1000_0010, 0x180, 0);
            }
            for (i, (ch, madr)) in registers.into_iter().enumerate() {
                if which & (1 << i) == 0 {
                    continue;
                }
                let chain = mode == 1 && ch == EeChannel::SprTo;
                let base = ch.base();
                bus.write32(base + dmac::MADR_OFFSET, madr, 0);
                bus.write32(base + dmac::SADR_OFFSET, sadr, 0);
                bus.write32(base + dmac::TADR_OFFSET, 0x8000, 0);
                bus.write32(base + dmac::QWC_OFFSET, if chain { 0 } else { qwc }, 0);
                let mode = if chain { 1 } else { mode & 2 };
                bus.write32(base + dmac::CHCR_OFFSET, (mode << 2) | dmac::CHCR_STR, 0);
            }
        }
        let mut now = 0;
        for _ in 0..60 {
            now += u64::from(1 + n.below(9));
            // Near the copy more often than not.
            let reach = if n.below(4) == 0 { 1024 } else { 130 };
            let offset = (sadr + n.below(reach) * 16) % 0x4000;
            let at = offset as usize;
            let value = (n.below(3) == 0).then(|| n.below(256) as u8);
            let mut seen = [(0, false, false); 2];
            for (i, (bus, seen)) in buses.iter_mut().zip(&mut seen).enumerate() {
                let waits = i == 1 && bus.any_spr_dma_runnable() && {
                    let waits = bus.scratchpad_dma_can_wait(offset, now);
                    waited += u32::from(waits);
                    waits
                };
                let bytes = if waits { bus.scratchpad_as_is() } else { bus.scratchpad(now) };
                let old = bytes[at];
                if let Some(value) = value {
                    bytes[at] = value;
                }
                *seen = (old, bus.int0_asserted(), bus.int1_asserted());
            }
            assert_eq!(seen[0], seen[1], "seed {seed}, {offset:#x} at {now}");
        }
        for bus in &mut buses {
            bus.catch_up(now + 2_000);
        }
        assert!(buses[0] == buses[1], "seed {seed}");
    }
    // Most accesses while DMA runs do not have to catch it up.
    assert!(waited > 5_000, "{waited}");
}

#[test]
fn spr_channels_clear_madr_bit_31_on_write_and_advance_in_normal_mode() {
    // Source: `ps2autotests` (`97469ff`) `tests/dma/spr/normal.elf`.
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    bus.write128(0x100, 0xDEAD_BEEF_CAFE_BABEu128, 0);

    // Writing MADR with bit 31 set on SPR_TO clears bit 31 immediately on write.
    let spr_to = EeChannel::SprTo.base();
    bus.write32(spr_to + dmac::MADR_OFFSET, 0x8000_0100, 0);
    assert_eq!(bus.read32(spr_to + dmac::MADR_OFFSET, 0).0, 0x0000_0100);
    bus.write32(spr_to + dmac::SADR_OFFSET, 0x0000_0040, 0);
    bus.write32(spr_to + dmac::QWC_OFFSET, 1, 0);
    bus.write32(spr_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    bus.catch_up(4);
    assert_eq!(bus.read32(spr_to + dmac::MADR_OFFSET, 4).0, 0x0000_0110);

    // Same for SPR_FROM: bit 31 cleared immediately on write, and data reaches RAM 0x200.
    let spr_from = EeChannel::SprFrom.base();
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x8000_0200, 4);
    assert_eq!(bus.read32(spr_from + dmac::MADR_OFFSET, 4).0, 0x0000_0200);
    bus.write32(spr_from + dmac::SADR_OFFSET, 0x0000_0040, 4);
    bus.write32(spr_from + dmac::QWC_OFFSET, 1, 4);
    bus.write32(spr_from + dmac::CHCR_OFFSET, dmac::CHCR_STR, 4);
    bus.catch_up(8);
    assert_eq!(bus.read32(spr_from + dmac::MADR_OFFSET, 8).0, 0x0000_0210);
    assert_eq!(bus.read128(0x200, 8).0, 0xDEAD_BEEF_CAFE_BABEu128);
}

#[test]
fn source_chain_executes_all_tag_ids_call_ret_stack_pce_tte_and_irq_tie() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // Chain starting at 0x1000 (GIF channel 2, supports ASR0/ASR1):
    // 0x1000: cnt  (id=1), qwc=1, pce=3 (enable PCE), upper=0xCAFE -> data at 0x1010
    // 0x1020: next (id=2), qwc=1 -> data at 0x1030, jump to 0x1100
    // 0x1100: ref  (id=3), qwc=1, addr=0x2000 -> data at 0x2000
    // 0x1110: call (id=5), qwc=0, addr=0x1200 -> pushes 0x1120 to ASR0, jumps to 0x1200
    // 0x1200: call (id=5), qwc=0, addr=0x1300 -> pushes 0x1210 to ASR1, jumps to 0x1300
    // 0x1300: ret  (id=6), qwc=1 -> data at 0x1310, pops ASR1 (0x1210)
    // 0x1210: ret  (id=6), qwc=0 -> pops ASR0 (0x1120)
    // 0x1120: refe (id=0), qwc=1, addr=0x2010 -> data at 0x2010, ends!
    bus.write128(0x1000, make_tag(1, 3, 1, false, 0, 0xCAFE), 0);
    bus.write128(0x1010, 0xD001, 0);
    bus.write128(0x1020, make_tag(1, 0, 2, false, 0x1100, 0xBEEF), 0);
    bus.write128(0x1030, 0xD002, 0);
    bus.write128(0x1100, make_tag(1, 0, 3, false, 0x2000, 0), 0);
    bus.write128(0x2000, 0xD003, 0);
    bus.write128(0x1110, make_tag(0, 0, 5, false, 0x1200, 0), 0);
    bus.write128(0x1200, make_tag(0, 0, 5, false, 0x1300, 0), 0);
    bus.write128(0x1300, make_tag(1, 0, 6, false, 0, 0), 0);
    bus.write128(0x1310, 0xD004, 0);
    bus.write128(0x1210, make_tag(0, 0, 6, false, 0, 0), 0);
    bus.write128(0x1120, make_tag(1, 2, 0, false, 0x2010, 0), 0);
    bus.write128(0x2010, 0xD005, 0);

    // Permit GIF channel when PCE gets turned on by the first tag.
    bus.write32(0x1000_E020, 1 << (16 + EeChannel::Gif as u32), 0);

    let gif = EeChannel::Gif.base();
    bus.write32(gif + dmac::TADR_OFFSET, 0x1000, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 0);
    bus.write32(
        gif + dmac::CHCR_OFFSET,
        (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TTE | dmac::CHCR_STR,
        0,
    );

    let mut peer = MockPeer::sink(EeChannel::Gif);
    bus.catch_up_with_peers(200, &mut peer);

    assert_eq!(bus.read32(gif + dmac::CHCR_OFFSET, 200).0 & dmac::CHCR_STR, 0);
    assert_eq!(peer.end_count, 1);
    // Final tag had pce=2 (disable PCE), so D_PCR.31 is cleared again.
    assert_eq!(bus.read32(0x1000_E020, 200).0 & dmac::D_PCR_PCE, 0);
    // Every tag delivered its upper 64 bits via DmaPeer::transfer_tag_upper,
    // without injecting zero-extended quadwords into transfer_qwords.
    assert_eq!(peer.tte_log, vec![0xCAFE, 0xBEEF, 0, 0, 0, 0, 0, 0]);
    assert_eq!(peer.tx_log, vec![0xD001, 0xD002, 0xD003, 0xD004, 0xD005]);

    // Now test IRQ + TIE stopping on a `cnt` tag, and DMA resuming with QWC > 0.
    bus.write128(0x3000, make_tag(1, 0, 1, true, 0, 0), 200);
    bus.write128(0x3010, 0xAAAA, 200);
    bus.write32(gif + dmac::TADR_OFFSET, 0x3000, 200);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 200);
    bus.write32(
        gif + dmac::CHCR_OFFSET,
        (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TIE | dmac::CHCR_STR,
        200,
    );
    peer.tx_log.clear();
    bus.catch_up_with_peers(240, &mut peer);
    assert_eq!(peer.tx_log, vec![0xAAAA]);
    assert_eq!(peer.end_count, 2);

    // DMA Resuming: start source chain with QWC=1 and CHCR.TAG=END (id=7) ->
    // transfers 1 quadword from MADR and stops without reading TADR.
    bus.write128(0x3100, 0xBBBB, 240);
    bus.write32(gif + dmac::MADR_OFFSET, 0x3100, 240);
    bus.write32(gif + dmac::QWC_OFFSET, 1, 240);
    bus.write32(
        gif + dmac::CHCR_OFFSET,
        (7 << 28) | (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR,
        240,
    );
    peer.tx_log.clear();
    bus.catch_up_with_peers(260, &mut peer);
    assert_eq!(peer.tx_log, vec![0xBBBB]);
    assert_eq!(peer.end_count, 3);
}

#[test]
fn dest_chain_reads_tags_from_peer_and_writes_payloads_to_memory() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // SIF0 (ch 5) dest chain: cnt tag (id=0, qwc=2, addr=0x400) + end tag (id=7, qwc=1).
    let stream = vec![
        make_tag(2, 0, 0, false, 0x400, 0),
        0x1111,
        0x2222,
        make_tag(1, 0, 7, false, 0x500, 0),
        0x3333,
    ];
    let mut peer = MockPeer::source(EeChannel::Sif0, stream);

    let sif0 = EeChannel::Sif0.base();
    bus.write32(sif0 + dmac::QWC_OFFSET, 0, 0);
    bus.write32(sif0 + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);
    bus.catch_up_with_peers(40, &mut peer);

    assert_eq!(bus.read128(0x400, 40).0, 0x1111);
    assert_eq!(bus.read128(0x410, 40).0, 0x2222);
    assert_eq!(bus.read128(0x500, 40).0, 0x3333);
    assert_eq!(peer.end_count, 1);
    assert_ne!(bus.read32(0x1000_E010, 40).0 & (1 << 5), 0);
}

#[test]
fn mfifo_wraps_in_ring_buffer_stalls_on_empty_and_resumes_when_spr_from_advances() {
    let mut bus = Bus::new(0, false);
    // MFIFO ring: base D_RBOR = 0x10000, size mask D_RBSR = 0x30 (4 quadwords = 64 bytes).
    bus.write32(0x1000_E050, 0x10000, 0);
    bus.write32(0x1000_E040, 0x30, 0);
    // D_CTRL: DMAE=1, MFD=3 (GIF drain).
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE | (3 << dmac::D_CTRL_MFD_SHIFT), 0);

    // Start both SPR_FROM.MADR and GIF.TADR at 0x10000 -> GIF stalls and sets MEIS.
    let spr_from = EeChannel::SprFrom.base();
    let gif = EeChannel::Gif.base();
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x10000, 0);
    bus.write32(gif + dmac::TADR_OFFSET, 0x10000, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 0);
    bus.write32(gif + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);

    let mut peer = MockPeer::sink(EeChannel::Gif);
    bus.catch_up_with_peers(10, &mut peer);
    assert_ne!(bus.read32(0x1000_E010, 10).0 & dmac::D_STAT_MEIS, 0);
    assert!(bus.channels[EeChannel::Gif as usize].mfifo_stalled);
    assert!(peer.tx_log.is_empty());

    // Clear MEIS and push a 2-qword packet (end tag + 1 payload) from scratchpad via SPR_FROM.
    bus.write32(0x1000_E010, dmac::D_STAT_MEIS, 10);
    let end_tag = make_tag(1, 0, 7, false, 0, 0);
    bus.scratchpad(10)[0..16].copy_from_slice(&end_tag.to_le_bytes());
    bus.scratchpad(10)[16..32].copy_from_slice(&0xFACE_B00Cu128.to_le_bytes());
    bus.write32(spr_from + dmac::SADR_OFFSET, 0, 10);
    bus.write32(spr_from + dmac::QWC_OFFSET, 2, 10);
    bus.write32(spr_from + dmac::CHCR_OFFSET, dmac::CHCR_STR, 10);

    bus.catch_up_with_peers(40, &mut peer);
    assert_eq!(peer.tx_log, vec![0xFACE_B00C]);
    assert_eq!(peer.end_count, 1);
}

#[test]
fn dma_peer_backpressure_stalls_channel_until_woken_by_poll_dma_peers() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    bus.write128(0x100, 0xAA, 0);
    bus.write128(0x110, 0xBB, 0);

    let vif0 = EeChannel::Vif0.base();
    bus.write32(vif0 + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(vif0 + dmac::QWC_OFFSET, 2, 0);
    bus.write32(vif0 + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);

    let mut peer = MockPeer::sink(EeChannel::Vif0);
    peer.dreq_ready = false;

    bus.catch_up_with_peers(10, &mut peer);
    assert!(peer.tx_log.is_empty());
    assert_eq!(bus.next_event(), NEVER); // stalled on dreq, not spinning

    // Peer raises dreq: poll_dma_peers wakes the channel and transfer completes.
    peer.dreq_ready = true;
    assert!(bus.poll_dma_peers(10, &mut peer));
    assert_ne!(bus.next_event(), NEVER);
    bus.catch_up_with_peers(20, &mut peer);
    assert_eq!(peer.tx_log, vec![0xAA, 0xBB]);
    assert_eq!(peer.end_count, 1);
}

// ---------------------------------------------------------------------------
// lazy_matches_stepped: timers and DMAC (mandatory gate)
// ---------------------------------------------------------------------------

#[test]
fn timers_lazy_matches_stepped_across_clocks_modes_and_gates() {
    // 1. All 4 clock sources, ZRET, compare and overflow in NTSC.
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_0020, 17, 0);
    bus.write32(0x1000_0010, timer::MODE_ZRET | timer::MODE_CUE | timer::MODE_CMPE, 0);
    bus.write32(0x1000_0800, 0xFFF0, 0);
    bus.write32(0x1000_0810, timer::MODE_CUE | timer::MODE_OVFE | 1, 0); // /16
    bus.write32(0x1000_1020, 3, 0);
    bus.write32(0x1000_1010, timer::MODE_CUE | timer::MODE_CMPE | 2, 0); // /256
    bus.write32(0x1000_1820, 1, 0);
    bus.write32(0x1000_1810, timer::MODE_CUE | timer::MODE_CMPE | 3, 0); // HBLANK
    assert!(lazy_matches_stepped(&bus, 0, timer::NTSC_EE_PER_LINE + 500));

    // 2. Simultaneous overflow + compare when COMP == 0.
    let mut zero_cmp = Bus::new(0, false);
    zero_cmp.write32(0x1000_0000, 0xFFF8, 0);
    zero_cmp.write32(0x1000_0020, 0, 0);
    zero_cmp.write32(
        0x1000_0010,
        timer::MODE_ZRET | timer::MODE_CUE | timer::MODE_CMPE | timer::MODE_OVFE,
        0,
    );
    assert!(lazy_matches_stepped(&zero_cmp, 0, 64));

    // 3. Gated timers across all 4 gate modes (GATM = 0..=3) around an HBLANK boundary.
    for gatm in 0u32..4 {
        let mut gated = Bus::new(0, false);
        gated.at = timer::NTSC_EE_PER_LINE - 20;
        gated.write32(0x1000_0020, 12, gated.at);
        gated.write32(
            0x1000_0010,
            timer::MODE_GATE
                | (gatm << timer::MODE_GATM_SHIFT)
                | timer::MODE_CUE
                | timer::MODE_CMPE,
            gated.at,
        );
        assert!(
            lazy_matches_stepped(&gated, gated.at, timer::NTSC_EE_PER_LINE + 40),
            "HBLANK gate mode {gatm} diverged"
        );
    }

    // 4. VBLANK gated timer in PAL across the active->VBLANK transition.
    let (vblank_start, frame_len) = Timer::vblank_window(true);
    let mut vgated = Bus::new(0, true);
    vgated.at = vblank_start - 30;
    vgated.write32(0x1000_0020, 20, vgated.at);
    vgated.write32(
        0x1000_0010,
        timer::MODE_GATE | timer::MODE_GATS | timer::MODE_CUE | timer::MODE_CMPE,
        vgated.at,
    );
    assert!(lazy_matches_stepped(&vgated, vgated.at, vblank_start + 30));
    assert!(vblank_start < frame_len);
}

#[test]
fn dmac_spr_channels_lazy_matches_stepped_in_normal_and_interleave_modes() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    for i in 0u128..8 {
        bus.write128(0x100 + (i as u32) * 16, 0x5000 + i, 0);
    }
    // Start SPR_TO (ch 9, normal) and SPR_FROM (ch 8, interleave) concurrently.
    bus.write32(0x1000_E030, (2 << 16) | 1, 0);
    let spr_to = EeChannel::SprTo.base();
    bus.write32(spr_to + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(spr_to + dmac::SADR_OFFSET, 0, 0);
    bus.write32(spr_to + dmac::QWC_OFFSET, 6, 0);
    bus.write32(spr_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);

    let spr_from = EeChannel::SprFrom.base();
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x300, 0);
    bus.write32(spr_from + dmac::SADR_OFFSET, 0x40, 0);
    bus.write32(spr_from + dmac::QWC_OFFSET, 4, 0);
    bus.write32(spr_from + dmac::CHCR_OFFSET, (2 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);

    assert!(lazy_matches_stepped(&bus, 0, 64));
}

/// A bus on which VIF1 sends `vif1_qwc` quadwords to a peer that never pauses, and
/// `SPR_FROM` moves `spr_qwc` quadwords from the scratchpad to RAM at `0x300`.
fn vif1_list_beside_spr_from(vif1_qwc: u32, spr_qwc: u32) -> BusWithPeer {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    for i in 0..spr_qwc {
        let at = i as usize * 16;
        bus.scratchpad(0)[at..at + 16].copy_from_slice(&(0x7700 + u128::from(i)).to_le_bytes());
    }
    let vif1 = EeChannel::Vif1.base();
    bus.write32(vif1 + dmac::MADR_OFFSET, 0x1_0000, 0);
    bus.write32(vif1 + dmac::QWC_OFFSET, vif1_qwc, 0);
    bus.write32(vif1 + dmac::CHCR_OFFSET, dmac::CHCR_DIR | dmac::CHCR_STR, 0);
    let spr_from = EeChannel::SprFrom.base();
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x300, 0);
    bus.write32(spr_from + dmac::SADR_OFFSET, 0, 0);
    bus.write32(spr_from + dmac::QWC_OFFSET, spr_qwc, 0);
    bus.write32(spr_from + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    BusWithPeer { bus, peer: MockPeer::sink(EeChannel::Vif1) }
}

#[test]
fn a_long_vif1_list_does_not_hold_up_a_scratchpad_transfer() {
    let mut both = vif1_list_beside_spr_from(4096, 16);
    // The 16 bus cycles that it takes alone, one turn of VIF1, and the end.
    both.catch_up(2 * (16 + 32 + 2));
    assert!(!both.bus.channels[EeChannel::SprFrom as usize].active());
    assert_eq!(both.bus.read128(0x300 + 15 * 16, 0).0, 0x770F);
    assert!(both.bus.channels[EeChannel::Vif1 as usize].active());
    // VIF1 has the bus to itself again, and no cycle is lost.
    both.catch_up(2 * (4096 + 16 + 2));
    assert!(!both.bus.channels[EeChannel::Vif1 as usize].active());
    assert_eq!(both.peer.tx_log.len(), 4096);
}

#[test]
fn sharing_the_bus_does_not_depend_on_how_time_is_cut() {
    for (vif1_qwc, spr_qwc) in [(100, 20), (5, 33)] {
        let run = |step: Cycle| {
            let mut both = vif1_list_beside_spr_from(vif1_qwc, spr_qwc);
            let mut now = 0;
            while now < 400 {
                // A step of 0 stands for the bus's own next event.
                let next = if step == 0 { both.next_event() } else { now + step };
                now = next.clamp(now + 1, 400);
                both.catch_up(now);
            }
            // How the quadwords were grouped into calls is free to differ.
            both.peer.tx_cycles.clear();
            both
        };
        let stepped = run(1);
        assert!(!stepped.bus.channels.iter().any(dmac::Channel::active));
        for step in [0, 2, 7, 18, 64, 400] {
            assert!(run(step) == stepped, "steps of {step}");
        }
    }
}

#[test]
fn dmac_external_channels_lazy_matches_stepped_in_normal_source_chain_and_dest_chain() {
    // 1. Source chain with call/ret/refe and TTE on GIF channel.
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    bus.write128(0x1000, make_tag(1, 0, 5, false, 0x1100, 0x1234), 0);
    bus.write128(0x1010, 0xAAAA, 0);
    bus.write128(0x1100, make_tag(1, 0, 6, false, 0, 0x5678), 0);
    bus.write128(0x1110, 0xBBBB, 0);
    bus.write128(0x1020, make_tag(1, 0, 0, false, 0x2000, 0x9ABC), 0);
    bus.write128(0x2000, 0xCCCC, 0);

    let gif = EeChannel::Gif.base();
    bus.write32(gif + dmac::TADR_OFFSET, 0x1000, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 0);
    bus.write32(
        gif + dmac::CHCR_OFFSET,
        (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TTE | dmac::CHCR_STR,
        0,
    );

    let harness = BusWithPeer { bus, peer: MockPeer::sink(EeChannel::Gif) };
    assert!(lazy_matches_stepped(&harness, 0, 64));

    // 2. Dest chain on SIF0 channel.
    let mut dest_bus = Bus::new(0, false);
    dest_bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    let sif0 = EeChannel::Sif0.base();
    dest_bus.write32(sif0 + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);
    let dest_harness = BusWithPeer {
        bus: dest_bus,
        peer: MockPeer::source(
            EeChannel::Sif0,
            vec![make_tag(2, 0, 7, false, 0x800, 0), 0x1111, 0x2222],
        ),
    };
    assert!(lazy_matches_stepped(&dest_harness, 0, 32));
}

#[test]
fn bidirectional_channels_honor_chcr_dir_and_bit_31_scratchpad_madr() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // Put a quadword in scratchpad at offset 0x10.
    bus.scratchpad(0)[0x10..0x20].copy_from_slice(&0x1234_5678_9ABC_DEF0u128.to_le_bytes());

    // VIF1 with DIR=1 (ToPeer) and MADR bit 31 set (scratchpad + 0x10).
    let vif1 = EeChannel::Vif1.base();
    bus.write32(vif1 + dmac::MADR_OFFSET, 0x8000_0010, 0);
    bus.write32(vif1 + dmac::QWC_OFFSET, 1, 0);
    bus.write32(vif1 + dmac::CHCR_OFFSET, dmac::CHCR_DIR | dmac::CHCR_STR, 0);
    let mut vif1_peer = MockPeer::sink(EeChannel::Vif1);
    bus.catch_up_with_peers(10, &mut vif1_peer);
    assert_eq!(vif1_peer.tx_log, vec![0x1234_5678_9ABC_DEF0]);

    // SIF2 with DIR=0 (FromPeer) writing into scratchpad + 0x20 via MADR bit 31.
    let sif2 = EeChannel::Sif2.base();
    bus.write32(sif2 + dmac::MADR_OFFSET, 0x8000_0020, 10);
    bus.write32(sif2 + dmac::QWC_OFFSET, 1, 10);
    bus.write32(sif2 + dmac::CHCR_OFFSET, dmac::CHCR_STR, 10);
    let mut sif2_peer = MockPeer::source(EeChannel::Sif2, vec![0x0FED_CBA9_8765_4321]);
    bus.catch_up_with_peers(20, &mut sif2_peer);
    let mut got = [0u8; 16];
    got.copy_from_slice(&bus.scratchpad(20)[0x20..0x30]);
    assert_eq!(Qword::from_le_bytes(got), 0x0FED_CBA9_8765_4321);
}

#[test]
fn waking_stalled_peer_does_not_grant_retroactive_dma_bandwidth() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    for i in 0..4u32 {
        bus.write128(0x100 + i * 16, u128::from(0xA0 + i), 0);
    }

    let vif0 = EeChannel::Vif0.base();
    bus.write32(vif0 + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(vif0 + dmac::QWC_OFFSET, 4, 0);
    bus.write32(vif0 + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);

    let mut peer = MockPeer::sink(EeChannel::Vif0);
    peer.dreq_ready = false;

    // Park the channel on waiting_dreq at t = 2; next_event is now NEVER.
    bus.catch_up_with_peers(2, &mut peer);
    assert!(peer.tx_log.is_empty());
    assert_eq!(bus.at, 2);
    assert_eq!(bus.next_event(), NEVER);

    // At t = 256, peer asserts dreq and poll_dma_peers wakes the channel.
    // Unwatched VIF0 batches next_event to 512 bus cycles (256 + 1024 = 1280).
    peer.dreq_ready = true;
    assert!(bus.poll_dma_peers(256, &mut peer));
    assert_eq!(bus.at, 256);
    assert!(peer.tx_log.is_empty());
    assert_eq!(bus.next_event(), 1280);

    // Reaching t = 258 transfers only the first quadword (1 bus cycle),
    // not all 4 retroactively across [2, 256).
    bus.catch_up_with_peers(258, &mut peer);
    assert_eq!(peer.tx_log, vec![0xA0]);
    assert_eq!(peer.tx_cycles, vec![258]);

    // Also verify wake_dma_channel catches up before waking.
    let mut bus2 = Bus::new(0, false);
    bus2.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    bus2.write128(0x100, 0xC1, 0);
    bus2.write128(0x110, 0xC2, 0);
    bus2.write32(vif0 + dmac::MADR_OFFSET, 0x100, 0);
    bus2.write32(vif0 + dmac::QWC_OFFSET, 2, 0);
    bus2.write32(vif0 + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    bus2.channels[EeChannel::Vif0 as usize].waiting_dreq = true;

    let mut peer2 = MockPeer::sink(EeChannel::Vif0);
    bus2.wake_dma_channel(EeChannel::Vif0, 256, &mut peer2);
    assert_eq!(bus2.at, 256);
    assert_eq!(bus2.next_event(), 1280);
    bus2.catch_up_with_peers(258, &mut peer2);
    assert_eq!(peer2.tx_log, vec![0xC1]);
    assert_eq!(peer2.tx_cycles, vec![258]);
}

#[test]
fn ram_and_scratchpad_accesses_do_not_catch_up_when_only_stalled_dma_is_active() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // Leave SIF0 active (STR = 1) but parked waiting on peer dreq.
    let sif0 = EeChannel::Sif0.base();
    bus.write32(sif0 + dmac::MADR_OFFSET, 0x200, 0);
    bus.write32(sif0 + dmac::QWC_OFFSET, 4, 0);
    bus.write32(sif0 + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);

    let mut peer = MockPeer::source(EeChannel::Sif0, vec![1, 2, 3, 4]);
    peer.dreq_ready = false;
    bus.catch_up_with_peers(2, &mut peer);
    assert_eq!(bus.at, 2);
    assert!(bus.any_dma_active());
    assert!(!bus.any_dma_runnable());

    // RAM and scratchpad accesses at later cycles must not advance bus.at.
    let _ = bus.write32(0x400, 0xDEAD_BEEF, 500);
    assert_eq!(bus.read32(0x400, 500).0, 0xDEAD_BEEF);
    let _ = bus.scratchpad(600);
    assert_eq!(bus.at, 2);
}

#[test]
fn resuming_source_chain_ret_packet_after_asp_zero_and_mfifo_packet() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // 0x1000: call (id=5, qwc=0, addr=0x1200) -> ASP=1, ASR0=0x1010
    // 0x1200: ret  (id=6, qwc=2) -> pops ASR0 (0x1010) into TADR, ASP=0, MADR=0x1210
    // 0x1010: end  (id=7, qwc=1) -> data at 0x1020
    bus.write128(0x1000, make_tag(0, 0, 5, false, 0x1200, 0), 0);
    bus.write128(0x1200, make_tag(2, 0, 6, false, 0, 0), 0);
    bus.write128(0x1210, 0x1111, 0);
    bus.write128(0x1220, 0x2222, 0);
    bus.write128(0x1010, make_tag(1, 0, 7, false, 0, 0), 0);
    bus.write128(0x1020, 0x3333, 0);

    let gif = EeChannel::Gif.base();
    bus.write32(gif + dmac::TADR_OFFSET, 0x1000, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 0);
    bus.write32(gif + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);

    let mut peer = MockPeer::sink(EeChannel::Gif);
    // 3 bus cycles (6 EE cycles): call tag (1), ret tag (1), first qword of ret (1).
    bus.catch_up_with_peers(6, &mut peer);
    assert_eq!(peer.tx_log, vec![0x1111]);
    assert_eq!(bus.read32(gif + dmac::QWC_OFFSET, 6).0, 1);
    let chcr_mid = bus.read32(gif + dmac::CHCR_OFFSET, 6).0;
    assert_eq!((chcr_mid >> 28) & 0x7, 6); // TAG.ID = ret
    assert_eq!((chcr_mid >> 4) & 0x3, 0); // ASP already popped to 0

    // Pause (STR=0) and resume (STR=1) with QWC=1, TAG.ID=ret, ASP=0.
    bus.write32(gif + dmac::CHCR_OFFSET, chcr_mid & !dmac::CHCR_STR, 6);
    bus.write32(gif + dmac::CHCR_OFFSET, chcr_mid | dmac::CHCR_STR, 6);
    bus.catch_up_with_peers(40, &mut peer);
    assert_eq!(peer.tx_log, vec![0x1111, 0x2222, 0x3333]);
    assert_eq!(peer.end_count, 1);

    // Resuming an MFIFO drain channel with QWC > 0 and non-ref tag keeps MADR wrapping.
    let mut mbus = Bus::new(0, false);
    mbus.write32(0x1000_E050, 0x10000, 0); // D_RBOR
    mbus.write32(0x1000_E040, 0x30, 0); // D_RBSR (4 qwords: 0x10000..0x10030)
    mbus.write32(0x1000_E000, dmac::D_CTRL_DMAE | (3 << dmac::D_CTRL_MFD_SHIFT), 0);
    mbus.write128(0x10030, 0xA1, 0);
    mbus.write128(0x10000, 0xA2, 0);
    mbus.write128(0x10010, make_tag(0, 0, 7, false, 0, 0), 0);
    // SPR_FROM.MADR is ahead at 0x10020 so 0x10030, 0x10000, 0x10010 are populated.
    mbus.write32(EeChannel::SprFrom.base() + dmac::MADR_OFFSET, 0x10020, 0);
    mbus.write32(gif + dmac::MADR_OFFSET, 0x10030, 0);
    mbus.write32(gif + dmac::TADR_OFFSET, 0x10030, 0);
    mbus.write32(gif + dmac::QWC_OFFSET, 2, 0);
    // Resume with TAG.ID = 1 (cnt), MOD = chain, STR = 1.
    mbus.write32(
        gif + dmac::CHCR_OFFSET,
        (1 << 28) | (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR,
        0,
    );
    let mut mpeer = MockPeer::sink(EeChannel::Gif);
    mbus.catch_up_with_peers(40, &mut mpeer);
    assert_eq!(mpeer.tx_log, vec![0xA1, 0xA2]);
    assert_eq!(mpeer.end_count, 1);
}

#[test]
fn mfifo_ref_meis_wraps_spr_madr_and_d_ctrl_clears_stale_mfifo_stall() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E050, 0x10000, 0); // D_RBOR
    bus.write32(0x1000_E040, 0x30, 0); // D_RBSR (4 qwords)
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE | (3 << dmac::D_CTRL_MFD_SHIFT), 0);

    let spr_from = EeChannel::SprFrom.base();
    let gif = EeChannel::Gif.base();

    // REF tag at 0x10000 pointing to external data at 0x2000 (QWC=1); next TADR is 0x10010.
    // Set SPR_FROM.MADR to unwrapped 0x10050 whose wrapped ring address is 0x10010.
    bus.write128(0x10000, make_tag(1, 0, 0, false, 0x2000, 0), 0); // refe
    bus.write128(0x2000, 0x5555, 0);
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x10050, 0);
    bus.write32(gif + dmac::TADR_OFFSET, 0x10000, 0);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 0);
    bus.write32(gif + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);

    let mut peer = MockPeer::sink(EeChannel::Gif);
    bus.catch_up_with_peers(20, &mut peer);
    assert_eq!(peer.tx_log, vec![0x5555]);
    assert_ne!(bus.read32(0x1000_E010, 20).0 & dmac::D_STAT_MEIS, 0);

    // Now stall GIF on MFIFO empty, then disable D_CTRL.MFD: GIF must un-stall.
    bus.write32(0x1000_E010, dmac::D_STAT_MEIS, 20);
    bus.write128(0x10010, make_tag(1, 0, 7, false, 0, 0), 20);
    bus.write128(0x10020, 0x7777, 20);
    bus.write32(spr_from + dmac::MADR_OFFSET, 0x10010, 20);
    bus.write32(gif + dmac::TADR_OFFSET, 0x10010, 20);
    bus.write32(gif + dmac::QWC_OFFSET, 0, 20);
    bus.write32(gif + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 20);
    bus.catch_up_with_peers(26, &mut peer);
    assert!(bus.channels[EeChannel::Gif as usize].mfifo_stalled);

    // Disable MFIFO drain in D_CTRL (MFD = 0); GIF should clear mfifo_stalled and run.
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 26);
    assert!(!bus.channels[EeChannel::Gif as usize].mfifo_stalled);
    bus.catch_up_with_peers(50, &mut peer);
    assert_eq!(peer.tx_log, vec![0x5555, 0x7777]);
}

#[test]
fn external_peer_multi_qword_batching_partial_accept_and_interleave() {
    // 1. Multi-qword batching with partial peer acceptance and TTE backpressure.
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    bus.write128(0x100, make_tag(5, 0, 7, false, 0, 0x9999), 0);
    for i in 0..5u32 {
        bus.write128(0x110 + i * 16, u128::from(0x30 + i), 0);
    }

    let vif0 = EeChannel::Vif0.base();
    bus.write32(vif0 + dmac::TADR_OFFSET, 0x100, 0);
    bus.write32(vif0 + dmac::QWC_OFFSET, 0, 0);
    bus.write32(
        vif0 + dmac::CHCR_OFFSET,
        (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TTE | dmac::CHCR_STR,
        0,
    );

    let mut peer = MockPeer::sink(EeChannel::Vif0);
    peer.tte_accept = false;
    peer.max_per_call = 2;

    // Decodes tag (1 bus cycle), then stalls on transfer_tag_upper returning false.
    bus.catch_up_with_peers(20, &mut peer);
    assert!(peer.tte_log.is_empty());
    assert!(peer.tx_log.is_empty());
    assert_eq!(bus.next_event(), NEVER);

    // Accept TTE; next jump delivers TTE + first partial batch of 2 qwords, then stalls.
    peer.tte_accept = true;
    assert!(bus.poll_dma_peers(20, &mut peer));
    bus.catch_up_with_peers(40, &mut peer);
    assert_eq!(peer.tte_log, vec![0x9999]);
    assert_eq!(peer.tx_log, vec![0x30, 0x31]);
    assert_eq!(bus.next_event(), NEVER);

    // Wake twice more to drain 2 + 1 remaining quadwords and finish.
    assert!(bus.poll_dma_peers(40, &mut peer));
    bus.catch_up_with_peers(60, &mut peer);
    assert_eq!(peer.tx_log, vec![0x30, 0x31, 0x32, 0x33]);
    assert!(bus.poll_dma_peers(60, &mut peer));
    bus.catch_up_with_peers(80, &mut peer);
    assert_eq!(peer.tx_log, vec![0x30, 0x31, 0x32, 0x33, 0x34]);
    assert_eq!(peer.end_count, 1);

    // 2. External peer interleave mode (TQWC=2, SQWC=1, QWC=4) over one large catch_up.
    let mut ibus = Bus::new(0, false);
    ibus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    ibus.write32(0x1000_E030, (2 << 16) | 1, 0); // D_SQWC: TQWC=2, SQWC=1
    ibus.write128(0x200, 0xE0, 0);
    ibus.write128(0x210, 0xE1, 0);
    ibus.write128(0x220, 0xBAD, 0); // skipped by SQWC=1
    ibus.write128(0x230, 0xE2, 0);
    ibus.write128(0x240, 0xE3, 0);

    ibus.write32(vif0 + dmac::MADR_OFFSET, 0x200, 0);
    ibus.write32(vif0 + dmac::QWC_OFFSET, 4, 0);
    ibus.write32(vif0 + dmac::CHCR_OFFSET, (2 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 0);
    let mut ipeer = MockPeer::sink(EeChannel::Vif0);
    ibus.catch_up_with_peers(40, &mut ipeer);
    assert_eq!(ipeer.tx_log, vec![0xE0, 0xE1, 0xE2, 0xE3]);
    assert_eq!(ipeer.end_count, 1);
}

#[test]
fn dmac_wait_for_dreq_resumes_stalled_channel_within_same_slice() {
    struct DelayedReadyPeer {
        tx_log: Vec<u128>,
        tx_cycles: Vec<Cycle>,
        busy_until: Cycle,
        end_count: usize,
    }

    impl DmaPeers for DelayedReadyPeer {
        fn dreq(&mut self, channel: EeChannel, now: Cycle) -> Option<bool> {
            (channel == EeChannel::Vif1).then_some(now >= self.busy_until)
        }

        fn transfer_qwords(
            &mut self,
            channel: EeChannel,
            dir: Direction,
            data: &mut [Qword],
            now: Cycle,
        ) -> Option<usize> {
            if channel != EeChannel::Vif1 || dir != Direction::ToPeer || now < self.busy_until {
                return Some(0);
            }
            // Accept 2 quadwords, then simulate a 20-cycle VU1/VIF1 busy stall.
            let take = data.len().min(2);
            for (i, &q) in data[..take].iter().enumerate() {
                self.tx_log.push(q);
                self.tx_cycles.push(now + (i as u64) * 2);
            }
            self.busy_until = now + (take as u64) * 2 + 20;
            Some(take)
        }

        fn end(&mut self, channel: EeChannel, _now: Cycle) {
            if channel == EeChannel::Vif1 {
                self.end_count += 1;
            }
        }

        fn wait_for_dreq(&mut self, channel: EeChannel, now: Cycle, limit: Cycle) -> Option<Cycle> {
            if channel == EeChannel::Vif1 && self.busy_until > now && self.busy_until <= limit {
                Some(self.busy_until)
            } else {
                None
            }
        }
    }

    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    for i in 0..6u32 {
        bus.write128(0x100 + i * 16, u128::from(0xA0 + i), 0);
    }
    let vif1 = EeChannel::Vif1.base();
    bus.write32(vif1 + dmac::MADR_OFFSET, 0x100, 0);
    bus.write32(vif1 + dmac::QWC_OFFSET, 6, 0);
    bus.write32(vif1 + dmac::CHCR_OFFSET, dmac::CHCR_DIR | dmac::CHCR_STR, 0);

    let mut peer =
        DelayedReadyPeer { tx_log: Vec::new(), tx_cycles: Vec::new(), busy_until: 0, end_count: 0 };

    // One 100-cycle slice must transfer all 3 bursts (6 quadwords total) with
    // exact 20-cycle stalls between bursts instead of aborting on the first stall.
    bus.catch_up_with_peers(100, &mut peer);
    assert_eq!(peer.tx_log, vec![0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5]);
    assert_eq!(peer.end_count, 1);
    assert!(!bus.channels[EeChannel::Vif1 as usize].active());
}

#[test]
fn dmac_transfer_bytes_to_peer_matches_qword_path_on_ram_and_spr() {
    struct BytesPeer {
        use_bytes: bool,
        cap_per_call: usize,
        received: Vec<u128>,
    }

    impl DmaPeers for BytesPeer {
        fn dreq(&mut self, channel: EeChannel, _now: Cycle) -> Option<bool> {
            (channel == EeChannel::Vif1).then_some(true)
        }

        fn transfer_qwords(
            &mut self,
            channel: EeChannel,
            dir: Direction,
            data: &mut [Qword],
            _now: Cycle,
        ) -> Option<usize> {
            if channel != EeChannel::Vif1 || dir != Direction::ToPeer {
                return Some(0);
            }
            let take = data.len().min(self.cap_per_call);
            self.received.extend_from_slice(&data[..take]);
            Some(take)
        }

        fn transfer_bytes_to_peer(
            &mut self,
            channel: EeChannel,
            bytes: &[u8],
            _now: Cycle,
        ) -> Option<usize> {
            if !self.use_bytes || channel != EeChannel::Vif1 {
                return None;
            }
            let take = (bytes.len() >> 4).min(self.cap_per_call);
            for chunk in bytes[..take << 4].as_chunks::<16>().0 {
                self.received.push(u128::from_le_bytes(*chunk));
            }
            Some(take)
        }
    }

    let run = |use_bytes: bool, use_spr: bool| -> (Vec<u128>, u32, u32) {
        let mut bus = Bus::new(0, false);
        bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
        let base_addr = if use_spr { 0x8000_0040 } else { 0x0000_0200 };
        for i in 0..10u32 {
            let val = u128::from(0x1000 + i) | (u128::from(0xABCD_0000 + i) << 64);
            if use_spr {
                let off = (0x40 + i * 16) as usize;
                bus.scratchpad[off..off + 16].copy_from_slice(&val.to_le_bytes());
            } else {
                bus.write128(base_addr + i * 16, val, 0);
            }
        }
        let vif1 = EeChannel::Vif1.base();
        bus.write32(vif1 + dmac::MADR_OFFSET, base_addr, 0);
        bus.write32(vif1 + dmac::QWC_OFFSET, 10, 0);
        bus.write32(vif1 + dmac::CHCR_OFFSET, dmac::CHCR_DIR | dmac::CHCR_STR, 0);
        let mut peer = BytesPeer { use_bytes, cap_per_call: 3, received: Vec::new() };
        for step in 1..=6u64 {
            bus.poll_dma_peers(step * 20, &mut peer);
            bus.catch_up_with_peers(step * 20, &mut peer);
        }
        let ch = bus.channels[EeChannel::Vif1 as usize];
        (peer.received, ch.madr, ch.qwc)
    };

    assert_eq!(run(true, false), run(false, false));
    assert_eq!(run(true, true), run(false, true));
}

#[test]
fn spr_to_source_chain_tte_writes_full_tag_and_round_trips_through_spr_from_dest_chain() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    // Source payloads in main RAM at 0x2000 (2 qwords) and 0x2100 (1 qword).
    let p0 = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
    let p1 = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0001u128;
    let p2 = 0xCAFE_BABE_DEAD_BEEF_0123_4567_89AB_CDEFu128;
    bus.write128(0x2000, p0, 0);
    bus.write128(0x2010, p1, 0);
    bus.write128(0x2100, p2, 0);

    // Source-chain list at 0x1000: two `ref` tags + `end` tag (QWC=0), with upper 64 bits set.
    let tag0 = make_tag(2, 0, 3, false, 0x2000, 0xAAAA_BBBB_CCCC_DDDD);
    let tag1 = make_tag(1, 0, 3, false, 0x2100, 0x1234_5678_9ABC_DEF0);
    let tag2 = make_tag(0, 0, 7, false, 0, 0xFEDC_BA98_7654_3210);
    bus.write128(0x1000, tag0, 0);
    bus.write128(0x1010, tag1, 0);
    bus.write128(0x1020, tag2, 0);

    // Launch `toSPR` (ch 9) in source-chain mode with `CHCR.TTE = 1`.
    let spr_to = EeChannel::SprTo.base();
    bus.write32(spr_to + dmac::TADR_OFFSET, 0x1000, 0);
    bus.write32(spr_to + dmac::SADR_OFFSET, 0x0000, 0);
    bus.write32(spr_to + dmac::QWC_OFFSET, 0, 0);
    bus.write32(
        spr_to + dmac::CHCR_OFFSET,
        (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TTE | dmac::CHCR_STR,
        0,
    );

    assert!(lazy_matches_stepped(&bus, 0, 32));
    bus.catch_up(32);
    assert!(!bus.channels[EeChannel::SprTo as usize].active());
    assert_eq!(bus.channels[EeChannel::SprTo as usize].sadr, 0x0060);

    // Every DMAtag in scratchpad must preserve all 128 bits (QWC, ID, ADDR, and upper 64 bits).
    let read_spr = |b: &Bus, off: usize| -> u128 {
        u128::from_le_bytes(b.scratchpad[off..off + 16].try_into().unwrap())
    };
    assert_eq!(read_spr(&bus, 0x00), tag0);
    assert_eq!(read_spr(&bus, 0x10), p0);
    assert_eq!(read_spr(&bus, 0x20), p1);
    assert_eq!(read_spr(&bus, 0x30), tag1);
    assert_eq!(read_spr(&bus, 0x40), p2);
    assert_eq!(read_spr(&bus, 0x50), tag2);

    // Patch the copied `ref` tags in scratchpad into `fromSPR` dest-chain `cnts` tags
    // targeting new main RAM addresses (0x3000 and 0x3100), leaving `end` tag at 0x50 intact.
    bus.scratchpad[0x03] = 0x10;
    bus.scratchpad[0x04..0x08].copy_from_slice(&0x3000u32.to_le_bytes());
    bus.scratchpad[0x33] = 0x10;
    bus.scratchpad[0x34..0x38].copy_from_slice(&0x3100u32.to_le_bytes());

    let spr_from = EeChannel::SprFrom.base();
    bus.write32(spr_from + dmac::SADR_OFFSET, 0x0000, 32);
    bus.write32(spr_from + dmac::QWC_OFFSET, 0, 32);
    bus.write32(spr_from + dmac::CHCR_OFFSET, (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_STR, 32);
    bus.catch_up(64);
    assert!(!bus.channels[EeChannel::SprFrom as usize].active());
    assert_eq!(bus.read128(0x3000, 64).0, p0);
    assert_eq!(bus.read128(0x3010, 64).0, p1);
    assert_eq!(bus.read128(0x3100, 64).0, p2);
}

#[test]
fn ipu_channels_batch_next_event_and_wake_companion_channel_on_dreq() {
    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);

    let ipu_from = EeChannel::IpuFrom.base();
    let ipu_to = EeChannel::IpuTo.base();

    // Unwatched normal IpuTo transfer with QWC=20 batches to 256 bus ticks (512 EE cycles).
    bus.write32(ipu_to + dmac::MADR_OFFSET, 0x1000, 0);
    bus.write32(ipu_to + dmac::QWC_OFFSET, 20, 0);
    bus.write32(ipu_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    assert_eq!(bus.next_event(), 512);

    // Enabling D_STAT IRQ mask for IpuTo (bit 16+4 = 20) caps next_event to QWC=20 (40 EE cycles).
    bus.write32(0x1000_E010, 1 << (16 + EeChannel::IpuTo as u32), 0);
    assert_eq!(bus.next_event(), 40);

    // Enabling D_STAT IRQ mask for IpuFrom (bit 16+3 = 19) with QWC=12 caps to 12 (24 EE cycles).
    bus.write32(0x1000_E010, 1 << (16 + EeChannel::IpuFrom as u32), 0);
    bus.write32(ipu_from + dmac::MADR_OFFSET, 0x2000, 0);
    bus.write32(ipu_from + dmac::QWC_OFFSET, 12, 0);
    bus.write32(ipu_from + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    assert_eq!(bus.next_event(), 24);

    // Paired IpuTo -> IpuFrom ping-pong inside one `catch_up_with_peers` burst:
    // IpuFrom initially has empty output (stalls), IpuTo feeds 4 qwords and stalls at
    // capacity, wait_for_dreq advances IPU to produce output and wakes both channels.
    struct MockIpuPair {
        in_q: Vec<u128>,
        out_q: Vec<u128>,
    }
    impl DmaPeers for MockIpuPair {
        fn dreq(&mut self, channel: EeChannel, _now: Cycle) -> Option<bool> {
            match channel {
                EeChannel::IpuFrom => Some(!self.out_q.is_empty()),
                EeChannel::IpuTo => Some(self.in_q.len() < 4),
                _ => None,
            }
        }
        fn transfer_qwords(
            &mut self,
            channel: EeChannel,
            dir: Direction,
            data: &mut [u128],
            _now: Cycle,
        ) -> Option<usize> {
            match (channel, dir) {
                (EeChannel::IpuTo, Direction::ToPeer) => {
                    let take = data.len().min(4 - self.in_q.len());
                    self.in_q.extend_from_slice(&data[..take]);
                    Some(take)
                }
                (EeChannel::IpuFrom, Direction::FromPeer) => {
                    let take = data.len().min(self.out_q.len());
                    for (dst, val) in data[..take].iter_mut().zip(self.out_q.drain(..take)) {
                        *dst = val;
                    }
                    Some(take)
                }
                _ => None,
            }
        }
        fn wait_for_dreq(&mut self, channel: EeChannel, now: Cycle, limit: Cycle) -> Option<Cycle> {
            if !matches!(channel, EeChannel::IpuFrom | EeChannel::IpuTo) || now + 4 > limit {
                return None;
            }
            if !self.in_q.is_empty() {
                self.out_q.extend(self.in_q.drain(..).map(|q| q ^ 0x55));
                return Some(now + 4);
            }
            None
        }
    }

    let mut bus2 = Bus::new(0, false);
    bus2.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    for i in 0..8u128 {
        bus2.write128(0x1000 + (i as u32) * 16, 0x100 + i, 0);
    }
    bus2.write32(ipu_from + dmac::MADR_OFFSET, 0x2000, 0);
    bus2.write32(ipu_from + dmac::QWC_OFFSET, 8, 0);
    bus2.write32(ipu_from + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);
    bus2.write32(ipu_to + dmac::MADR_OFFSET, 0x1000, 0);
    bus2.write32(ipu_to + dmac::QWC_OFFSET, 8, 0);
    bus2.write32(ipu_to + dmac::CHCR_OFFSET, dmac::CHCR_STR, 0);

    let mut pair = MockIpuPair { in_q: Vec::new(), out_q: Vec::new() };
    bus2.catch_up_with_peers(256, &mut pair);
    assert!(!bus2.channels[EeChannel::IpuTo as usize].active());
    assert!(!bus2.channels[EeChannel::IpuFrom as usize].active());
    for i in 0..8u128 {
        assert_eq!(bus2.read128(0x2000 + (i as u32) * 16, 256).0, (0x100 + i) ^ 0x55);
    }
}

#[test]
fn tte_ready_prevents_false_poll_wakeup_until_peer_accepts_tte() {
    struct TteGatedPeer {
        dreq_ok: bool,
        tte_ok: bool,
        upper_log: Vec<u64>,
    }
    impl dmac::DmaPeers for TteGatedPeer {
        fn dreq(&mut self, ch: EeChannel, _now: Cycle) -> Option<bool> {
            (ch == EeChannel::Vif0).then_some(self.dreq_ok)
        }
        fn tte_ready(&mut self, ch: EeChannel, _now: Cycle) -> Option<bool> {
            (ch == EeChannel::Vif0).then_some(self.tte_ok)
        }
        fn transfer_tag_upper(&mut self, ch: EeChannel, upper: u64, _now: Cycle) -> Option<bool> {
            if ch != EeChannel::Vif0 {
                return None;
            }
            if !self.tte_ok {
                return Some(false);
            }
            self.upper_log.push(upper);
            Some(true)
        }
    }

    let mut bus = Bus::new(0, false);
    bus.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
    // Source-chain `end` tag (ID = 7, QWC = 0) with upper 64 bits = 0x1122_3344_5566_7788.
    let tag: u128 = (7u128 << 28) | (0x1122_3344_5566_7788u128 << 64);
    bus.write128(0x100, tag, 0);
    let vif0 = EeChannel::Vif0.base();
    bus.write32(vif0 + dmac::TADR_OFFSET, 0x100, 0);
    bus.write32(vif0 + dmac::QWC_OFFSET, 0, 0);
    bus.write32(
        vif0 + dmac::CHCR_OFFSET,
        dmac::CHCR_STR | (1 << dmac::CHCR_MOD_SHIFT) | dmac::CHCR_TTE,
        0,
    );

    // Data DREQ is asserted, but peer cannot accept TTE yet.
    let mut peer = TteGatedPeer { dreq_ok: true, tte_ok: false, upper_log: Vec::new() };
    bus.catch_up_with_peers(4, &mut peer);
    assert!(bus.channels[EeChannel::Vif0 as usize].tte_pending);
    assert!(bus.channels[EeChannel::Vif0 as usize].waiting_dreq);
    assert!(!bus.poll_dma_peers(6, &mut peer));
    assert!(bus.channels[EeChannel::Vif0 as usize].waiting_dreq);
    assert!(peer.upper_log.is_empty());

    // Once peer reports `tte_ready == true`, poll wakes the channel and TTE finishes.
    peer.tte_ok = true;
    assert!(bus.poll_dma_peers(10, &mut peer));
    assert!(!bus.channels[EeChannel::Vif0 as usize].waiting_dreq);
    bus.catch_up_with_peers(14, &mut peer);
    assert!(!bus.channels[EeChannel::Vif0 as usize].active());
    assert_eq!(peer.upper_log, vec![0x1122_3344_5566_7788]);
}

#[test]
fn fastmem_protect_ram_page_tracks_active_window_mask_and_ucab_hole() {
    use core::sync::atomic::Ordering;

    let mut bus = Bus::new(0, false);
    if bus.ensure_fastmem().is_none() {
        // Host page size != 4 KiB (e.g. 16 KiB Apple Silicon): fastmem inactive.
        return;
    }
    assert_eq!(bus.fastmem.window_mask.load(Ordering::Relaxed), 0x1F);

    // Disabling KUSEG (bit 0) and UCAB (bit 2) clears their window mask bits.
    bus.fastmem_set_window_prot(0x0000_0000, 32 * 1024 * 1024, 0);
    bus.fastmem_set_window_prot(0x3010_0000, 31 * 1024 * 1024, 0);
    assert_eq!(bus.fastmem.window_mask.load(Ordering::Relaxed), 0x1A);

    // Protecting/unprotecting a page in the first 1 MiB (phys_page_4k = 10) and
    // above 1 MiB (phys_page_4k = 300) must not alter `window_mask` or crash on
    // the unmapped `0x3000_0000..0x300F_FFFF` UCAB hole.
    bus.fastmem_protect_ram_page(10, true);
    bus.fastmem_protect_ram_page(10, false);
    bus.fastmem_protect_ram_page(300, true);
    bus.fastmem_protect_ram_page(300, false);
    assert_eq!(bus.fastmem.window_mask.load(Ordering::Relaxed), 0x1A);

    // Re-enabling UCAB restores bit 2 while still skipping the 1 MiB hole for page 10.
    bus.fastmem_set_window_prot(0x3010_0000, 31 * 1024 * 1024, 3);
    assert_eq!(bus.fastmem.window_mask.load(Ordering::Relaxed), 0x1E);
    bus.fastmem_protect_ram_page(10, true);
    bus.fastmem_protect_ram_page(300, true);
    bus.fastmem_protect_ram_page(10, false);
    bus.fastmem_protect_ram_page(300, false);
    assert_eq!(bus.fastmem.window_mask.load(Ordering::Relaxed), 0x1E);
}
