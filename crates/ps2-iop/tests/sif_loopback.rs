//! Integration and loopback tests joining `ps2-iop` (R3000A CPU + DMAC + INTC)
//! and `ps2-sif` (FIFOs + dual-bus registers) through `ps2-types` traits only.
#![forbid(unsafe_code)]

use ps2_iop::{Iop, IopPeripherals, SIF_BASE, dma};
use ps2_sif::{FIFO_WORDS, Port, Register, Sif};
use ps2_types::Cycle;
use ps2_types::bus::Device;
use ps2_types::dma::{Direction, DmaPeer, IopChannel, IopDmaPeer, Qword};
use ps2_types::irq::IopIrq;

/// Connects `ps2_sif::Sif` to `ps2_iop::Iop` through `IopPeripherals`.
struct SifPeripherals<'a> {
    sif: &'a mut Sif,
}

impl IopPeripherals for SifPeripherals<'_> {
    fn read8(&mut self, phys_addr: u32, now: Cycle) -> u8 {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            return self.sif.iop_device().read8(phys_addr - SIF_BASE, now).0;
        }
        0
    }

    fn read16(&mut self, phys_addr: u32, now: Cycle) -> u16 {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            return self.sif.iop_device().read16(phys_addr - SIF_BASE, now).0;
        }
        0
    }

    fn read32(&mut self, phys_addr: u32, now: Cycle) -> u32 {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            return self.sif.iop_device().read32(phys_addr - SIF_BASE, now).0;
        }
        0
    }

    fn write8(&mut self, phys_addr: u32, value: u8, now: Cycle) {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            self.sif.iop_device().write8(phys_addr - SIF_BASE, value, now);
        }
    }

    fn write16(&mut self, phys_addr: u32, value: u16, now: Cycle) {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            self.sif.iop_device().write16(phys_addr - SIF_BASE, value, now);
        }
    }

    fn write32(&mut self, phys_addr: u32, value: u32, now: Cycle) {
        if (SIF_BASE..SIF_BASE + 0x100).contains(&phys_addr) {
            self.sif.iop_device().write32(phys_addr - SIF_BASE, value, now);
        }
    }

    fn dma_dreq(&mut self, channel: IopChannel, now: Cycle) -> bool {
        match channel {
            IopChannel::Sif0 => self.sif.iop_dma(Port::Sif0).dreq(now),
            IopChannel::Sif1 => self.sif.iop_dma(Port::Sif1).dreq(now),
            IopChannel::Sif2 => self.sif.iop_dma(Port::Sif2).dreq(now),
            _ => false,
        }
    }

    fn dma_transfer_words(
        &mut self,
        channel: IopChannel,
        dir: Direction,
        data: &mut [u32],
        now: Cycle,
    ) -> usize {
        match channel {
            IopChannel::Sif0 => self.sif.iop_dma(Port::Sif0).transfer_words(dir, data, now),
            IopChannel::Sif1 => self.sif.iop_dma(Port::Sif1).transfer_words(dir, data, now),
            IopChannel::Sif2 => self.sif.iop_dma(Port::Sif2).transfer_words(dir, data, now),
            _ => 0,
        }
    }

    fn dma_end(&mut self, channel: IopChannel, now: Cycle) {
        match channel {
            IopChannel::Sif0 => self.sif.iop_dma(Port::Sif0).end(now),
            IopChannel::Sif1 => self.sif.iop_dma(Port::Sif1).end(now),
            IopChannel::Sif2 => self.sif.iop_dma(Port::Sif2).end(now),
            _ => {}
        }
    }
}

const fn pack_qword(w0: u32, w1: u32, w2: u32, w3: u32) -> Qword {
    (w0 as u128) | ((w1 as u128) << 32) | ((w2 as u128) << 64) | ((w3 as u128) << 96)
}

#[test]
fn sif1_destination_chain_and_sif0_source_chain_loopback_with_backpressure() {
    let mut iop = Iop::new();
    let mut sif = Sif::new();

    // Enable SIF0 (ch 9 -> DPCR2 bit 11) and SIF1 (ch 10 -> DPCR2 bit 15).
    iop.dma_control[dma::IDX_DPCR2] = (1 << 11) | (1 << 15);
    // Enable master DMA IRQ in DICR; enable SIF1 IQE tag IRQ (bit 10) in DICR2
    // WITHOUT setting channel 10's normal transfer mask (bit 19), verifying
    // ps2tek's rule that IQE fires independently of the channel mask.
    // Enable SIF0 normal transfer mask (ch 9 -> bit 18) in DICR2.
    dma::write_dicr(&mut iop.dma_control, &mut iop.dma_irq_prev, dma::DICR_MASTER_EN);
    dma::write_dicr2(&mut iop.dma_control, &mut iop.dma_irq_prev, (1 << 10) | (1 << 18));

    // Start IOP SIF1 (channel 10) in destination chain mode (mode 3, CHCR.8=1,
    // FromPeer) BEFORE the EE has pushed anything into SIF1.
    let sif1_chcr = (3 << dma::CHCR_MODE_SHIFT) | dma::CHCR_TAG_HEADER | dma::CHCR_START;
    iop.channels[IopChannel::Sif1 as usize].write32(0x8, sif1_chcr);

    // Advance IOP while FIFO is empty: SIF1 must remain busy waiting for data.
    let mut now: Cycle = 8 * 32;
    {
        let mut periph = SifPeripherals { sif: &mut sif };
        iop.catch_up_hw_only(now, &mut periph);
    }
    assert!(iop.channels[IopChannel::Sif1 as usize].is_busy());

    // Build a 2-packet chain totalling 11 quadwords (44 words > FIFO_WORDS=32)
    // so the transfer exercises FIFO backpressure and ring-buffer wraparound:
    // - Packet 1: dst=0x2000, IRQ=1, END=0, 28 words (7 qwords)
    // - Packet 2: dst=0x2070, IRQ=0, END=1,  8 words (2 qwords)
    // Payload must exceed FIFO_WORDS to exercise backpressure.
    const _: () = assert!(44 > FIFO_WORDS);
    let mut ee_tx = Vec::with_capacity(11);
    ee_tx.push(pack_qword(0x0000_2000 | (1 << 30), 28, 0, 0));
    for q in 0..7u32 {
        let base = 0x1000 + q * 4;
        ee_tx.push(pack_qword(base, base + 1, base + 2, base + 3));
    }
    ee_tx.push(pack_qword(0x0000_2070 | (1 << 31), 8, 0, 0));
    for q in 0..2u32 {
        let base = 0x2000 + q * 4;
        ee_tx.push(pack_qword(base, base + 1, base + 2, base + 3));
    }

    // Interleave EE pushing into SIF1 and IOP draining SIF1 until all 11 qwords land.
    let mut sent = 0usize;
    let mut saw_iqe_before_end = false;
    for _ in 0..32 {
        if sent < ee_tx.len() && sif.ee_dma(Port::Sif1).dreq(now) {
            let moved =
                sif.ee_dma(Port::Sif1).transfer_qwords(Direction::ToPeer, &mut ee_tx[sent..], now);
            sent += moved;
            if sent == ee_tx.len() {
                sif.ee_dma(Port::Sif1).end(now);
            }
        }
        now += 8 * 16;
        {
            let mut periph = SifPeripherals { sif: &mut sif };
            iop.catch_up_hw_only(now, &mut periph);
        }
        if (iop.dma_control[dma::IDX_DICR2] & (1 << 27)) != 0
            && iop.channels[IopChannel::Sif1 as usize].is_busy()
        {
            saw_iqe_before_end = true;
        }
        if sent == ee_tx.len() && !iop.channels[IopChannel::Sif1 as usize].is_busy() {
            break;
        }
    }

    assert_eq!(sent, ee_tx.len());
    assert!(!iop.channels[IopChannel::Sif1 as usize].is_busy());
    assert!(saw_iqe_before_end, "Packet 1 IQE flag must fire before Packet 2 completes");
    assert_ne!(iop.dma_control[dma::IDX_DICR2] & (1 << 27), 0);
    assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);

    // Verify all 36 payload words arrived intact in IOP RAM.
    for i in 0..28u32 {
        assert_eq!(iop.read_ram32(0x2000 + i * 4), 0x1000 + i);
    }
    for i in 0..8u32 {
        assert_eq!(iop.read_ram32(0x2070 + i * 4), 0x2000 + i);
    }

    // Clear SIF1 flag in DICR2 and I_STAT.DMA before testing SIF0 return path.
    dma::write_dicr2(&mut iop.dma_control, &mut iop.dma_irq_prev, (1 << 18) | (1 << 27));
    iop.i_stat &= !(1 << (IopIrq::Dma as u32));

    // Set up IOP SIF0 (channel 9) source chain at TADR = 0x3000 with CHCR.8=1:
    // - 2-word EE DMAtag header at TADR+8..+12: (qwc=9 | end_id=7<<28, ee_dst=0x0010_0000)
    // - Plus 2 padding words + 36 payload words = 38 + 2 = 40 words = 10 qwords!
    // Wait: to keep quadword alignment clean for EE SIF0, put the 2-word EE DMAtag
    // in TADR+8..+12 and 2 padding words at the start of the payload buffer (0x1FF8..0x2000).
    let ee_tag_lo: u32 = 9 | (7 << 28); // QWC = 9, ID = end (7)
    let ee_tag_hi: u32 = 0x0010_0000; // EE destination address
    iop.write_ram32(0x1FF8, 0xAAAA_5555);
    iop.write_ram32(0x1FFC, 0x5555_AAAA);
    // Tag at 0x3000: src=0x1FF8, END=1, words=38 (2 pad + 36 payload; plus 2 header = 40 words = 10 qwords).
    iop.write_ram32(0x3000, 0x0000_1FF8 | (1 << 31));
    iop.write_ram32(0x3004, 38);
    iop.write_ram32(0x3008, ee_tag_lo);
    iop.write_ram32(0x300C, ee_tag_hi);

    let sif0_chcr =
        dma::CHCR_FROM_RAM | (3 << dma::CHCR_MODE_SHIFT) | dma::CHCR_TAG_HEADER | dma::CHCR_START;
    iop.channels[IopChannel::Sif0 as usize].write32(0xC, 0x0000_3000);
    iop.channels[IopChannel::Sif0 as usize].write32(0x8, sif0_chcr);

    let mut ee_rx = Vec::new();
    let mut buf = [0u128; 4];
    for _ in 0..32 {
        now += 8 * 16;
        {
            let mut periph = SifPeripherals { sif: &mut sif };
            iop.catch_up_hw_only(now, &mut periph);
        }
        while sif.ee_dma(Port::Sif0).dreq(now) {
            let moved = sif.ee_dma(Port::Sif0).transfer_qwords(Direction::FromPeer, &mut buf, now);
            if moved == 0 {
                break;
            }
            ee_rx.extend_from_slice(&buf[..moved]);
        }
        if !iop.channels[IopChannel::Sif0 as usize].is_busy() && !sif.ee_dma(Port::Sif0).dreq(now) {
            break;
        }
    }

    assert!(!iop.channels[IopChannel::Sif0 as usize].is_busy());
    assert_ne!(iop.dma_control[dma::IDX_DICR2] & (1 << 26), 0, "SIF0 completion flag");
    assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);
    assert_eq!(ee_rx.len(), 10);

    // Quadword 0 carries the 2-word EE DMAtag from TADR+8..+12 and the 2 pad words.
    assert_eq!(ee_rx[0], pack_qword(ee_tag_lo, ee_tag_hi, 0xAAAA_5555, 0x5555_AAAA));
    // Quadwords 1..=7 match Packet 1's 28 words; quadwords 8..=9 match Packet 2's 8 words.
    for q in 0..7usize {
        let base = 0x1000 + (q as u32) * 4;
        assert_eq!(ee_rx[1 + q], pack_qword(base, base + 1, base + 2, base + 3));
    }
    for q in 0..2usize {
        let base = 0x2000 + (q as u32) * 4;
        assert_eq!(ee_rx[8 + q], pack_qword(base, base + 1, base + 2, base + 3));
    }
}

#[test]
fn iop_cpu_program_handshakes_over_sif_mailboxes_and_flags() {
    let mut iop = Iop::new();
    let mut sif = Sif::new();

    // MIPS I program in IOP RAM at 0x8000_0100:
    //   1. Poll SIF_MSFLG (0xBD00_0020) until bit 16 (0x10000) is set.
    //   2. Clear SIF_MSFLG bit 16 by writing 0x10000.
    //   3. Read SIF_MSCOM (0xBD00_0000), add 0x1000, write to SIF_SMCOM (0xBD00_0010).
    //   4. Set SIF_SMFLG (0xBD00_0030) bit 18 (0x40000).
    //   5. Spin in place.
    let prog: &[u32] = &[
        0x3C01_BD00, // 0100: lui   $1, 0xBD00
        0x3C03_0001, // 0104: lui   $3, 0x0001       ($3 = 0x10000)
        0x8C22_0020, // 0108: lw    $2, 0x0020($1)   (read MSFLG)
        0x0000_0000, // 010C: nop
        0x0043_2024, // 0110: and   $4, $2, $3
        0x1080_FFFC, // 0114: beq   $4, $0, 0x0108
        0x0000_0000, // 0118: nop
        0xAC23_0020, // 011C: sw    $3, 0x0020($1)   (clear MSFLG bit 16)
        0x8C25_0000, // 0120: lw    $5, 0x0000($1)   (read MSCOM)
        0x0000_0000, // 0124: nop
        0x24A5_1000, // 0128: addiu $5, $5, 0x1000
        0xAC25_0010, // 012C: sw    $5, 0x0010($1)   (write SMCOM)
        0x3C06_0004, // 0130: lui   $6, 0x0004       ($6 = 0x40000)
        0xAC26_0030, // 0134: sw    $6, 0x0030($1)   (set SMFLG bit 18)
        0x0800_004E, // 0138: j     0x0000_0138
        0x0000_0000, // 013C: nop
    ];
    for (i, &w) in prog.iter().enumerate() {
        iop.write_ram32(0x0100 + (i as u32) * 4, w);
    }
    iop.cpu.icache.control = 1 << 11;
    iop.cpu.set_pc(0x8000_0100);

    // Run IOP for a slice before EE raises MSFLG: IOP must still be polling.
    {
        let mut periph = SifPeripherals { sif: &mut sif };
        iop.catch_up_with(8 * 64, &mut periph);
    }
    assert_eq!(sif.ee_device().read32(Register::Smflg as u32, 8 * 64).0, 0);

    // EE writes MSCOM and sets MSFLG bit 16.
    sif.ee_device().write32(Register::Mscom as u32, 0x0018_0000, 8 * 64);
    sif.ee_device().write32(Register::Msflg as u32, 0x0001_0000, 8 * 64);

    // Run IOP another slice: IOP observes MSFLG, clears it, updates SMCOM, sets SMFLG.
    {
        let mut periph = SifPeripherals { sif: &mut sif };
        iop.catch_up_with(8 * 256, &mut periph);
    }
    assert_eq!(sif.ee_device().read32(Register::Msflg as u32, 8 * 256).0, 0);
    assert_eq!(sif.ee_device().read32(Register::Smcom as u32, 8 * 256).0, 0x0018_1000);
    assert_eq!(sif.ee_device().read32(Register::Smflg as u32, 8 * 256).0, 0x0004_0000);

    // EE acknowledges SMFLG.
    sif.ee_device().write32(Register::Smflg as u32, 0x0004_0000, 8 * 256);
    assert_eq!(sif.iop_device().read32(Register::Smflg as u32, 8 * 256).0, 0);
}

#[test]
fn sif2_bidirectional_burst_dma_between_ee_and_iop() {
    let mut iop = Iop::new();
    let mut sif = Sif::new();

    // Enable IOP channel 2 (SIF2 -> DPCR bit 2*4+3 = bit 11).
    iop.dma_control[dma::IDX_DPCR] |= 1 << 11;

    // 1. EE -> IOP (4 qwords = 16 words).
    let mut ee_out = [
        pack_qword(1, 2, 3, 4),
        pack_qword(5, 6, 7, 8),
        pack_qword(9, 10, 11, 12),
        pack_qword(13, 14, 15, 16),
    ];
    assert_eq!(sif.ee_dma(Port::Sif2).transfer_qwords(Direction::ToPeer, &mut ee_out, 0), 4);
    sif.ee_dma(Port::Sif2).end(0);

    iop.channels[IopChannel::Sif2 as usize].write32(0x0, 0x0000_4000);
    iop.channels[IopChannel::Sif2 as usize].write32(0x4, 16);
    iop.channels[IopChannel::Sif2 as usize].write32(0x8, dma::CHCR_START); // mode 0, FromPeer

    {
        let mut periph = SifPeripherals { sif: &mut sif };
        iop.catch_up_hw_only(8 * 64, &mut periph);
    }
    assert!(!iop.channels[IopChannel::Sif2 as usize].is_busy());
    for i in 0..16u32 {
        assert_eq!(iop.read_ram32(0x4000 + i * 4), i + 1);
    }

    // 2. IOP -> EE (16 words back from 0x4000).
    iop.channels[IopChannel::Sif2 as usize].write32(0x0, 0x0000_4000);
    iop.channels[IopChannel::Sif2 as usize].write32(0x4, 16);
    iop.channels[IopChannel::Sif2 as usize].write32(0x8, dma::CHCR_FROM_RAM | dma::CHCR_START);

    {
        let mut periph = SifPeripherals { sif: &mut sif };
        iop.catch_up_hw_only(8 * 128, &mut periph);
    }
    assert!(!iop.channels[IopChannel::Sif2 as usize].is_busy());

    let mut ee_in = [0u128; 4];
    assert_eq!(sif.ee_dma(Port::Sif2).transfer_qwords(Direction::FromPeer, &mut ee_in, 8 * 128), 4);
    assert_eq!(ee_in, ee_out);
}
