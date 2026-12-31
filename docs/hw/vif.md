# The VIFs

VIF0 and VIF1 take data from DMA channels 0 and 1, unpack it into the vector units' memories and start their
programs (ps2tek, "Vector Interface (VIF)"). That VIF0 feeds VU0 and VIF1 feeds VU1 is implied there and not
said. VIF1 also sends to the GIF's PATH2 with `DIRECT` and `DIRECTHL` and masks PATH3 with `MSKPATH3`
(ps2tek, "VIF Commands", "GIF PATH3 Masking"). Crate: `ps2-vif`.

## Registers

VIF0 registers start at 10003800h and VIF1 registers at 10003C00h (ps2tek, "VIF I/O Registers"). Most are
read-only from the EE bus; `FBRST` is write-only, `ERR` is read/write, and writing `MARK` clears `STAT.MRK`.

| Offset | Register | Access | Notes |
|---|---|---|---|
| `+000h` | `VIFn_STAT` | R | `VPS` (0..1), `VEW` (2), `VGW` (3, VIF1), `MRK` (6), `DBF` (7, VIF1), `VSS` (8), `VFS` (9), `VIS` (10), `INT` (11), `ER0` (12), `ER1` (13), `FDR` (23, VIF1), `FQC` (24..28: max 8 VIF0, 16 VIF1) |
| `+010h` | `VIFn_FBRST` | W | `RST` (0, resets VIF and FIFO), `FBK` (1, immediate `VFS` stall), `STP` (2, `VSS` stall after command), `STC` (3, clears `VSS`, `VFS`, `VIS`, `INT`, `ER0`, `ER1`) |
| `+020h` | `VIFn_ERR` | R/W | `MII` (0), `ME0` (1), `ME1` (2) |
| `+030h` | `VIFn_MARK` | R/W | 16-bit mark; write clears `STAT.MRK` |
| `+040h` | `VIFn_CYCLE` | R | `CL` (0..7), `WL` (8..15) |
| `+050h` | `VIFn_MODE` | R | Addition mode (0..1) |
| `+060h` | `VIFn_NUM` | R | Untransferred data count in `MPG`/`UNPACK` (8-bit `0..=255` on VIF0; 9-bit `0..=256` on VIF1; `ps2autotests` `97469ff`, `dma/vif/unpack.elf`) |
| `+070h` | `VIFn_MASK` | R | 32-bit write mask matrix |
| `+080h` | `VIFn_CODE` | R | Last or stalled VIF command word |
| `+090h` | `VIFn_ITOPS` | R | Staged 10-bit `ITOPS` |
| `+0A0h` | `VIF1_BASE` | R | VIF1 only, 10-bit double-buffer base |
| `+0B0h` | `VIF1_OFST` | R | VIF1 only, 10-bit double-buffer offset |
| `+0C0h` | `VIF1_TOPS` | R | VIF1 only, 10-bit staging buffer pointer (`BASE` or `BASE + OFST`) |
| `+0D0h` | `VIFn_ITOP` | R | Active 10-bit `ITOP` read by VU `XITOP` |
| `+0E0h` | `VIF1_TOP` | R | VIF1 only, active 10-bit `TOP` read by VU1 `XTOP` |
| `+100h..+130h` | `VIFn_R0..R3` | R | Four 32-bit row filling registers (step `10h`) |
| `+140h..+170h` | `VIFn_C0..C3` | R | Four 32-bit column filling registers (step `10h`) |

## Commands and DMA handshake

Each VIF implements `DmaPeer`, `Device`, and `Timed`. Its fixed-size FIFO holds up to 8 quadwords on VIF0
and 16 on VIF1; when full, `transfer_qwords` accepts fewer quadwords and `dreq` drops, holding up DMA
channel 0 or 1. `DmaPeer::transfer_tag_upper` delivers the two 32-bit VIF words packed in the upper 64 bits
of `CHCR.TTE = 1` source-chain DMAtags before the tag payload. When the FIFO is empty and `DIRECT`/
`DIRECTHL` is not active, `ps2-vif` places `[w2, w3]` directly into the active decoder quadword (`cur_qw`)
or packs them behind 1 or 2 remaining unread words in `cur_qw` with zero padding words (never behind an
unread VIF1 `DIRECT`/`DIRECTHL` command that would align `cur_qw` away). When queued quadwords remain in
the FIFO or more than 2 unread words remain in `cur_qw`, `transfer_tag_upper` returns `false` to
backpressure DMAC until the FIFO drains, so zero-word padding is never injected into an in-flight `UNPACK`,
`MPG`, or `DIRECT`/`DIRECTHL` stream. If a `CHCR.TTE = 1` tag arrives mid-`DIRECT`/`DIRECTHL` after the
FIFO has already drained, `transfer_tag_upper` accepts it without pushing a zero-padded quadword into the
128-bit PATH2 stream so DMAC can deliver the remaining `DIRECT` quadwords without deadlocking.

Supported commands (ps2tek, "VIF Commands", "VIF UNPACK"):

- Control and registers: `NOP` (`00h`), `STCYCL` (`01h`), `OFFSET` (`02h`, VIF1), `BASE` (`03h`, VIF1),
  `ITOP` (`04h`), `STMOD` (`05h`), `MSKPATH3` (`06h`, VIF1), `MARK` (`07h`), `STMASK` (`20h`), `STROW`
  (`30h`), `STCOL` (`31h`).
- Synchronization and VU execution: `FLUSHE` (`10h`), `FLUSH` (`11h`, VIF1), `FLUSHA` (`13h`, VIF1), `MSCAL`
  (`14h`), `MSCALF` (`15h`, VIF1), `MSCNT` (`17h`), `MPG` (`4Ah`, `NUM == 0` loads 2048 bytes).
- GIF PATH2: `DIRECT` (`50h`, VIF1) and `DIRECTHL` (`51h`, VIF1); `IMMEDIATE == 0` transfers 65,536
  quadwords; `DIRECTHL` stalls with `STAT.VGW` while PATH3 is in IMAGE mode.
- `UNPACK` (`60h..7Fh`): `S-32`/`S-16`/`S-8`, `V2-32`/`V2-16`/`V2-8` (replicating `[x, y]` into
  `[x, y, x, y]`), `V3-32`/`V3-16`/`V3-8` (`w = 0`), `V4-32`/`V4-16`/`V4-8`, and `V4-5` (16-bit 5:5:5:1
  expanded to `[r<<3, g<<3, b<<3, a<<7]`), with sign or zero extension (`IMMEDIATE` bit 14), VIF1 `TOPS`
  addition (`IMMEDIATE` bit 15), trailing 32-bit word alignment, `VIFn_CYCLE` (`WL == 0` contiguous filling
  write without cycle reset consuming input for cycles `< CL` and filling for cycles `>= CL`, `0 < WL <= CL`
  skipping write, `WL > CL` filling write including `CL == 0` zero-payload fills), `VIFn_MODE` (`0` normal, `1` offset `data + ROW`, `2` difference `ROW = data + ROW`, `3` write
  `data` and update `ROW = data`), and `VIFn_MASK` 2-bit per-lane codes per cycle (`0` DATA, `1` ROW, `2`
  COL, `3` write-protect; `ps2autotests` `97469ff`, `dma/vif/unpack.elf`, `dma/vif/stcycl.elf`,
  `dma/vif/stmod.elf`). While waiting for `UNPACK` payload on an empty FIFO, `STAT.VPS` reports `1`
  (`Waiting for data following command`).
- Interrupt bit (bit 31 of `CMD`): when `ERR.MII == 0`, sets `STAT.INT` and raises EE `VIF0`/`VIF1` IRQ
  after the command completes. For non-`MARK` commands, stalls with `STAT.VIS`, `STAT.VPS = 2`
  (`Decoding command`), and `STAT.FQC = 0` on the next non-`MARK`, non-padding-`NOP` command even when
  the DMAC has already transferred remaining quadwords of the packet into the VIF FIFO; `ps2-vif` retains
  those buffered quadwords internally so `FBRST.STC` resumes them cleanly and `dreq` enforces the 8- or
  16-quadword FIFO capacity. `MARK` with bit 31 set sets `STAT.INT` and `STAT.MRK` and raises the IRQ
  without stalling (`ps2autotests` `97469ff`, `dma/vif/intstall.elf`).
- Direct CPU FIFO writes: EE bus blocks `Vif0Fifo` (`10004000h`) and `Vif1Fifo` (`10005000h`) route to
  `Vif::fifo_device()` (`ps2autotests` `97469ff`, `dma/vif/basic.elf`).
- `FLUSHA` (`13h`, VIF1) and masked PATH3: `FLUSHA` waits for VU1 and any active GIF PATH1/PATH2/PATH3
  transfer, plus an unmasked queued PATH3 request. A queued PATH3 FIFO held behind `MSKPATH3(1)` or
  `GIF_MODE.M3R` does not hold `FLUSHA`, allowing a subsequent `MSKPATH3(0)` in the same VIF1 stream to
  unmask PATH3 (observable in *SSX 3* (`SLUS-20772`)).

**An example: VIF1 `DIRECTHL` during PATH3 IMAGE transfer.** DMA channel 1 pushes quadwords into VIF1's
16-quadword FIFO. VIF1 decodes `MSKPATH3` (emitting `SetPath3Mask(true)` to [the GIF](gif.md)) and then
reaches `DIRECTHL`. Because PATH3 is currently transferring in IMAGE mode, VIF1 sets `STAT.VGW` and stalls
without taking the FIFO quadwords; if channel 1 keeps writing, the FIFO fills to 16 quadwords and `dreq`
drops, stalling the DMAC. Once PATH3 leaves IMAGE mode, VIF1 resumes and streams the quadwords to PATH2.

## Not known yet

- `OFFSET` command wording discrepancy in ps2tek: "VIF Commands" says "BASE is set to TOPS", while "VIF I/O
  Registers" defines `STAT.DBF = 0` as `TOPS = BASE`; `ps2-vif` sets `TOPS = BASE` and clears `DBF`.
- Exact double-buffering swap timing (`ITOPS` to `ITOP`, `TOPS` to `TOP`, `DBF` toggle) on `MSCAL`/`MSCALF`/
  `MSCNT`, and exact cycle costs of VIF command decoding and unpacking.
- What `STAT.ER0` (DMAtag mismatch) checks (ps2tek notes "don't know what this means").
- Whether `STAT.FQC` also reads `0` during other stalls (`VSS`, `VFS`, `ER0`, `ER1`), and what `STAT.FQC`
  reads immediately after `FBRST.STC` cancels a `VIS` stall while buffered quadwords remain in the FIFO
  (neither ps2tek `1c91660` nor `ps2autotests` `97469ff` `dma/vif/intstall.elf` settles those cases; a
  hardware test reading `VIFn_STAT` across `FBRST.STC`, `FBRST.STP`, and `FBRST.FBK` would settle them).
- Hardware behavior when a `CHCR.TTE = 1` DMAtag arrives mid-`DIRECT`/`DIRECTHL` on an empty FIFO (not
  documented in ps2tek `1c91660`; a hardware test splitting a `DIRECT` transfer across two `CHCR.TTE = 1`
  tags and reading the resulting GIF PATH2 output would settle it).
