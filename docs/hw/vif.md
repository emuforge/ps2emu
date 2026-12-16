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
| `+060h` | `VIFn_NUM` | R | Untransferred data count in `MPG`/`UNPACK` (0..7) |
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
channel 0 or 1.

Supported commands (ps2tek, "VIF Commands", "VIF UNPACK"):

- Control and registers: `NOP` (`00h`), `STCYCL` (`01h`), `OFFSET` (`02h`, VIF1), `BASE` (`03h`, VIF1),
  `ITOP` (`04h`), `STMOD` (`05h`), `MSKPATH3` (`06h`, VIF1), `MARK` (`07h`), `STMASK` (`20h`), `STROW`
  (`30h`), `STCOL` (`31h`).
- Synchronization and VU execution: `FLUSHE` (`10h`), `FLUSH` (`11h`, VIF1), `FLUSHA` (`13h`, VIF1), `MSCAL`
  (`14h`), `MSCALF` (`15h`, VIF1), `MSCNT` (`17h`), `MPG` (`4Ah`, `NUM == 0` loads 2048 bytes).
- GIF PATH2: `DIRECT` (`50h`, VIF1) and `DIRECTHL` (`51h`, VIF1); `IMMEDIATE == 0` transfers 65,536
  quadwords; `DIRECTHL` stalls with `STAT.VGW` while PATH3 is in IMAGE mode.
- `UNPACK` (`60h..7Fh`): `S-32`/`S-16`/`S-8`, `V2-32`/`V2-16`/`V2-8`, `V3-32`/`V3-16`/`V3-8`,
  `V4-32`/`V4-16`/`V4-8` with sign or zero extension (`IMMEDIATE` bit 14), VIF1 `TOPS` addition
  (`IMMEDIATE` bit 15), and trailing 32-bit word alignment.
- Interrupt bit (bit 31 of `CMD`): when `ERR.MII == 0`, sets `STAT.INT`, raises EE `VIF0`/`VIF1` IRQ after
  the command completes, and stalls with `STAT.VIS` on the following command except `MARK`.

**An example: VIF1 `DIRECTHL` during PATH3 IMAGE transfer.** DMA channel 1 pushes quadwords into VIF1's
16-quadword FIFO. VIF1 decodes `MSKPATH3` (emitting `SetPath3Mask(true)` to [the GIF](gif.md)) and then
reaches `DIRECTHL`. Because PATH3 is currently transferring in IMAGE mode, VIF1 sets `STAT.VGW` and stalls
without taking the FIFO quadwords; if channel 1 keeps writing, the FIFO fills to 16 quadwords and `dreq`
drops, stalling the DMAC. Once PATH3 leaves IMAGE mode, VIF1 resumes and streams the quadwords to PATH2.

## Not known yet

- The VIF FIFOs' bus addresses on the EE map (not given by ps2tek `1c91660`).
- `UNPACK V4-5` (`6Fh`/`7Fh`) bitfield extraction (blank diagram in ps2tek `1c91660`); `S-8`/`V2-8`/
  `V3-8`/`V4-8` diagrams are also blank in ps2tek and need `ps2autotests` verification.
- `VIFn_CYCLE` (`CL` vs `WL`) skipping and filling write algorithms, `VIFn_MASK` 2-bit per-component mask
  codes, and `VIFn_MODE` addition decompression equations for modes 1 to 3 (named in ps2tek without bit
  definitions); a public VIF specification or `ps2autotests` would settle them.
- `OFFSET` command wording discrepancy in ps2tek: "VIF Commands" says "BASE is set to TOPS", while "VIF I/O
  Registers" defines `STAT.DBF = 0` as `TOPS = BASE`; `ps2-vif` sets `TOPS = BASE` and clears `DBF`.
- Exact double-buffering swap timing (`ITOPS` to `ITOP`, `TOPS` to `TOP`, `DBF` toggle) on `MSCAL`/`MSCALF`/
  `MSCNT`, and exact cycle costs of VIF command decoding and unpacking.
- What `STAT.ER0` (DMAtag mismatch) checks (ps2tek notes "don't know what this means").
