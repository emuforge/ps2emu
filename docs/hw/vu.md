# The vector units

VU0 and VU1, two vector processors at the Emotion Engine's clock (294.912 MHz; ps2tek, "VU Architecture").
VU0 is also the EE's COP2 in macro mode, and both run microprograms on their own in micro mode (ps2tek,
"EE Architecture", "Vector Unit (VU)"). Crate: `ps2-vu`.

## Registers and memories

| Part | Details | Source |
|---|---|---|
| Code and data memory | VU0: 4 KB code at 11000000h, 4 KB data at 11004000h; VU1: 16 KB code at 11008000h, 16 KB data at 1100C000h | ps2tek, "Memory Map", "VU Architecture" |
| Vector registers | `vf00` to `vf31`, four 32-bit floats `{x, y, z, w}`; `vf00` hardwired to `{0.0, 0.0, 0.0, 1.0}` | ps2tek, "VU Registers" |
| Integer registers | `vi00` to `vi15`, 16-bit; `vi00` hardwired to 0 | ps2tek, "VU Registers" |
| Special registers | `ACC` (4 x 32-bit float), `Q` (FDIV), `P` (EFU, VU1 only), `I` (upper `I`-bit load), `R` (23-bit LFSR RNG, `x^23 + x^5 + 1`), `TPC` (program counter, 8-byte instruction index), `CMSAR0`/`CMSAR1` | ps2tek, "VU Registers", "Upper Instructions", "VIF Commands"; `ps2autotests` (`97469ff`) `transfer.elf`, `random.elf` |
| MAC flags | 16-bit: `Ox..Ow` (15..12), `Ux..Uw` (11..8), `Sx..Sw` (7..4), `Zx..Zw` (3..0); 4-cycle pipeline delay; read-only via COP2 `vi17` | ps2tek, "VU Registers"; `ps2autotests` (`97469ff`) `transfer.elf` |
| Clip flags | 24-bit: four 6-bit entries `{-z, +z, -y, +y, -x, +x}` using strict `>`/`<` against `+/-|w|`; 4-cycle pipeline delay; full 24-bit R/W via COP2 `vi18`, low 12-bit read via `FCGET` | ps2tek, "VU Registers"; `ps2autotests` (`97469ff`) `transfer.elf`, `clip.elf` |
| Status flags | 12-bit: read-only current `Z, S, U, O, I, D` (bits 0..5) and writable sticky `ZS..DS` (bits 6..11, mask `0x0FC0`) via COP2 `vi16` | ps2tek, "VU Registers"; `ps2autotests` (`97469ff`) `transfer.elf` |

### COP2 control register map (`CFC2` / `CTC2`)

Verified against `ps2autotests` (`97469ff`) `cpu/vu0_macro/transfer.elf` and `cpu/vu0_macro/integer.elf`:

| `rd` | Register | `CFC2` read | `CTC2` write |
|---|---|---|---|
| `0` | `vi00` | Always `0` | Ignored |
| `1..=15` | `vi01..=vi15` | Zero-extended 16-bit (`0x0000..=0xFFFF`) | Low 16 bits |
| `16` | `Status` | 12-bit (`0x0FFF`) | Sticky bits `11..6` (`0x0FC0`) only; bits `5..0` preserved |
| `17` | `MAC` | 16-bit (`0xFFFF`) | Ignored (read-only) |
| `18` | `CLIP` | 24-bit (`0x00FF_FFFF`) | Low 24 bits |
| `19` | Reserved | `0x0000_2E30` (observed in `transfer.elf`) | Ignored |
| `20` | `R` | Low 23 bits (`0x007F_FFFF`) | Low 23 bits (mantissa with `0x3F80_0000` exponent on `RGET`/`RNEXT`) |
| `21` | `I` | Full 32-bit (sign-extended into EE GPR bits 63..32) | Full 32-bit |
| `22` | `Q` | Full 32-bit (sign-extended into EE GPR bits 63..32) | Full 32-bit |
| `23`, `25`, `30` | Reserved | `0` | Ignored |
| `24` | Reserved | `0x0000_0C0C` (observed in `transfer.elf`) | Ignored |
| `26` | `TPC` | VU0 `tpc >> 3` (64-bit instruction index) | Ignored (read-only) |
| `27` | `CMSAR0` | 16-bit instruction address (`0xFFFF`) | Low 16 bits (used by `VCALLMSR` as `cmsar0 * 8`) |
| `28` | `FBRST` | `0` | `RS0`/`FB0` (bits 0..1) on VU0; `RS1`/`FB1` (bits 8..9) queued for VU1 |
| `29` | `VPU-STAT` | Bit 0 = VU0 running (`VBS0`), bit 8 = VU1 running (`VBS1`) | Ignored (read-only) |
| `31` | `CMSAR1` | 16-bit instruction address (`0xFFFF`) | Low 16 bits |

### Floating-point format

The VUs use the PS2 single-precision float format (ps2tek, "EE COP1 Floating Point Format"):

- Denormals (exponent `0x00`) flush to signed zero on arithmetic.
- Exponent `0xFF` is a normal finite number (`+/- 2^128 * 1.mantissa`), not NaN or Infinity.
- Rounding is round-towards-zero.

## Pipelines and execution

Each micro-mode cycle fetches a 64-bit instruction pair: lower 32 bits for the lower pipeline and upper 32
bits for the upper pipeline (ps2tek, "VU Instruction Format and Decoding"). Bits 31..27 of the upper word
carry `I` (load lower word into `I`), `E` (end microprogram after one delay slot), `M` (VU0 only: release
`QMTC2.I`/`CTC2.I` interlock), `D` (debug break, halts and raises EE `VU0`/`VU1` IRQ) and `T` (debug halt).

| Pipeline | Latencies and stall rules | Source |
|---|---|---|
| FMAC | 6 stages; RAW hazard on `vf01..vf31` stalls up to 3 cycles per field; no hazard checks on `vf00`, `ACC`, `I`, `Q`, `P`, `R`; MAC and CLIP flags commit 4 cycles after issue | ps2tek, "VU Registers", "FMAC Pipeline" |
| Integer | 1-cycle latency via bypassing | ps2tek, "Integer Pipeline" |
| FDIV | `DIV` and `SQRT`: 7 cycles (max stall 6); `RSQRT`: 13 cycles (max stall 12); reading `Q` in flight returns the old `Q`; `WAITQ` stalls until done | ps2tek, "FDIV Pipeline" |
| EFU (VU1 only) | `ESADD` 11; `ERCPR`/`ESQRT`/`ESUM` 12; `ELENG`/`ERSADD`/`ERSQRT` 18; `ERLENG` 24; `ESIN` 29; `EEXP` 44; `EATAN*` 54; writeback is not hazard-checked (stall is 1 cycle shorter than FDIV); `WAITP` stalls | ps2tek, "EFU Pipeline" |
| `XGKICK` (VU1 only) | Streams GIF packets to PATH1 concurrently; a second `XGKICK` in flight causes the instruction after the second `XGKICK` to stall until the first PATH1 transfer finishes | ps2tek, "XGKICK Pipeline", "GIFtags" |

### How VU0, VU1, VIF and GIF talk

- The EE accesses VU0/VU1 code and data memories as bus devices (`VuCodeBus`, `VuDataBus`), catching the
  unit up to the access cycle first.
- VU0 acts as EE COP2 in macro mode (`ps2_types::cop2::Cop2` implemented by `Vu`): decodes `QMFC2`,
  `QMTC2`, `CFC2`, `CTC2`, `BC2F`/`T`/`FL`/`TL`, `VCALLMS`, `VCALLMSR`, and the COP2 `Special1`/`Special2`
  tables (ps2tek, "EE Instruction Decoding"), plus `LQC2` and `SQC2`.
- In micro mode, `decode_lower` decodes the `bit 31 = 1` (`bits 31..25 == 0x40`) Special1/Special2 lower
  instruction group directly from ps2tek's `COP2 Special1` and `COP2 Special2` tables (`IADD`, `ISUB`,
  `IADDI`, `IAND`, `IOR`, `MOVE`, `MR32`, `LQI`, `SQI`, `LQD`, `SQD`, `DIV`, `SQRT`, `RSQRT`, `WAITQ`,
  `MTIR`, `MFIR`, `ILWR`, `ISWR`, `RNEXT`, `RGET`, `RINIT`, `RXOR`, `NOP`).
- [The VIFs](vif.md) upload microprograms (`MPG`), unpack data (`UNPACK`), supply `ITOP`/`TOP`, and start
  execution (`MSCAL`/`MSCALF`/`MSCNT`).
- VU1 streams GIF packets to [the GIF](gif.md) PATH1 with `XGKICK` into a fixed-capacity plain-data staging
  queue.

### Micro-mode slices

In micro mode each unit implements `Timed` and runs in slices of `slice_cycles` (default 64, configurable).
Lazy catch-up matches single-cycle stepping (`lazy_matches_stepped`) identically for any slice length because
`catch_up` executes the same per-cycle pipeline model regardless of chunking. Slice length only bounds how
late an external observer sees an asynchronous side effect (such as a `D`/`T` interrupt line or microprogram
halt) when the core polls at `next_event()` deadlines without an intervening EE bus access: at most
`slice_cycles - 1` cycles after the event occurs.

## Not known yet

- **Micro-mode lower 32-bit binary encodings (`bits 31..25 != 0x40` and VU1-only extensions):** ps2tek
  (`1c91660`) has no lower-instruction opcode table for branches (`B`, `BAL`, `JR`, `JALR`, `IBEQ`, `IBNE`,
  `IBLTZ`, `IBGTZ`, `IBLEZ`, `IBGEZ`), offset loads/stores (`LQ`, `SQ`, `ILW`, `ISW`), unsigned integer
  immediates (`IADDIU`, `ISUBIU`), flag ops (`FCEQ`, `FCSET`, `FCAND`, `FCOR`, `FCGET`, `FSEQ`, `FSSET`,
  `FSAND`, `FSOR`, `FMEQ`, `FMAND`, `FMOR`), `XTOP`, `XITOP`, `XGKICK`, `MFP`, `WAITP`, or the 13 VU1 EFU
  instructions. `ps2-vu` implements all of these through typed `LowerOp` variants while `decode_lower`
  returns `LowerOp::Unknown` for unverified raw words until an approved public reference or black-box
  `ps2autotests` trace settles their bit encodings.
- **Operand subfield bit positions:** `dest` bit order within bits 24..21, `fsf`/`ftf` selector positions in
  Special2, `QMFC2.I`/`QMTC2.I` interlock bit position, and the exact hardware meaning of COP2 control
  register `vi24` (`0x0000_0C0C` observed in `transfer.elf`) are not explicitly drawn in ps2tek (`1c91660`);
  `ps2autotests` `vu/` would settle them. (`VIADDI`'s signed 5-bit immediate in bits `10..6`, `CFC2`/`CTC2`
  control registers `0..=31`, `TPC >> 3`, `IADDIU`/`ISUBIU` 15-bit immediates, and `FCGET` 12-bit readback
  are settled by `ps2autotests` `97469ff`.)
- **Floating-point and instruction edge cases:** the hardware round-towards-zero LSB quirk, overflow clamp
  value (`0x7FFF_FFFF` vs `0x7F7F_FFFF`), `U` vs `Z` flag interaction on non-zero underflow, `DIV`/`RSQRT`
  result bits on `0/0` or `x/0`, `MAX`/`MINI` tie-breaking on `+0.0` vs `-0.0`, `FTOI` overflow clamping,
  `MADD`/`MSUB` intermediate rounding, and EFU polynomial approximation ULPs (`EATAN` uses a hardware
  polynomial whose `-1.0` singularity and `0.0` residual appear in `efu.elf`); `ps2autotests` `vu/` will
  settle them. (`CLIP` strict `>`/`<` boundaries and the 23-bit `RNEXT` LFSR `x^23 + x^5 + 1` are settled by
  `ps2autotests` `97469ff` `clip.elf` and `random.elf`.)
- **Timing:** VU bus access cost in EE cycles, PATH1 quadwords-per-cycle rate, and the production slice
  length needed by commercial games (`ps2autotests` `vu/` and games will settle them).
