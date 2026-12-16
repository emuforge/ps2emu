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
| Special registers | `ACC` (4 x 32-bit float), `Q` (FDIV), `P` (EFU, VU1 only), `I` (upper `I`-bit load), `R` (RNG), `TPC` (program counter) | ps2tek, "VU Registers", "Upper Instructions", "VIF Commands" |
| MAC flags | 16-bit: `Ox..Ow` (15..12), `Ux..Uw` (11..8), `Sx..Sw` (7..4), `Zx..Zw` (3..0); 4-cycle pipeline delay | ps2tek, "VU Registers" |
| Clip flags | 24-bit: four 6-bit entries `{-z, +z, -y, +y, -x, +x}`; 4-cycle pipeline delay | ps2tek, "VU Registers" |
| Status flags | 12-bit: current `Z, S, U, O, I, D` (bits 0..5) and sticky `ZS..DS` (bits 6..11) | ps2tek, "VU Registers" |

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
- VU0 acts as EE COP2 in macro mode (`Cop2` trait in `ps2-vu`, proposed for `ps2-types` after review with
  the EE Engineer): decodes `QMFC2`, `QMTC2`, `CFC2`, `CTC2`, `BC2F`/`T`/`FL`/`TL`, `VCALLMS`, `VCALLMSR`,
  and the COP2 `Special1`/`Special2` tables (ps2tek, "EE Instruction Decoding"), plus `LQC2` and `SQC2`.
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

- **Micro-mode lower 32-bit binary encodings:** ps2tek (`1c91660`) has no lower-instruction opcode table
  (branches, loads/stores, flag ops, `XGKICK`, `XITOP`, `XTOP`, EFU). `ps2-vu` executes these through typed
  `LowerOp` instructions while raw lower-word binary decoding returns `LowerOp::Unknown` until an approved
  public reference or `ps2autotests` `vu/` settles the bit encodings.
- **Operand subfield bit positions:** `dest` bit order within bits 24..21, `fsf`/`ftf` selector positions in
  Special2, `VIADDI` immediate width/position, `VCALLMS` immediate scaling, `QMFC2.I`/`QMTC2.I` interlock bit
  position, and `CFC2`/`CTC2` control register indices 16..31 are not explicitly drawn in ps2tek (`1c91660`);
  `ps2autotests` `vu/` would settle them.
- **Floating-point and instruction edge cases:** the hardware round-towards-zero LSB quirk, overflow clamp
  value (`0x7FFF_FFFF` vs `0x7F7F_FFFF`), `U` vs `Z` flag interaction on non-zero underflow, `DIV`/`RSQRT`
  result bits on `0/0` or `x/0`, `MAX`/`MINI` tie-breaking on `+0.0` vs `-0.0`, `CLIP` strict vs non-strict
  boundary at `+/-|w|`, `FTOI` overflow clamping, `MADD`/`MSUB` intermediate rounding, `RNEXT` 23-bit LFSR
  polynomial, and EFU polynomial approximation ULPs; `ps2autotests` `vu/` would settle them.
- **Timing:** VU bus access cost in EE cycles, PATH1 quadwords-per-cycle rate, and the production slice
  length needed by commercial games (`ps2autotests` `vu/` and games will settle them).
