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
| Status flags | 12-bit: read-only current `Z, S, U, O, I, D` (bits 0..5) and writable sticky `ZS..DS` (bits 6..11, mask `0x0FC0`) via COP2 `vi16` or micro-mode `FSSET` (4-cycle pipeline delay alongside FMAC flag writeback) | ps2tek, "VU Registers"; `ps2autotests` (`97469ff`) `transfer.elf`; observed in Radiata Stories VU0 culling microprograms |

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
| `31` | `CMSAR1` | 16-bit instruction address (`0xFFFF`) | Low 16 bits; writing `CMSAR1` via `CTC2` starts VU1 at `cmsar1 * 8` (`ps2autotests` `97469ff` `vu/test_runner.cpp`) |

### Floating-point format

The VUs use the PS2 single-precision float format (ps2tek, "EE COP1 Floating Point Format"):

- Denormals (exponent `0x00`) flush to signed zero on arithmetic.
- Exponent `0xFF` is a normal finite number (`+/- 2^128 * 1.mantissa`), not NaN or Infinity.
- Rounding is round-towards-zero. FMAC addition uses a 1-guard-bit finite alignment shifter with no sticky
  borrow (`diff >= 25` shifts the smaller significand to zero), confirmed by `ps2autotests` (`97469ff`)
  `vu/games/triace.elf` (`0x4254_6666 + 0xB3E2_A618 == 0x4254_6666`) and `vu/lower/efu.elf`.
- The recompiler (`ps2-vu-jit`, `x86_64`) gives the interpreter's numbers. It truncates the smaller operand at
  the guard bit before a truncating sum. When operands or results reach exponent `0xFF`, it computes with
  smaller exponents (AVX2) or with `ps2_vu::float` (without AVX2, `DIV` and `SQRT`). `RSQRT` always uses
  `ps2_vu::float`, as its root is not rounded before the division.
  It does not report the `U` bits of the MAC flags. The `AArch64` backend still uses plain NEON sums and
  replaces exponent `0xFF` with `0x7F7F_FFFF`, so its last places and largest numbers differ. Compiled macro mode gives the same
  numbers and flags as the interpreter on x86-64, and has NEON's sums on AArch64.
- VU1 EFU operations use sequential PS2 float arithmetic (`ESUM`, `ESADD`), Hastings (1955) polynomial
  approximations (`EATAN`/`EATANxy`/`EATANxz` 8-term odd polynomial with `pi/4` added before `t^15`;
  `EEXP` 6-term `1/(1 + sum)^4` with `1.0` added before `x^6`; `ESIN` 5-term Sheet 16 odd polynomial in
  radians), a 49-bit radicand square root (`isqrt(m << 25)` RNE for even unbiased exponents, `isqrt(m << 24)`
  truncated for odd unbiased exponents, matching all 32 `ESQRT`/`ELENG` vectors).
- The EFU's multiplier has 13 radix-4 Booth rows, with the second factor recoded. A negative row is the
  complement, and its +1 stands in the free low columns of the next row. Full adders reduce the rows to two
  words, first rows 0 to 3, 5 to 8 and 9 to 12, and row 4 later. The last adder leaves out the low 9 columns of
  both words, so their carry is lost and a product can be one too low in its last place. This gives all 96
  results of `EATAN`, `EATANxy`, `EATANxz`, `EEXP`, `ESADD` and `ESIN` (`ps2autotests` `97469ff`,
  `vu/lower/efu.elf`). **It is inferred from those results, not documented.** Few of them depend on the lost
  carry, mostly 1.0 by a constant: exact for the fraction `FFFFF5h`, one too low for `84D7E7h` and `AAAAA4h`.
  Other trees give the same 96 results and differ in rare products: `3F90_0002h` by `3FB0_0002h` is
  `3FC6_0005h` here and `3FC6_0004h` in those. A console could tell.
- The EFU's divider makes 25 radix-2 digits of -1, 0 or 1, the first worth 1. The remainder is a sum word and a
  carry word. The top three bits of both are added: `000` with both next bits 0, and `111`, give the digit 0,
  other sums give the digit of their sign. This rule is in a public patent application of Toshiba (Gensoh
  Matsubara, EP 0717350 A2, Fig. 8). Three digits are made in a clock, two in the first and in the last. For a
  digit 0 the remainder's adder adds 0, while the words that the later digits of the same clock are chosen from
  stay as they are. A quotient of 1 or more leaves out the last digit. Nothing is corrected at the end, so a
  result is up to one unit in the last place away from the exact quotient, on either side.
  **The divider is a design chosen to fit the recorded results. It is not documented that the console has it.**
  The patent's rule with 25 digits, one a clock, gives 28 of the 31 different divisions by which `ERCPR`,
  `ERSADD`, `ERSQRT`, `ERLENG` and `EEXP` end in `vu/lower/efu.elf`. Four choices were made to fit all 31: the digits in a
  clock, where the first clock starts, what a digit 0 does to the remainder, and what it does to the words
  ahead. Other designs would fit too: some differ only in how a multiple is negated, and tables without a rule
  in a radix-4 divider can be made to fit. The quotients of `EATAN` and three of the EE FPU's
  (`cpu/ee_fpu/muldiv.elf`, `sqrt.elf`) were not used in the choice, and come out right. Two of
  those three are from `RSQRT`, and count only if it divides at once instead of multiplying by a reciprocal. When the four choices are
  made with 6 to 20 of the 31 results left out, 90 to 95 % of those left out come out right. A quotient rounded
  below 1 and truncated from 1 on gives 84 %. The kinds of design that this compares were chosen with all 31
  results known, so the 90 to 95 % are too high for a real prediction.

## Pipelines and execution

Each micro-mode cycle fetches a 64-bit instruction pair: lower 32 bits for the lower pipeline and upper 32
bits for the upper pipeline (ps2tek, "VU Instruction Format and Decoding"). Bits 31..27 of the upper word
carry `I` (load lower word into `I`), `E` (end microprogram after one delay slot), `M` (VU0 only: release
`QMTC2.I`/`CTC2.I` interlock), `D` (debug break, halts and raises EE `VU0`/`VU1` IRQ) and `T` (debug halt).

| Pipeline | Latencies and stall rules | Source |
|---|---|---|
| FMAC | 6 stages; RAW hazard on `vf01..vf31` stalls up to 3 cycles per field; no hazard checks on `vf00`, `ACC`, `I`, `Q`, `P`, `R`; MAC, CLIP, and `FSSET` sticky-Status writes commit 4 cycles after issue (`FSSET` applies after any same-cycle upper MAC/Status update while preserving current bits 5..0) | ps2tek, "VU Registers", "FMAC Pipeline"; observed in Radiata Stories VU0 culling microprograms |
| Integer | 1-cycle latency via bypassing; a conditional branch (`IBEQ`, `IBNE`, `IBLTZ`, `IBGTZ`, `IBLEZ`, `IBGEZ`) issuing on the immediately following cycle (with no intervening stall) after a non-flag integer write (`IADD`/`ISUB`/`IADDI`/`IADDIU`/`ISUBIU`/`IAND`/`IOR`/`LQI`/`LQD`/`SQI`/`SQD`/`ILW`/`ILWR`/`MTIR`/`XTOP`/`XITOP`) reads the register's pre-write value; flag-check ops (`FC*`, `FM*`, `FS*`) and `JR`/`JALR` are exempt | ps2tek, "Integer Pipeline"; observed in VU1 clipping microprograms (`LQD` followed immediately by `IBEQ`) |
| FDIV | `DIV` and `SQRT`: 7 cycles (max stall 6); `RSQRT`: 13 cycles (max stall 12); reading `Q` in flight returns the old `Q`; `WAITQ` stalls until done | ps2tek, "FDIV Pipeline" |
| EFU (VU1 only) | `ESADD` 11; `ERCPR`/`ESQRT`/`ESUM` 12; `ELENG`/`ERSADD`/`ERSQRT` 18; `ERLENG` 24; `ESIN` 29; `EEXP` 44; `EATAN*` 54; writeback is not hazard-checked (stall is 1 cycle shorter than FDIV); `WAITP` stalls | ps2tek, "EFU Pipeline" |
| `XGKICK` (VU1 only) | Streams GIF packets to PATH1 concurrently; a second `XGKICK` in flight causes the instruction after the second `XGKICK` to stall until the first PATH1 transfer finishes | ps2tek, "XGKICK Pipeline", "GIFtags" |

On x86-64 the recompiler works out the FMAC stalls when it compiles a block: a stalled cycle is an empty
slot of the block. Results still on their way at the end of a block delay the next one as a whole, by what
its first three pairs need, so a program in several blocks can end up to a few cycles off. A block
that ends in `JR` or `JALR` with such results has a table of the delay for each target. AArch64's recompiler has no such stalls.
There, `vu/lower/fdivdelay.elf` (24 lines, no stalls) and `vu/games/triace.elf` (1 line, plain NEON sums) differ in
compiled code, and `tools/autotests.py` knows both. Interpreted, they match the console.
Its compiled divisions do not set I and D in the status register either.

### How VU0, VU1, VIF and GIF talk

- `QMTC2.I` and `CTC2.I` wait while VU0 runs, until its program comes to a pair with the `M` bit or ends. One
  bit ends the wait of one instruction (ps2tek, "Upper Instructions"). A bit that comes before the instruction
  lets it pass at once; that is not in ps2tek, and is our reading.
- The EE accesses VU0/VU1 code and data memories as bus devices (`VuCodeBus`, `VuDataBus`), catching the
  unit up to the access cycle first.
- VU0 acts as EE COP2 in macro mode (`ps2_types::cop2::Cop2` implemented by `Vu`): decodes `QMFC2`,
  `QMTC2`, `CFC2`, `CTC2`, `BC2F`/`T`/`FL`/`TL`, `VCALLMS`, `VCALLMSR`, and the COP2 `Special1`/`Special2`
  tables (ps2tek, "EE Instruction Decoding"), plus `LQC2` and `SQC2`.
- In micro mode, `decode_lower` decodes both the `bit 31 = 1` (`bits 31..25 == 0x40`) Special1/Special2
  group (including VU micro/VU1 extensions `MFP`, `XTOP`, `XITOP`, `XGKICK`, `WAITP`, and all 13 EFU ops)
  and the `bits 31..25 != 0x40` group (`LQ`, `SQ`, `ILW`, `ISW`, `IADDIU`, `ISUBIU`, `FCEQ`, `FCSET`,
  `FCAND`, `FCOR`, `FCGET`, `FSEQ`, `FSSET`, `FSAND`, `FSOR`, `FMEQ`, `FMAND`, `FMOR`, `B`, `BAL`, `JR`,
  `JALR`, `IBEQ`, `IBNE`, `IBLTZ`, `IBGTZ`, `IBLEZ`, `IBGEZ`), verified against `ps2autotests` (`97469ff`)
  `tests/vu/assemble/{types.h,encoding.h,ops.cpp}`. `FSOR` performs a bitwise OR of the 12-bit Status
  register with `imm12` (`ps2autotests` `97469ff`, `vu/test_runner.cpp`).
- Operand subfield positions settled by `ps2autotests` (`97469ff`) `vu/assemble/{types.h,encoding.h}`:
  `dest` in bits `24..21` (`24=x, 23=y, 22=z, 21=w`), `fsf` in bits `22..21`, `ftf` in bits `24..23`,
  signed `SIMM11` in bits `10..0`, split `IMM15` as `(imm & 0x7FF) | ((imm & 0x7800) << 10)`, and `IMM24`
  in bits `23..0`.
- [The VIFs](vif.md) upload microprograms (`MPG`), unpack data (`UNPACK`), supply `ITOP`/`TOP`, and start
  execution (`MSCAL`/`MSCALF`/`MSCNT`).
- VU1 streams GIF packets to [the GIF](gif.md) PATH1 with `XGKICK` into a fixed-capacity plain-data staging
  queue.

### Micro-mode slices

In micro mode each unit implements `Timed` and runs in slices of `slice_cycles`. `ps2-core` sets their length
([What runs late](../architecture.md#what-runs-late-and-what-can-see-it)).
Lazy catch-up matches single-cycle stepping (`lazy_matches_stepped`) identically for any slice length because
`catch_up` executes the same per-cycle pipeline model regardless of chunking. Slice length only bounds how
late an external observer sees an asynchronous side effect (such as a `D`/`T` interrupt line or microprogram
halt) when the core polls at `next_event()` deadlines without an intervening EE bus access: at most
`slice_cycles - 1` cycles after the event occurs.

## Not known yet

- **Operand subfield and control register details:** `QMFC2.I`/`QMTC2.I` interlock bit position, `VCALLMS`
  immediate scaling, and the exact hardware meaning of COP2 control registers `vi19` (`0x0000_2E30`) and
  `vi24` (`0x0000_0C0C`) observed in `transfer.elf` are not explicitly drawn in ps2tek (`1c91660`);
  targeted hardware tests would settle them.
- **Floating-point and EFU edge cases:** the FMAC's overflow value (`0x7FFF_FFFF` here, which
  `cpu/ee_fpu/arithmetic.elf` shows for COP1 and `vu/lower/efu.elf` for the EFU), `U` vs `Z`
  flag interaction on non-zero underflow, `DIV`/`RSQRT` result bits on `0/0` or `x/0`, `MAX`/`MINI`
  tie-breaking on `+0.0` vs `-0.0`, `FTOI` overflow clamping, `MADD`/`MSUB` intermediate rounding, and
  whether the EFU's multiplier and divider are the console's: both are inferred from `efu.elf`, and more
  recorded reciprocals would tell.
- **Last place of the FDIV's results:** `DIV`, `SQRT` and `RSQRT` truncate here. That is a guess: every
  result that `vu/lower/fdivdelay.elf` recorded is a power of two. The EE FPU's do not always truncate
  (`cpu/ee_fpu/muldiv.elf`, `sqrt.elf`: 1.0 by `3FFF_FFFFh` is `3F00_0001h`).
- **Flag-set pipeline interaction (`FCSET`):** whether micro-mode `FCSET` is delayed through the 4-cycle
  flag pipeline or takes effect immediately relative to in-flight `CLIP` writes is not established by
  ps2tek (`1c91660`) or `ps2autotests` (`97469ff`). It is currently applied immediately on issue while
  in-flight `CLIP` writes commit on schedule; a targeted hardware test would settle it.
- **Timing:** VU bus access cost in EE cycles, PATH1 quadwords-per-cycle rate, and the production slice
  length needed by commercial games (`ps2autotests` `vu/` and games will settle them).
