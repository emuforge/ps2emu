# The CD and DVD drive

The drive and its controller, on the I/O processor's bus from `1F402004h`. Crate: `ps2-cdvd`; discs are read
through forge's `forge-disc` (with DVD-ROM and ECMA-167/OSTA UDF support added there).

## Implemented

- **Registers (`1F402004h`–`1F402018h`, `Device`):** N command (`1F402004h`), N status / N param FIFO (`1F402005h`),
  error (`1F402006h`), BREAK (`1F402007h`), `I_STAT` W1C (`1F402008h`), drive status (`1F40200Ah`), sticky status
  (`1F40200Bh`), disc type (`1F40200Fh`), S command (`1F402016h`), S status / S param FIFO (`1F402017h`), S result
  FIFO (`1F402018h`).
  - Note on ps2tek discrepancy: ps2tek's "I/O Maps" lists `1F402018h` as "S command params" and "CDVD S Commands"
    prose once says results are read from `1F402017h`, while "CDVD I/O Ports" defines `1F402017h` as S status (R) /
    S params (W) and `1F402018h` as S result (R). `ps2-cdvd` follows "CDVD I/O Ports".
- **N commands:** `00h NOP`, `01h NOPsync`, `02h Standby`, `03h Stop`, `04h Pause`, `05h Seek`, `06h ReadCd` (block
  sizes 2,048 / 2,328 / 2,340 bytes), `08h ReadDvd` (2,064-byte ECMA-267 Data Frame), `09h GetToc`, and `BREAK`.
- **S commands:** `03h:00h MechaconVersion`, `05h UpdateStickyFlags`, `08h ReadRTC` / `09h WriteRTC` (deterministic
  RTC driven strictly from `Cycle` and `EE_HZ`, never the host clock), `15h ForbidDVD` (forbids `DVDV` video reads
  only, never `PS2_DVD` game discs), `40h OpenConfig`, `41h ReadConfig`, `43h CloseConfig`.
- **DMA & IRQs:** delivers sector and TOC blocks to IOP DMA channel 3 (`IopDmaPeer`, `IopChannel::Cdvd`) from fixed
  buffers (no heap allocation while running), and raises `IopIrq::Cdvd`.
- **Timing & savestates:** implements `Timed` (`next_event` / `catch_up`, tested with `lazy_matches_stepped`) and
  savestate section `CDVD` v1 with pinned layout test.

## Sources

| Fact | Source |
|---|---|
| Register offsets, N/S command codes, status and `I_STAT` bits, disc type codes, `ReadDvd` 2,064-byte layout | ps2tek, "CDVD I/O Ports", "CDVD N Commands", "CDVD S Commands" |
| Block timing formula `(IOP_CLOCK * block_size) / read_speed`, CD 24x (`24 * 153,600` B/s), DVD 4x (`4 * 1,382,400` B/s), 333 ms spin-up, 166 ms Stop, 30 ms fast seek (`< 4371` CD / `< 14764` DVD), 100 ms full seek | ps2tek, "CDVD Reads and Seeks", "CDVD N Commands" (no hardware measurement cited; must be checked by tests/games) |
| CD sectors, Mode 1 / Mode 2 offsets, ISO 9660 PVD, DVD Data Frame (2,064 bytes, PSN `0x030000`, single/dual-layer capacities), UDF VRS/AVDP/VDS/FSD/FID/FE/EFE/CRC-ITU-T/CS0 | ECMA-130, ECMA-119, ECMA-267, ECMA-167 with OSTA UDF |

## Values resting on an emulator's description (not hardware)

The following constants in `ps2-cdvd` are named `EMULATOR_*` because ps2tek explicitly credits them to other emulators
rather than hardware measurements (`ATTRIBUTION.md`):

- `EMULATOR_CONTIGUOUS_DELTA_CD` (`8`) and `EMULATOR_CONTIGUOUS_DELTA_DVD` (`16`): contiguous-read seek threshold
  (ps2tek credits these values to another emulator rather than hardware).
- `EMULATOR_MECHACON_VERSION` (`00020603h`): SCMD `03h:00h` result (ps2tek credits this value to another emulator
  rather than hardware).
- `EMULATOR_FORBID_DVD_RESULT` (`0x05`): SCMD `15h` result (ps2tek credits this value to another emulator rather than
  hardware).
- `EMULATOR_OPEN_CONFIG_RESULT` (`0x00`): SCMD `40h` result (ps2tek credits this value to another emulator rather than
  hardware).

Each must be verified against hardware tests or game behaviour.

## Not known yet

- Exact hardware timings (spin-up, fast/full seek, Stop delay, contiguous-read threshold, per-sector transfer speed):
  ps2tek cites no measurement source; ps2autotests and games will check them.
- Exact byte layout of the 2,064-byte TOC returned by `09h GetToc` and the NVRAM configuration words returned by
  `41h ReadConfig`: a hardware test reading `sceCdGetToc` and `OpenConfig`/`ReadConfig` would settle them.
- Exact error codes reported in `1F402006h` and bus access costs in EE cycles.
