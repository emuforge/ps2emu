# SIO2

The serial interface to the controllers, memory cards and the multitap, on the I/O processor's bus at
`1F808200h`. Crate: `ps2-sio2`.

## Implemented

- **Registers (`1F808200h`–`1F808280h`, `Device`):** `SEND3` (`1F808200h`, 16 words: port bits 0–1, real length
  bits 18–26; note ps2tek has a bit-width typo writing `18-24`, while 134-byte and 256-byte memory card `42h`/`43h`
  frames require the 9-bit `18-26` width matching bits `8-16`), `SEND1`/`SEND2` (`1F808240h`, 8 words), `FIFOIN`
  (`1F808260h`), `FIFOOUT` (`1F808264h`), `CTRL` (`1F808268h`: bit 0 start, bits 2–3 reset), `RECV1` (`1F80826Ch`:
  `1100h` connected, `1D100h` disconnected), `RECV2` (`1F808270h`: `0Fh`), `RECV3` (`1F808274h`), and `ISTAT`
  (`1F808280h`, W1C).
- **DMA & IRQs:** `Sio2InDma` (IOP DMA channel 11) feeds `FIFOIN`, `Sio2OutDma` (IOP DMA channel 12) drains
  `FIFOOUT` through `IopDmaPeer` with fixed 8,192-byte FIFOs (holding up to 16 `SEND3` descriptors at up to 512 B
  per DMA block, zero runtime heap allocation), raising `IopIrq::Sio2` on transfer completion. `execute_send3`
  supports both contiguous PIO packing and per-descriptor fixed-stride `SIO2in`/`SIO2out` DMA blocks (such as
  256-byte blocks in retail `XMCMAN` and 144-byte blocks in older `MCMAN`), while `start_transfer` defers execution
  while `SIO2in` DMA is mid-flight until `Sio2InDma::end()`.
- **DualShock / DualShock 2 controllers (`pad.rs`, peripheral `01h`):** digital (`41h`), analog (`73h`), DualShock 2
  analog+pressure (`79h`), and config mode (`F3h`); commands `41h` (Query Masked Mode), `42h` (Read Data), `43h`
  (Enter/Exit Config Mode), `44h` (Set Mode and Lock: `cmd[3] != 0` selects analog, `0` selects digital), `45h`
  (Query Model and Mode), `46h` (Query Act), `47h` (Query Comb), `4Ch` (Query Mode), `4Dh` (Vibration Toggle: small
  motor `00h` activates only when bit 0 is set, e.g. `01h` on DualShock 2 or `FFh` on DualShock 1, while even values
  such as `02h` keep it off; large motor `01h` uses full `00h`..`FFh` strength), and `4Fh` (Set Button Mask). In mode
  `79h`, digitally pressed buttons with a zero explicit analog pressure byte report full pressure (`FFh`), preserving
  any non-zero explicit analog pressure verbatim.
  - Note on ps2tek stick axis order: "SIO2 Standard Controllers" both duplicates the fourth label ("Analog right
    joystick, x-axis") and lists Y before X (`ry, rx, ly, lx`), whereas `pad.rs` emits `rx, ry, lx, ly`. The exact
    X/Y axis order needs verification against a pad test or hardware.
- **PS2 8 MB flash memory cards (`memcard.rs`, peripheral `81h`):** addressed by retail `SIO2MAN`/`XMCMAN` on `SEND3`
  ports `2` and `3` (mapped via `port & 1` to physical slots `0` and `1`, alongside ports `0` and `1`). Replies clock
  `FFh` during both byte 0 (`81h`) and byte 1 (opcode), placing `2Bh` ACK / payload starting at byte 2 (or after
  command arguments): `11h` Probe / `12h` Flush / `81h` End / `82h` Erase Block (4 B, `[FF, FF, 2B, term]`),
  `21h`/`22h`/`23h` Start Erase/Write/Read (9 B, `2B, term` at bytes 7..9), `26h` Get Specs (13 B: 512-byte page +
  16-byte ECC spare, 16 pages/erase block, 16,384 pages, XOR checksum `52h`), `27h` Set Terminator (5 B, `[FF, FF, FF, 2B, old]`),
  `28h` Get Terminator (5 B, `[FF, FF, 2B, term, 55]`), `42h` Write Data and `43h` Read Data (`size + 6` B,
  supporting both 128-byte single-page and 250-byte `FAh` multi-page chunks with XOR checksum; note ps2tek's table
  body has a typo `Command: 42` under `43h`), `BFh`/`F0h`/`F3h`/`F7h` detection/auth responses (5 B, `2B, term` at
  bytes 3..5), plus superblock formatting/parsing (`card_type` at `0x150` and `card_flags = 2Bh` at `0x151` with
  `CF_USE_ECC` set, 12-byte inverted Hamming ECC + 4×`FFh` spare bytes per formatted page, and automatic migration
  of legacy card images on load). Unknown or non-PS2 commands (such as PS1 card probe `81h 52h 00h`)
  leave the bus high (`FFh`) and return no ACK (`RECV1 = 1D100h`). Backing flash bytes are excluded from savestates
  so loading a savestate never loses saves.
- **Multitap (`multitap.rs`, peripheral `21h`):** slot-selection state scaffold; command bytes await a documented
  source (below).
- **Timing & savestates:** implements `Timed` (`next_event` / `catch_up`, tested with `lazy_matches_stepped`) and
  savestate section `SIO2` v2 with pinned layout test (backward-compatible loader for `SIO2` v1).

## Sources

| Fact | Source |
|---|---|
| Register map, `SEND3`/`CTRL`/`RECV1`–`RECV3`/`ISTAT`, peripheral IDs (`01h`, `21h`, `61h`, `81h`), `SIO2MAN` transfer flow | ps2tek, "I/O Maps", "SIO2 Registers" |
| DualShock / DualShock 2 header, mode bytes, commands `41h`–`4Dh` (and `4Fh` reference), button bits and pressure order | ps2tek, "SIO2 Controller Commands", "SIO2 Standard Controllers" |
| PS2 memory card geometry, commands `11h`–`F7h`, XOR checksums, superblock layout | ps2tek, "SIO2 PS2 Memcards", "SIO2 PS2 Memcard Filesystem" |

## Not known yet

- **Transfer duration (`CYCLES_PER_BYTE_PLACEHOLDER`):** ps2tek does not document SIO2 baud rate or transfer latency;
  currently uses 1 IOP cycle (8 EE cycles) per byte as a placeholder until a hardware timing test settles it.
- **Multitap (`21h`) subcommands:** ps2tek lists only peripheral byte `21h` and not its slot-selection command bytes.
- **Memory card `F0h AuthXorF0` (SECRMAN / MagicGate) algorithm:** marked TODO in ps2tek.
- **Controller `4Fh` exact reply bytes and `4Dh` rumble motor bit mapping:** ps2tek notes `4Dh` rumble mapping is
  unknown and mentions `4Fh` only by number.
- **`SEND1`/`SEND2` register semantics, `RECV3`, and `CTRL`/`ISTAT` upper bits.**
