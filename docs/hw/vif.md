# The VIFs

VIF0 and VIF1 take data from DMA channels 0 and 1, unpack it into the vector units' memories and start their
programs (ps2tek, "Vector Interface (VIF)"). That VIF0 feeds VU0 and VIF1 feeds VU1 is implied there and not
said. VIF1 also sends to the GIF's PATH2 with `DIRECT` and `DIRECTHL` (ps2tek, "VIF Commands").
Crate: `ps2-vif`. **Not built yet.**

| Fact | Source |
|---|---|
| Registers: VIF0 from 10003800h, VIF1 from 10003C00h; `BASE`, `OFST`, `TOPS` and `TOP` are VIF1's only | ps2tek, "VIF I/O Registers" |
| The FIFO holds at most 8 quadwords on VIF0 and 16 on VIF1 (`STAT.FQC`) | ps2tek, "VIF I/O Registers" |
| `FLUSH`, `FLUSHA` and `MSCALF` are VIF1's only; `DIRECT` with a count of 0 means 65,536 quadwords | ps2tek, "VIF Commands" |
| `MSKPATH3` (06h) masks PATH3 from the next PATH3 data block | ps2tek, "GIF PATH3 Masking" |
| `DIRECTHL` waits while PATH3 is in image mode | ps2tek, "VIF Commands" |

A VIF is a `DmaPeer` to its channel: when its FIFO is full it takes fewer quadwords, which holds the channel up.

## Not known yet

- The FIFOs' addresses on the bus, which ps2tek does not give.
- How long unpacking takes.
