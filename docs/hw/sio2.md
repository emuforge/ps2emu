# SIO2

The serial interface to the controllers, memory cards and the multitap, on the I/O processor's bus. Crate:
`ps2-sio2`. **Not built yet.**

Registers: `SEND3` at 1F808200h (40h bytes), `SEND1` and `SEND2` at 1F808240h, `FIFOIN` 1F808260h, `FIFOOUT`
1F808264h, `CTRL` 1F808268h, `RECV1` to `RECV3` at 1F80826Ch, 1F808270h and 1F808274h (ps2tek, "I/O Maps",
"SIO2 Registers"). It moves data with the I/O processor's DMA channels 11 and 12 (`IopDmaPeer`) and raises its
SIO2 line.

## Not known yet

- How long a transfer takes, and the controllers' and memory cards' protocols: the SIO2 ticket will list what
  documents and tests they rest on.
