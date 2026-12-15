# The IPU

The image processing unit decodes MPEG pictures for the EE. Crate: `ps2-ipu`. **Not built yet.**

It takes the bit stream from DMA channel 4 (IPU_TO) and gives pictures to channel 3 (IPU_FROM), as a
`DmaPeer` to both, and raises the EE's IPU line. Registers: `IPU_CMD` 10002000h (64 bits), `IPU_CTRL`
10002010h, `IPU_BP` 10002020h, and the top of the bit stream at 10002030h (64 bits); the FIFOs at 10007000h
(out) and 10007010h (in) (ps2tek, "I/O Maps", "IPU I/O Registers"; that section names 10002030h `IPU_BP` too,
which "I/O Maps" does not).

## Not known yet

- Its commands and how long each takes: the IPU ticket will list what documents and tests it rests on.
