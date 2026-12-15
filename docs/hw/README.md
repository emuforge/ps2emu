# The hardware

A page for each part of the PlayStation 2, and for our own BIOS. Each says what the part does, how ps2emu
emulates it, where its facts are from, and what is missing or not known. No part is built yet: each page has
what the interfaces between the parts fix, and grows with its part.

**ps2tek** is used at commit [`1c9166066c3ab9ad089a4d12088acaa9476df4b6`](https://github.com/psi-rockin/ps2tek/tree/1c9166066c3ab9ad089a4d12088acaa9476df4b6)
(2022-01-27), for facts only, under the caveat in [`ATTRIBUTION.md`](../../ATTRIBUTION.md#a-caveat-about-ps2tek).
Section names in quotes on these pages are ps2tek's.

- [The Emotion Engine](ee.md): the R5900 processor, its COP0 and COP1.
- [The EE's bus](bus.md): the memory map, the DMAC, the interrupt controller and the timers.
- [The vector units](vu.md): VU0 and VU1.
- [The VIFs](vif.md): VIF0 and VIF1.
- [The GIF](gif.md): the three paths to the GS.
- [The Graphics Synthesizer](gs.md): drawing and the display controller.
- [The IPU](ipu.md): MPEG pictures.
- [The I/O processor](iop.md): its memory, DMA, interrupts and timers.
- [The SIF](sif.md): between the EE and the I/O processor.
- [SPU2](spu2.md): sound.
- [The CD and DVD drive](cdvd.md).
- [SIO2](sio2.md): controllers and memory cards.
- [The BIOS](bios.md): our own, `ps2-bios`.
