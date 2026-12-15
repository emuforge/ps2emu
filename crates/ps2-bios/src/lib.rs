//! Our own BIOS: the EE kernel, the I/O processor's kernel and the `rom0:`
//! modules that games load and call.
//!
//! It is written from public documents and from what games and test programs
//! are seen to do where they meet it, as `ATTRIBUTION.md` ("What the BIOS rests
//! on") and the harness's firmware guide say. The original is watched only at
//! its boundary with forge's `forge-firmware`, from an owner's own dump, in the
//! developer program, and never disassembled.
//!
//! Not designed yet: its design comes first, in `docs/hw/bios.md`. It has no
//! savestate section of its own; what it keeps is in the EE's and the I/O
//! processor's RAM.
#![forbid(unsafe_code)]
