# The BIOS

`ps2-bios` is our own BIOS: the EE kernel, the I/O processor's kernel and the `rom0:` modules that games load
and call. **Not designed yet;** its design comes first, on this page.

It rests on public documents and on what games and test programs are seen to do where they meet it
([`ATTRIBUTION.md`](../../ATTRIBUTION.md#what-the-bios-rests-on)). The original is watched only at its boundary,
with forge's `forge-firmware`, from an owner's own dump, in the developer program; it is never disassembled, and
none of its bytes are in the repository. ps2tek's BIOS chapter is used only for what games call and pass.

It sits in the ROM at 1FC00000h, which both processors see, and has no savestate section: what it keeps is in
their RAM.
