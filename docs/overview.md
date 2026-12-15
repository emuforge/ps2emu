# PlayStation 2 games, with a BIOS of our own

ps2emu will play PlayStation 2 games from disc images. It has only just been started, and nothing runs yet:
[Status](status.md) says what works.

**There will be no console BIOS to supply.** Most emulators of this console ask the player for one. ps2emu is to
have its own, `ps2-bios`, written for it from what games are seen to do, so that your own game is the only file it
needs.

## Where it comes from

ps2emu is our own implementation, written from scratch in Rust from public documentation and tests. **It has no base:
it is not a port of any other emulator.** Our code is MPL-2.0. It is not called a clean room: AI agents write it with a
person, and what they learned in their training cannot be ruled out. [The credits](../ATTRIBUTION.md) have the whole
list, with licenses, and say which documents are used and with what caveats.

It will rest on the work of people who found out how this console works and wrote it down for everybody, and on
emuforge's own shared code: the PlayStation's processor from ps1emu, which the PlayStation 2 has again as its I/O
processor, and forge's discs, savestates, app and firmware tools.

If somebody is missing or something is wrong, please say so: that comes first.

## What we added

Nothing yet.
