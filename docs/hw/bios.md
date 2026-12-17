# The BIOS

`ps2-bios` is our own PlayStation 2 firmware: the boot path, the Emotion Engine (EE) kernel and syscalls, the I/O processor (IOP) kernel and dynamic module loader, SIF command and RPC services, and the `rom0:` modules that games load and call. **Stage 3 P0/P1 + game-IRX IOP foundation implemented:** deterministic 4 MB `ROMDIR` ROM built from Rust source, shared `BFC00000h` EE/IOP boot path with IOP L1 I-cache enabled (`0xFFFE_0130` `IS1`), `IOPBOOT` -> `SYSMEM` (128 slots) -> `LOADCORE` (`v0103`, fast O(1) boot import linking) -> 20 boot-resident relocatable ELF32 MIPS I IRXs (including `SYSCLIB v0103`, `THREADMAN` `thbase v0102`/`thsemap v0101`, `VBLANK v0101`, `STDIO v0103`, `INTRMANI v0102`, `TIMEMANI v0103`, `CDVDMAN`, and `CDVDFSV`) -> `EESYNC` SIF sync, Stage 1/2/3 EE syscalls including cooperative strict-priority EE threads (`20h..26h`, `29h..3Ah`, `3Ch..3Eh`), semaphores (`40h..46h`), INTC/DMAC handler queues (`10h..13h`) with re-entrant `80000200h` dispatch and patched kernel INTC slots (`120h..12Fh` with Timer 3 unmasked at boot), config word (`4Ah`/`4Bh`), and SIF DMA/registers (`6Bh`, `76h..7Ah`), boot TLB with Scratchpad at index 0, `LOADCORE`/`MODLOAD` ELF32 MIPS relocations (`R_MIPS_32`, `R_MIPS_26`, `R_MIPS_HI16`, `R_MIPS_LO16`), `cdrom0:` ISO 9660 module loading (including extensionless `FOO.;1` matching `\FOO`), and `41C00000h`/`41E00000h` export/import stub patching, `SIFMAN`/`SIFCMD` (including `SIF_DMA_INT_O`/`SIF_DMA_ERT`, `80000003h` `SIF_CMD_RESET`, `10h`/`14h..16h` `sceSifRpcLoop` threaded RPC dispatch, and `17h` `sceSifGetOtherData` over `8000000Ch` `OTHER_DATA`), `LOADFILE` (`fno=00h`/`FFh`), `FILEIO` (`80000001h` `fno=3` `write(fd=1/2)` -> `IOMAN 07h` -> host-observable read-only IOP TTY ring), and 8 `rom0:` device/service IRXs (`SIO2MAN`, `PADMAN`, `MCMAN`, `MCSERV`, `CDVDMAN`, `CDVDFSV`, `LIBSD v0105`, `SDRDRV`) driving real `ps2-sio2`, `ps2-cdvd`, and `ps2-spu2` hardware, canonical `SYSTEM.CNF` parser, and `apps/ps2emu-dev --features firmware` (`Watched` + `compare`). Remaining Stage 3 work (full `UDNL`/`IOPRP` disc module replacement, standalone `OSDSYS` disc/ELF launcher, remaining `THREADMAN` tables `thevent`/`thmsgbx`/`thfpool`/`thvpool`, and EE/IOP kernel edge cases) is added next, one finding per call ([Roadmap](../../ROADMAP.md), milestone 4).

It rests on public documentation and on what games and test programs are seen to do at the boundary ([`ATTRIBUTION.md`](../../ATTRIBUTION.md#what-the-bios-rests-on)). `ps2tek` (pinned in [the hardware index](README.md), under [its caveat](../../ATTRIBUTION.md#a-caveat-about-ps2tek)) is used only for facts at the boundary: what games and game-loaded modules call, pass, and observe, and never as a description of the original's code. Because EE syscalls dispatch by `$v1` number and IOP modules link by numeric export index rather than symbol strings, and `ps2tek` notes that its function names come from unstripped game modules or are made up (for example in `DMACMAN`), our code identifies calls by hex number and our own names; literal strings are used only where the boundary matches them directly (`ROMDIR` entry names, `IOMAN` device names, and IOP export-table names). The original BIOS is watched only at its boundary on an owner's machine through forge's `forge-firmware`, behind a developer switch that is off by default; it is never disassembled, and no dump name, hash, path, or byte goes into this repository. Everything not settled by public documentation is marked **not known**, with what will settle it.

## Design shape and state placement

- **One 4 MB ROM image at physical `1FC00000h`.** Both processors see the same 4 MB ROM at `1FC00000h` (`9FC00000h` cached and `BFC00000h` uncached on the EE; `ps2tek`, "Memory Map", "BIOS Boot Process"). `ps2-bus` holds the read-only image produced by `ps2-bios` at `Region::Rom`, and `ps2-iop` reads the same ROM bytes.
- **Built from Rust source, with no `unsafe` and no runtime allocation.** `ps2-bios` assembles the 4 MB ROM image deterministically at startup from Rust source (R5900 code for EE reset and the EE kernel, R3000A code for IOP reset, `IOPBOOT`, core IOP kernel modules, and on-demand `rom0:` IRX modules, plus `ROMDIR`, `EXTINFO`, and `ROMVER`). There are no opaque byte blobs and no generated tables without their generators.
- **No savestate section of its own.** All mutable firmware state lives in EE main RAM (`00000000h` to `000FFFFFh`, the first 1 MB reserved for the EE kernel; `ps2tek`, "Memory Map") and IOP RAM (`00000000h` to `001FFFFFh`; `ps2tek`, "Memory Map"), which `EBUS` and `IOP ` already save ([savestates](../savestates.md)). The ROM is read-only and is not saved.
- **Why real MIPS code rather than host-only traps:**
  1. Keeps `ps2-bios` stateless outside processor RAM, matching [the architecture](../architecture.md#pictures-sound-and-savestates) and [savestates](../savestates.md).
  2. Lets games' own custom IRX modules and disc `IOPRP` update images dynamically link against our IOP modules through standard `LOADCORE` jump patching, and lets disc-updated modules replace ours on IOP reboot.
  3. Lets games' EE kernel patches (syscall table patching via `74h`, patch code written to `80076000h` and `00082000h`, custom interrupt and DMAC handlers) execute unmodified on `ps2-ee`.
  4. Keeps our firmware directly comparable against an owner's dump at the CPU, RAM, and port boundary through `forge-firmware`.
- **No per-game hacks and no retail PC traps.** `ps2-bios` never recognises a game. In particular, `ps2tek` ("IOP Console") lists specific IOP RAM PCs for console printing; `ps2-bios` does not use them and routes debug output through `KPUTCHAR` (`1000F180h`, [the EE's bus](bus.md)) on the EE and `SYSMEM` export `0Eh` or `IOMAN` TTY on the IOP.

## ROM layout and boot path

### The `ROMDIR` directory

Both `rom0:` in the 4 MB BIOS ROM and disc-based IOP update images (`IOPRP*.IMG`) store files in a flat `ROMDIR` directory (`ps2tek`, "BIOS File Structure", "BIOS IOP REBOOT"):

- Readers locate `ROMDIR` by finding the first `"RESET"` entry in the image.
- Each directory entry is 16 bytes: a 10-byte null-terminated file name, a 2-byte `ext_info_size` giving the length of the file's record in `EXTINFO`, and a 4-byte `file_size`.
- A file's byte offset in the image is the sum of the `file_size` fields of all earlier entries (`ps2tek`, "BIOS File Structure"). Whether non-16-byte-aligned sizes are rounded up to 16 bytes, and whether readers stop at `ROMDIR`'s `file_size` or at a zero-filled terminator entry, are **not known**; our own ROM pads every file to a 16-byte boundary, sets `ROMDIR`'s `file_size`, and appends a zero terminator entry, while testing against `IOPRP` images will settle what `ROMDRV` and `UDNL` must accept.

Our ROM image contains `RESET`, `ROMDIR`, `EXTINFO`, `ROMVER` (16 bytes; exact byte layout is **not known**), the EE kernel image, our minimal disc and ELF launcher (filling the role of `EELOAD` and `rom0:OSDSYS`, with no console-maker logo or browser), `IOPBOOT`, `IOPBTCONF`, `IOPBTCON2`, `UDNL`, and our `rom0:` IOP modules.

### Shared reset vector (`BFC00000h`)

On reset, both the EE and the IOP start at `BFC00000h` with bootstrap exception vectors enabled (`COP0.Status.BEV = 1` for level-1 exceptions and `COP0.Status.DEV = 1` for level-2 exceptions on the EE; MIPS III/IV manuals, `ps2tek`, "EE COP0 Exception Handling", "BIOS Boot Process"). `RESET` reads `COP0.PRId` (register 15):

- `PRId >= 59h` takes the EE boot path.
- Otherwise it takes the IOP boot path (`ps2tek`, "BIOS Boot Process").

### EE boot sequence

Facts from `ps2tek` ("Memory Map", "BIOS Boot Process", "EE COP0 Exception Handling", "EE COP0 Memory Management", "SIF Registers", "EE Timers"):

1. Perform basic hardware reset and memory-controller setup. The exact memory-controller handshake is **not known** ([the EE's bus](bus.md#not-known-yet)).
2. Copy the EE kernel image from ROM into KSEG0 main RAM starting at `80000000h`, placing the normal exception vectors at `80000000h`, `80000080h`, `80000100h`, `80000180h`, and `80000200h`, then jump to `80001000h` and clear `COP0.Status.BEV` and `COP0.Status.DEV`.
3. Install the initial EE TLB mappings: leave addresses near zero unmapped so null dereferences fault, map user main RAM cached (`00000000h` region, with the first 1 MB reserved for kernel), uncached (`20000000h`), and uncached accelerated (`30100000h`, 31 MB), and map the 16 KB scratchpad (`70000000h` with the TLB scratchpad bit). The exact 48-entry boot TLB layout is **not known** and will be checked with a test program reading `TLBR`.
4. Install the idle thread (`EENULL`) at `00081FC0h` (`ps2tek`, "BIOS Boot Process"), initialize kernel thread, semaphore, INTC, and DMAC handler tables, and set up Timer 3 (reserved for the BIOS; `ps2tek`, "EE Timers").
5. Initialize SIF DMA and synchronize with the IOP through `MSCOM`, `SMCOM`, `MSFLG`, and `SMFLG` (`10000h` for SIF DMA/hardware initialized, `20000h` for SIFCMD initialized, `40000h` for IOP boot complete; `ps2tek`, "SIF Registers", "BIOS IOP EESYNC").
6. Enter our minimal launcher (`rom0:OSDSYS`): read `SYSTEM.CNF` from the disc via `CDVD` (using ECMA-119 ISO 9660 and ECMA-167/OSTA UDF) to locate the boot executable, or take a sideloaded ELF in `ps2emu-dev`, and launch it through syscall `06h` or `07h`.

### IOP boot sequence and IOP reboot (`UDNL`)

Facts from `ps2tek` ("BIOS Boot Process", "BIOS IOP IOPBOOT", "BIOS IOP LOADCORE", "BIOS IOP REBOOT", "BIOS IOP MODLOAD", "BIOS IOP EESYNC"):

1. On reset (`PRId < 59h`), IOP hardware registers are initialized and control passes to `IOPBOOT` with `(ram_size, boot_info, udnl_cmd, unk)` where `ram_size` is in megabytes (2 MB).
2. `IOPBOOT` searches `ROMDIR` for `IOPBTCON<x>` (where `<x>` comes from `boot_info`, falling back to `IOPBTCONF`), parses `@<addr>` (kernel start address, e.g. `@800`), `!addr <fn>`, `!include <name>`, `#` comments, and module names, loads `SYSMEM` and `LOADCORE` on 256-byte boundaries, and jumps to `LOADCORE` export `00h` with `lc_params*`.
3. `LOADCORE` initializes the export/import linker, loads and starts each boot module in order (from `EXCEPMAN` through `EESYNC`), runs registered post-boot callbacks (including `EESYNC`, which sets `SMFLG` bit `40000h`), and enters an idle loop.
4. **IOP reboot:** Games routinely reboot the IOP with a disc `IOPRP*.IMG` image to replace `rom0:` drivers with newer disc modules. The EE sends SIF command `80000003h` with an argument string of the form `"rom0:UDNL [last image]..[first image] [-v]"`. `REBOOT` calls `MODLOAD` export `04h`, which tears down module libraries and jumps back to `IOPBOOT`. `IOPBOOT` loads `IOPBTCON2`; when `MODLOAD` restarts, it checks boot mode 4 and installs a `LOADCORE` post-boot callback that runs `UDNL`. `UDNL` scans the supplied `IOPRP` `ROMDIR` images, selects the newest version of each module across the images and `rom0:`, and bootstraps `SYSMEM` and `LOADCORE` again with `IOPBTCONF`.

### PlayStation compatibility mode boundary

PlayStation mode is outside Milestone 4 stage 1. On a PlayStation disc, the IOP runs at 33.8688 MHz (`Domain::IOP_PS1`), SPU2 runs at 44.1 kHz, and `RESET` selects `TBIN` if `COP0.PRId < 0Fh` or `1F801570h` bit 3 is set (`ps2tek`, "BIOS PlayStation Compatibility"; which condition holds after a PS2-to-PS1 transition, and whether `SIF_CTRL` bit 19 asserts IOP reset, are **not known**). No retail `PS1DRV` hack database is used.

## The EE kernel and syscalls

### Exception vectors and calling convention

When user code executes `SYSCALL`, the EE sets `COP0.Cause.ExcCode = 08h`, sets `COP0.Status.EXL = 1`, records the return address in `COP0.EPC` (or `PC - 4` with `Cause.BD = 1` in a branch delay slot), and jumps to `80000180h` (`ps2tek`, "EE COP0 Exception Handling", "BIOS EE Syscalls").

| Vector (normal) | Vector (bootstrap) | Level | Purpose | Source |
|---|---|---|---|---|
| `80000000h` | `BFC00200h` | 1 | TLB Refill | `ps2tek`, "EE COP0 Exception Handling" |
| `80000080h` | `BFC00280h` | 2 | Performance Counter | `ps2tek`, "EE COP0 Exception Handling" |
| `80000100h` | `BFC00300h` | 2 | Debug | `ps2tek`, "EE COP0 Exception Handling" |
| `80000180h` | `BFC00380h` | 1 | Common exceptions (including `SYSCALL`) | `ps2tek`, "EE COP0 Exception Handling" |
| `80000200h` | `BFC00400h` | 1 | Interrupts (`INT0` INTC, `INT1` DMAC, `INT5` COP0 timer) | `ps2tek`, "EE COP0 Exception Handling" |

Syscall dispatch reads the signed syscall number from `$v1` (`ps2tek`, "BIOS EE Syscalls"; MIPS calling convention places arguments in `$a0` to `$a3` and return values in `$v0`):

- **Positive `$v1`:** switches to the kernel stack, looks up entry `v1` in the in-RAM syscall pointer table, and may reschedule threads before `ERET`.
- **Negative `$v1`:** runs on the current thread's stack without rescheduling (used for interrupt-context calls from handlers).

### Cooperative threads and semaphores

Facts from `ps2tek` ("BIOS EE Threading"):

- Cooperative, strict-priority scheduler supporting up to 256 threads, up to 256 semaphores, and 128 priority levels (`0` is highest; lower-priority threads never run while a higher-priority thread is ready).
- Thread states exposed at the boundary (`30h`/`31h`): `01h` (RUN), `02h` (READY), `04h` (WAIT), `08h` (SUSPEND), `0Ch` (WAITSUSPEND), and `10h` (DORMANT).
- Boundary structures passed by games: thread parameter block (status, entry function, stack base, stack size, `gp`, initial priority, current priority, `attr`, `option`) and semaphore parameter block (count, max count, initial count, waiting thread count, `attr`, `option`).
- Rescheduling runs only on syscalls. When a thread yields or blocks, its CPU context (128-bit GPRs, `HI`/`LO`/`HI1`/`LO1`, `SA`, `FCR`, and 32 FPRs) is saved on its user stack. Interrupt handlers save GPRs into a kernel buffer so interrupts do not disturb the active thread's stack.
- Internal kernel tables (thread control blocks and semaphore nodes) live in our kernel RAM region (`00000000h` to `000FFFFFh`); their internal layout is ours unless a game is shown at the boundary to inspect a specific address.

### EE syscall boundary catalog

Every syscall below is identified by its hex number from `ps2tek` ("BIOS EE Syscalls") and implemented only as tests or games require it:

| Numbers | Group | Boundary contract (`ps2tek`, "BIOS EE Syscalls") |
|---|---|---|
| `01h` | Subsystem reset | Resets EE parts selected by bitmask (bit 0 DMAC, 1 VU1, 2 VIF1, 3 GIF, 4 VU0, 5 VIF0, 6 IPU); always resets INTC |
| `02h` | GS CRT setup | Initializes the GS PCRTC from `(interlaced, display_mode, frame)` |
| `04h`, `06h`, `07h`, `7Bh` | Program execution | `04h` exits to `rom0:OSDSYS` (`argc = 1`, `"BootBrowser"`); `7Bh` launches `rom0:OSDSYS` with `(argc, argv)` (our minimal launcher, or clean exit in headless dev mode); `06h` loads an ELF and clears kernel state (never returns); `07h` clears kernel state, creates a priority-0 main thread at `(entry, gp)`, and starts it (never returns) |
| `05h` | Exception epilogue | Returns from a kernel exception handler to user code |
| `10h` to `13h` | INTC and DMAC handlers | `10h`/`11h` add or remove an `INTC` handler queued by cause (`next == 0` head, `next == -1` tail; `arg`/`flag` use **not known**); `12h`/`13h` do the same for `DMAC` (`INT1`) |
| `14h` to `17h` | Interrupt masks | `14h`/`15h` enable or disable a bit in `INTC_MASK` and report whether it changed; `16h`/`17h` do the same for `D_STAT`'s mask |
| `20h` to `26h` | Thread lifecycle | `20h` creates a DORMANT thread (uses entry, initial priority, stack, stack size, `gp`; inherits parent heap); `21h` deletes a DORMANT non-current thread; `22h` starts a DORMANT thread (reschedules); `23h`/`24h` exit (and delete) current thread; `25h`/`26h` terminate a thread (`26h` does not reschedule, returns `-1` on failure) |
| `29h` to `3Bh` | Thread scheduling and sleep | `29h`/`2Ah` change priority (`id == 0` is current; fails if DORMANT; `2Ah` returns old priority or `-1`); `2Bh`/`2Ch` rotate a priority's ready queue; `2Dh`/`2Eh` release a waiting thread; `2Fh` returns current thread ID; `30h`/`31h` fill thread parameter block; `32h` sleeps current thread (or decrements `wakeup_count`); `33h`/`34h` wake a thread; `35h`/`36h` cancel and return `wakeup_count`; `37h`/`38h` suspend a thread (`ps2tek` notes `37h` does not reschedule the current thread, to be checked by test); `39h`/`3Ah` resume a thread; `3Bh` join thread (semantics **not known**) |
| `3Ch` to `3Eh` | Main stack and heap | `3Ch` sets up main thread stack from `(gp, stack, stack_size, args, root)` (`stack == -1` uses `RDRAM_END - stack_size`, else `stack + stack_size`); `3Dh` sets up heap (`heap == -1` ends at stack pointer, else `heap + heap_size`); `3Eh` returns heap base |
| `40h` to `46h` | Semaphores | `40h` creates; `41h` deletes (reschedules, releasing or suspending waiters); `42h`/`43h` signal (`43h` does not reschedule and returns `-2` when releasing a waiting thread, `-1` on error); `44h` waits; `45h`/`46h` poll |
| `64h` | Cache maintenance | Mode `0` writeback+invalidate D-cache, `1` invalidate D-cache, `2` invalidate I-cache, other invalidate both |
| `70h`, `71h`, `73h` | GS interrupt helpers | `70h`/`71h` read and write `GS_IMR`; `73h` registers two pointers updated by the default VSync handler (sets `*vsync_occurred = 1` when non-NULL, and `*csr_out = GS_CSR` when both are non-NULL) |
| `74h` | Syscall patching | Replaces a syscall table entry at `index` with `address` without bounds checking |
| `76h` to `78h` | Low-level SIF DMA | `76h` queries transfer status (`>0` queued, `0` active, `<0` done); `77h` queues an array of `SifDmaTransfer { src, dest, size, attr }` on SIF1 and returns an ID; `78h` arms SIF0 destination chain (`QWC = 0`, `CHCR = 184h`) |
| `7Dh` to `7Fh` | Console info and mode | `7Dh` enters PS1 mode; `7Eh` returns machine type (value **not known**); `7Fh` returns RDRAM size in bytes (32 MB) |

### Game-installed EE kernel patches

Before entering `main()`, games commonly apply two workarounds (`ps2tek`, "BIOS EE Patches"):

- **Alarm and Timer 3 patch:** A game calls syscall `74h` to install a temporary kernel-mode copy routine at syscall `5Ah`, uses `5Ah` to copy patch code to `80076000h` (and test programs in `ps2autotests` also copy `55h..5Bh` TLB/kernel patch handlers to `80075000h`) and `EENULL` to `00082000h`, installs alarm syscalls `FCh` to `FFh`, and writes out-of-bounds index `12Ch` to patch the Timer 3 (`INTC` line 12) interrupt handler. Our EE kernel memory map keeps `80038000h` to `8007FFFFh` and `00081FC0h` to `00082FFFh` free of our own kernel code and tables (our Stage 3 kernel tables end at `80037FFFh`), unmasks `INTC_MASK` bit 12 (`Timer3`) at boot, clears `EE_SYSCALL_TABLE_ADDR + 120h*4..130h*4`, and dispatches any non-zero patched INTC slot `120h + cause` on `INT0`.
- **Interrupt-context threading workaround:** Games create a high-priority "top thread" to redirect non-rescheduling interrupt-context calls (`2Ch`, `34h`, `38h`) to their rescheduling counterparts when targeting the currently running thread or its priority. Our kernel supports this cleanly through standard cooperative priority scheduling.

## The IOP kernel and module loader

### IRX dynamic linking (`LOADCORE`)

Unlike the EE, the IOP kernel is split into relocatable ELF modules (IRX) linked by numeric export index rather than symbol strings (`ps2tek`, "BIOS", "BIOS IOP Module Linking", "BIOS IOP LOADCORE"):

- **Export table:** magic `41C00000h`, internal `next` pointer, 16-bit `version` (major/minor, e.g. `0101h` = 1.01), 16-bit `mode` (meaning **not known**), 8-byte null-terminated library name, followed by an array of function pointers (index `00h` is module start, `02h` is shutdown where present, `04h` upward are library functions).
- **Import table:** magic `41E00000h`, internal `next` pointer, `version`, `mode`, 8-byte name, followed by `(jr $ra; addiu $zero, $zero, X)` stub pairs where `X` is the export index.
- **Patching:** when `LOADCORE` links an importing module against a registered export table of the same name, it replaces each stub's `jr $ra` with `j target` pointing to export `X`.
- **Re-registration (`LOADCORE` export `06h`):** registering a table with a new major version keeps both; registering a higher minor version replaces the older table and updates all linked imports; an equal or lower minor version fails.

The exact IRX ELF header extensions and relocation record types, as well as the exact 8-byte export-table name strings beyond `"intrman"` and `"timrman"`, are **not known** from our current allowed documents (see [Not known yet](#not-known-yet)).

### Boot-resident IOP kernel modules

Loaded in order from `IOPBTCONF` (`ps2tek`, "BIOS List of IOP Modules", "BIOS IOP IOPBOOT", and individual module sections):

| Module (documented export table names) | Export indices documented | Responsibility at the boundary |
|---|---|---|
| `SYSMEM` | `00h`, `04h` to `0Ah`, `0Eh`, `0Fh` | 256-byte-aligned IOP RAM block allocator (mode 0 first-fit, 1 last-fit, 2 fixed-address; bit 31 flags free blocks in `09h`/`0Ah`) and kernel printf hook (`0Eh`/`0Fh`) |
| `LOADCORE` | `00h`, `04h` to `07h`, `0Ah` to `0Dh`, `14h` | Module loader/linker, I/D-cache flush (`04h`/`05h`), export registry, boot-mode flags, and post-boot callbacks (`14h`) |
| `EXCEPMAN` | `04h` to `08h` | Installs IOP RAM exception vectors at `00000040h` and `00000080h`; registers prioritized and default handlers |
| `INTRMANI` (`"intrman"`) | `04h` to `09h`, `0Eh` to `12h`, `17h` to `19h` | Installs default IRQ/syscall dispatch; registers and masks IOP IRQ handlers; CPU interrupt suspend/resume; kernel-mode invoke (`INTRMANP` also appears in `IOPBTCONF`; purpose **not known**) |
| `SSBUSC` | `04h` to `11h` | Subsystem bus delay and base-address configuration (exact hardware effects **not known**) |
| `DMACMAN` | `04h` to `0Bh`, `0Eh` to `17h`, `1Ch`, `20h` to `23h` | IOP DMA channel register access and transfer startup (`ps2tek` notes its names for this module are made up; `12h`/`13h` reference `DPCR3`, whose hardware role is **not known**) |
| `TIMEMANI` (`"timrman"`) | `04h` to `10h` (`14h` to `18h` in newer disc modules) | Hardware timer allocation, mode, counter, compare, hold, and IRQ code lookup (`TIMEMANP` also appears in `IOPBTCONF`; purpose **not known**) |
| `SYSCLIB` | `04h` to `2Bh` | Standard C memory, string, `setjmp`/`longjmp`, character classification, and formatted string helpers used by game IRXs |
| `HEAPLIB` | `04h` to `08h` | General-purpose heap allocator built over `SYSMEM` |
| `THREADMAN` (six export tables: basic threading, event flags, semaphores, message boxes, fixed pools, variable pools) | `04h` to `29h` (threads/alarms/clock); `04h` to `0Eh` (event flags); `04h` to `0Ch` (semaphores, message boxes, fixed/variable pools) | Cooperative IOP threads, delays/alarms, system clock, event flags, semaphores, message boxes, and fixed/variable memory pools (exact scheduler algorithm, export-table strings, and struct layouts **not known**) |
| `VBLANK` | `04h` to `09h` | VBlank wait helpers and start/end handler registration |
| `IOMAN` | `04h` to `15h` (`17h` to `22h` in newer disc modules) | Device driver registry (`14h`/`15h`) and file/directory I/O (`open`, `close`, `read`, `write`, `lseek`, `ioctl`, `dopen`, `dread`, `getstat`, `format`) plus stub TTY |
| `MODLOAD` | `04h` to `0Dh` | Loads and starts IRX modules from path or memory buffer, runs reboot (`04h`), and registers `SECRMAN` callbacks (`0Ch`/`0Dh`) |
| `ROMDRV` | none | Registers `"rom0"` (and `"rom1"`, not emulated) drivers with `IOMAN`, serving files from `ROMDIR` |
| `STDIO` | `04h` to `0Eh` | Formatted console and descriptor I/O over `IOMAN` |
| `EECONF`, `IGREETING`, `SIFINIT` | none | Boot-time initialization helpers (`EECONF` details **not known**; `SIFINIT` calls `SIFMAN` export `05h`) |

## SIF command and SIF RPC

The EE and IOP communicate through three stacked layers over [the SIF](sif.md) (`ps2tek`, "SIF Registers", "SIF DMA", "SIF RPC Basics", "SIF RPC Structs and Definitions", "SIF RPC Commands"):

1. **SIF DMA (`SIFMAN` on IOP, EE syscalls `76h` to `78h`):** transfers quadword-aligned packets across `SIF0` (IOP channel 9 to EE channel 5) and `SIF1` (EE channel 6 to IOP channel 10). `MSCOM` holds the EE's SIF0 receive address, `SMCOM` holds the IOP's SIF1 receive address, and `MSFLG`/`SMFLG` carry handshake bits (`10000h` SIF DMA/hardware initialized, `20000h` SIFCMD initialized, `40000h` IOP boot finished).
2. **SIF CMD (`SIFCMD` exports `04h` to `0Dh`):** frames commands with a 16-byte `SifCmdHeader` (`psize` 8 bits, `dsize` 24 bits, `dest`, `cid`, `opt`) and dispatches received command IDs to registered handlers. System command IDs (bit 31 set):
   - `80000000h`: update the EE receive buffer address stored on the IOP.
   - `80000001h`: write a software SIF register (`index`, `value`), used during RPC init to report the EE receive buffer address.
   - `80000002h`: `SIFCMD` initialization (sent twice by the EE: `opt = 0` sets the EE SIF0 receive address and prompts `SMFLG |= 20000h`; `opt = 1` finishes init).
   - `80000003h`: IOP reboot request (`arglen`, `mode` where bit 31 enables debug logging and other bits are **not known**, `arg[80]`), handled by `REBOOT`.
   - `80000008h`: RPC request end (`REND`: `client`, triggering `cid`, `server`, `buff`, `cbuff`).
   - `80000009h`: RPC bind (`BIND`: `client`, server ID `sid`).
   - `8000000Ah`: RPC call (`CALL`: `client`, `rpc_number`, `send_size`, `receive`, `recv_size`, `rmode`, `server`).
   - `8000000Ch`: RPC get other data (`OTHER_DATA`: `receive`, `src`, `dest`, `size`), letting a server request extra data from a client.
3. **SIF RPC (`SIFCMD` exports `0Eh` to `19h`):** servers create a thread, register a `SifRpcDataQueue` and `SifRpcServerData` for a 32-bit server ID `sid` (system servers set bit 31; game servers clear bit 31), and sleep in the RPC loop (`16h`) or poll with `14h` and `15h`.

### Example: an EE game calls an IOP service over SIF RPC

1. **Bind:** the game calls its EE-side RPC bind routine with a system server ID (for example `80000006h` for `LOADFILE`). The EE queues a `80000009h` (`BIND`) packet via syscall `77h`, starting EE DMAC channel 6 (`SIF1`).
2. **Transfer to IOP:** `ps2-bus` feeds quadwords into `ps2-sif`'s SIF1 FIFO. At its next slice, `ps2-iop` drains the FIFO on IOP DMA channel 10 and raises `IopIrq::Dma`.
3. **Lookup and reply:** `SIFMAN`'s DMA interrupt handler hands the packet to `SIFCMD`, which finds the registered `SifRpcServerData` matching `sid` and sends a `80000008h` (`REND`) packet back over IOP DMA channel 9 (`SIF0`).
4. **Receive on EE:** EE DMAC channel 5 (armed in destination chain mode by syscall `78h`) writes the `REND` packet into the EE receive buffer and raises `INT1`. The EE SIF handler fills the game's `SifRpcClientData.server` pointer and wakes the caller via negative syscall `43h` (interrupt-context semaphore signal).
5. **Call and return:** the game sends a `8000000Ah` (`CALL`) packet carrying `rpc_number`, payload data, and reply buffer address, then blocks on its completion semaphore (syscall `44h`). On the IOP, `SIFCMD` wakes the server's `THREADMAN` thread; the server executes the function, optionally DMAs reply bytes directly to the EE's `receive` buffer, and sends `REND` (`80000008h`), waking the EE caller and invoking its `end_function`.

## The `rom0:` modules games load and call

### Boot-resident service modules

| Module | RPC server IDs / `IOMAN` driver | Boundary interface (`ps2tek`) |
|---|---|---|
| `SIFMAN` | none | Exports `02h`, `04h` to `20h`: SIF0/1/2 DMA transfers, sync, `MSFLG`/`SMFLG`, `MSCOM`/`SMCOM`, DMA interrupt handler |
| `SIFCMD` | none | Exports `02h`, `04h` to `1Bh`: SIF CMD handlers, software registers (`SREG`), RPC client/server registration and loop |
| `REBOOT` | command `80000003h` | Triggers `MODLOAD` export `04h` for `UDNL` / `IOPRP` reboots |
| `EESYNC` | none | Post-boot callback setting `SMFLG |= 40000h` |
| `LOADFILE` | `80000006h` | RPC functions `00h` load IOP module, `01h` load EE ELF, `02h`/`03h` set/get IOP address, `04h`/`05h` encrypted module/ELF (payload structs **not known**; newer disc modules differ) |
| `FILEIO` | `80000001h` and `80000003h` | Two RPC servers: File I/O (`80000001h`, settled by runtime `ps2autotests` binding and `fno=3` `write` calls, matching `ps2tek` "SIF RPC System Servers" and resolving the swap in "BIOS IOP FILEIO") and provisional IOP heap allocation (`80000003h`) |
| `CDVDMAN` | `"cdrom"` driver | Exports `04h` to `3Dh` (`3Eh` to `73h` in newer disc modules): disc init, read, seek, search file, sync, status, TOC, clock, N/S commands, streaming, over [the CD and DVD drive](cdvd.md) |
| `CDVDFSV` | `80000592h`, `80000593h`, `80000595h`, `80000597h`, `8000059Ah` | Five RPC servers exposing `CDVDMAN` init, S-commands, N-commands, file search, and disk ready (payload structs **not known**; newer disc modules differ) |
| `SECRMAN` | none | Exports `04h` to `0Dh`: memory-card and disc MagicGate authentication interface (exact protocol **not known**; no keys or protection bypasses are included) |

### On-demand `rom0:` modules

These modules reside in `rom0:` and are loaded explicitly by games through `LOADFILE` (`ps2tek`, "BIOS List of IOP Modules", "SIF RPC System Servers"):

| Module | RPC server IDs | Boundary interface (`ps2tek`) |
|---|---|---|
| `SIO2MAN` | none | Exports `02h`, `04h` to `19h` (`1Ah` and `30h` to `3Ch` in newer disc modules): register access, FIFO access, and pad/memory-card/multitap transfers over [SIO2](sio2.md) |
| `PADMAN` | `80000100h`, `80000101h` | Controller polling and rumble over `SIO2MAN` (`ps2tek` section is `(todo)`; RPC function numbers and buffer layout **not known**) |
| `MCMAN` | none | Exports `05h` to `28h` (extended in newer disc modules): memory card detection, filesystem, and page read/write over `SIO2MAN` |
| `MCSERV` | `80000400h` | RPC server bridging EE memory card calls to `MCMAN` (`ps2tek` section is `(todo)`; RPC function numbers and buffer layout **not known**) |
| `LIBSD` | none | Exports `02h`, `04h` to `21h`: SPU2 voice/core parameters, switches, addresses, batch updates, DMA voice/block transfers, effects, and interrupts over [SPU2](spu2.md) |

Other system RPC servers listed in `ps2tek` (`SDRDRV` `80000701h`, `MTAPMAN` `80000901h` to `80000905h`, `EYETOY` `80001400h`) are loaded from game discs rather than `rom0:` and link against our `LIBSD`, `SIO2MAN`, `SIFCMD`, and kernel modules.

### Example: loading an IOP module from `rom0:` or disc

1. The EE game calls `LOADFILE` (`80000006h`, function `00h`) with a path such as `"rom0:SIO2MAN"` or `"cdrom0:\MODULES\..."`.
2. `LOADFILE` delegates to `MODLOAD` (export `07h`), which opens and reads the IRX file through `IOMAN` (`ROMDRV` for `rom0:`, `CDVDMAN` for `cdrom0:`).
3. `MODLOAD` allocates IOP RAM through `SYSMEM` (export `04h`), loads and relocates the IRX sections, and calls `LOADCORE` to patch every import table stub (`jr $ra; addiu $zero, $zero, X` to `j target`) and flush the IOP instruction cache (`LOADCORE` export `04h`).
4. `MODLOAD` calls the module's start entry (`00h`). The module registers its own export tables (`LOADCORE` export `06h`) and any SIF RPC servers (`SIFCMD` export `11h`), then returns its resident status to `LOADFILE`, which replies to the EE with `REND`.

## Watching the original at the boundary (`forge-firmware`)

To verify and grow `ps2-bios` against an owner's own dump without ever reading or disassembling it, `apps/ps2emu-dev` implements forge's [`forge-firmware`](https://github.com/emuforge/forge/tree/main/crates/forge-firmware) boundary watcher behind `--features firmware` (off by default), following [the harness's firmware guide](https://github.com/emuforge/harness/blob/main/guides/firmware.md).

### Feature gate and dump rules

- **Developer switch only:** compiled only under `--features firmware` in `apps/ps2emu-dev` (off by default), invoked via `--firmware PATH` with a `compare` subcommand. Never built into `ps2-core`, `ps2emu`, `ps2emu-core`, `ps2emu-lab`, CI, or any published binary; any measured run refuses to start when `firmware` is enabled.
- **No dump hashes, names, or paths in the repository:** per the owner rule recorded in [`ATTRIBUTION.md`](../../ATTRIBUTION.md#documents-and-tests), `ps2emu-dev` does not embed a `forge_firmware::Known` table or any dump name, hash, or path in source or documentation. It checks only structural validity locally (4 MB file size and a readable `ROMDIR` `"RESET"` entry) and keeps all logs, savestates, and dumps strictly on the owner's local machine.
- **No disassembly and no byte leakage:** instruction fetches inside firmware are never logged, and every byte read as data from the original's ROM or firmware RAM masks matching bytes in the diff as `rom` (or summarizes bulk reads at or above `Options::bulk` only as destination address ranges and byte counts).

### Mapping the PS2 onto `forge_firmware::Watched`

| `Watched` hook | PS2 design |
|---|---|
| `in_firmware(addr)` | True for ROM (`1FC00000h` to `1FFFFFFFh` and KSEG0/KSEG1 aliases `9FC00000h`, `BFC00000h`) and EE kernel RAM (`00000000h` to `000FFFFFh` and aliases `20000000h`, `80000000h`, `A0000000h`), **excluding** addresses written by the game (such as patch code at `80076000h` or `00082000h`). On the IOP, tracks the load ranges of `IOPBOOT`, core IOP kernel modules, and `rom0:`-loaded modules, excluding game-loaded IRXs |
| `entered(from)` | Fires when the EE steps from `!in_firmware(from)` into a `SYSCALL` (`pc == 80000180h`, `Cause.ExcCode == 08h`) or a default kernel interrupt handler (`80000200h`, excluding game-installed handlers). Encodes the signed syscall number in `$v1` into `Call::entry` (`0x8000_0000` with the low 16 bits set to `v1 as u16`) with `Options::digits = 8` so each syscall is tracked and reported separately |
| `sp()` and dead-stack masking | `forge-firmware` tracks `lowest_sp = lowest_sp.min(machine.sp())` and skips `[lowest_sp, call.back)` in `ram` (`stack: true`). Because positive EE syscalls switch `$sp` to an EE kernel stack in `00000000h` to `000FFFFFh` (below `ram.base = 00100000h`), `Watched::sp()` keeps reporting the last user-RAM `$sp` whenever `$sp` points into kernel RAM, so `lowest_sp` never drops below `00100000h` and never falsely hides real user-RAM writes |
| Return detection (`Watched::returned`) | `forge-firmware`'s `Watched::returned(&self, call: &Call) -> bool` defaults to `!in_firmware(pc) && sp() >= call.back`. Because a rescheduling syscall (`22h`, `32h`, `44h`) can `ERET` to another thread with a lower `$sp`, and kernel dispatch can enter a game-registered interrupt callback while still in handler context, `Ps2Watched` overrides `returned` to check `!in_firmware(pc) && !Status.EXL && !Status.ERL` while keeping `call.back = user_sp` for dead-stack masking |
| `registers` / `take_registers` | Low 64 bits of EE GPRs `$at` to `$ra` (`bytes: 8`; paired `*_hi` entries if upper 64 bits change), `HI`/`LO`/`HI1`/`LO1` (`bytes: 8`), `SA` (`bytes: 4`), `COP0.Status` (masked via `compared` to documented bits), and `COP1` `FCR31` (Stages 1 and 2 compare `fcr31`; full `COP1` FPR comparison is deferred to Stage 3). Excludes free-running `COP0.Count` and `COP0.Random` |
| `memories` / `take_memory` | `ram`: EE user RAM `00100000h` to `01FFFFFFh` (`followed: true`, `stack: true`); EE kernel RAM `00000000h` to `000FFFFFh` is never exposed or compared. `spr`: 16 KB scratchpad (`followed: true`). Hardware snapshots (`gs_priv`, `dmac`, `intc`, `timers`, `sif`, `followed: false`), plus game-owned IOP RAM ranges only (never IOP kernel or `rom0:` code/data). The 4 MB ROM is held read-only behind `Arc<[u8]>` so cloning the machine for each call never copies ROM |
| `note_writes` / `take_writes` | Records ordered EE I/O port writes; 64-bit and 128-bit I/O writes (such as GS privileged registers at `12000000h`) are split into consecutive little-endian 32-bit `Write` entries (`bytes: 4`) so `Write::value: u32` never truncates them |
| `note_reads`, `take_reads`, `take_other_reads`, `firmware_byte` | Uses a disjoint 32-bit address space in `firmware_byte(u32)`: `0x0000_0000..=0x003F_FFFF` for 4 MB ROM offsets, `0x1000_0000..=0x100F_FFFF` for EE kernel RAM offsets (excluding game patches), and `0x2000_0000..=0x201F_FFFF` for IOP kernel and `rom0:` module RAM offsets. `take_reads` records EE data reads; `take_other_reads` records IOP and DMA reads so values crossing SIF into EE RAM are masked without falsely tripping `Options::bulk` |
| `use_ours` | Swaps the read-only `Arc<[u8]>` 4 MB ROM slice to `ps2-bios` and overlays `ps2-bios`'s EE kernel code and exception vectors onto EE kernel RAM while preserving game-written patch regions (`80076000h`, `00082000h`) |

### Single-call isolation vs two-machine boundary comparison

Because the PS2 runs a stateful kernel in RAM on both CPUs:

1. **Stateless and hardware-facing EE syscalls** (`01h`, `02h`, `14h` to `17h`, `64h`, `70h`, `71h`, `78h`, `7Fh`): `forge_firmware::compare` clones the original's state at `SYSCALL`, calls `use_ours()` to swap the ROM and EE kernel handlers, and diffs registers, user RAM, and hardware port writes directly.
2. **Stateful kernel syscalls and SIF RPC calls** (threads, semaphores, handler queues, `76h`/`77h` SIF DMA queues, `LOADFILE`, `FILEIO`, `CDVDFSV`, `PADMAN`, `MCSERV`): internal kernel tables in `00000000h` to `000FFFFFh` and IOP module state accumulate from boot, so mid-run code swapping cannot read the original's private tables. For these, `ps2emu-dev` (behind the same `firmware` feature) runs both machines from a common entry point (power-on or ELF entry) and diffs only the boundary crossings (EE syscall arguments, returns, user-RAM writes, IOP export calls from game IRXs, and SIF CMD/RPC packets), applying the same byte-masking rules so no original ROM or firmware-RAM byte is ever printed.

### Record for every implemented call

Each call added to `ps2-bios` carries a finding in its code comment, commit, and this page:

- What the call does at the boundary.
- How it was found: the test program or game, the state or moment, the command run, and what differed before and matched after.
- What remains a guess, and what test or game would settle it.
- Which tests or games were re-run after the change.

#### Stage 1 implemented calls (boot and core EE syscalls)

Verified end-to-end on real R5900 and R3000A execution via `cargo test --workspace --locked` (`ps2_core::tests::ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher` and `ps2_bios_stage1_ee_syscalls_work_end_to_end`) and `cargo test -p ps2emu-dev --features firmware`:

| Call | Boundary behavior implemented | Finding / test | Still a guess (settled by) |
|---|---|---|---|
| Boot (`BFC00000h`) | Shared `RESET` checks `COP0.PRId >= 59h` (EE) vs `< 59h` (IOP); EE copies kernel to `80000000h`, clears `BEV`/`DEV`/`ERL`, installs boot TLB and `EENULL` (`00081FC0h`), syncs SIF `MSFLG`/`SMFLG`; IOP installs `00000040h`/`00000080h` stubs, clears `BEV`, sets `SMFLG` `70000h` | `ps2tek` "BIOS Boot Process"; `ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher` | Exact 48-entry retail boot TLB layout and `MCH_DRD` handshake (`TLBR` test and boundary run) |
| `01h` | Resets `INTC_MASK`/`INTC_STAT` always; resets DMAC `D_CTRL`/`D_STAT` when bit 0 is set | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Reset register writes for VU/VIF/GIF/IPU bits 1 to 6 (boundary run) |
| `02h` | Writes `GS_SMODE2` (`12000020h`) `INT` and `FFMD` bits from `(interlaced, display_mode, frame)` | `ps2tek` "BIOS EE Syscalls", "GS Privileged Registers"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Exact `PMODE`/`SMODE1`/`SYNCH` writes (boundary run) |
| `04h`, `7Bh` | Enters minimal ROM launcher wait loop (`rom0:OSDSYS` role) | `ps2tek` "BIOS EE Syscalls" | Argument forwarding when disc/ELF launcher grows |
| `14h`, `15h` | Enables or disables bit `$a0` in `INTC_MASK` (`1000F010h`), returning `1` if changed else `0` | `ps2tek` "BIOS EE Syscalls", "EE Interrupt Controller (INTC)"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Behaviour for out-of-range `$a0` (boundary run) |
| `16h`, `17h` | Enables or disables mask bit `16 + $a0` in `D_STAT` (`1000E010h`), returning `1` if changed else `0` | `ps2tek` "BIOS EE Syscalls", "DMAC Interrupts"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Behaviour for out-of-range `$a0` (boundary run) |
| `3Ch` | Computes main stack top (`stack == -1` uses `RDRAM_END - stack_size` base, else `stack + stack_size`) and stores stack base | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Exact `$v0` return when `stack == -1` and thread-block side effects (`ps2autotests` and boundary run) |
| `3Dh`, `3Eh` | Sets heap end (`-1` uses main stack base, else `heap + size`) and returns stored heap end | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Interaction with non-main threads (`ps2autotests` and boundary run) |
| `64h` | Runs R5900 `CACHE` `DXWBIN` (mode `0`), `DXIN` (mode `1`), `IXIN` (mode `2`), or both (other) | `ps2tek` "BIOS EE Syscalls", TX79 Rev. 2.0 `CACHE`; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Exact cycle timing (hardware test) |
| `70h`, `71h` | Reads tracked `GS_IMR` and writes 64-bit `GS_IMR` (`12001010h`), returning previous value | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Boot default `GS_IMR` value (boundary run) |
| `73h` | Stores VSync flag and CSR pointers updated by default `80000200h` VBlankStart interrupt path | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Multiple-handler ordering once `10h` INTC queue is added |
| `74h` | Patches `syscall_table[$a0 * 4]` with `$a1` without bounds check | `ps2tek` "BIOS EE Syscalls", "BIOS EE Patches"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Exact table base offset to Timer 3 slot `12Ch` (boundary run) |
| `78h` | Arms SIF0 destination chain (`D5_QWC = 0`, `D5_CHCR = 184h`) | `ps2tek` "BIOS EE Syscalls", "SIF DMA"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` | Side effects when channel 5 is already active (boundary run) |
| `7Fh` | Returns EE main RAM size `02000000h` (32 MB); also verified via negative `-7Fh` interrupt-context dispatch and `forge-firmware` end-to-end mock-ROM boot `compare` | `ps2tek` "BIOS EE Syscalls"; `ps2_bios_stage1_ee_syscalls_work_end_to_end` and `watched_compare_boots_mock_rom_hides_rom_and_iop_bytes_and_splits_64bit_io_writes` | None for standard 32 MB retail hardware |

#### Stage 2 implemented calls (EE SIF DMA, IOP kernel, IRX loader, SIF RPC, and `rom0:` modules)

Verified end-to-end on real R5900 and R3000A execution via `cargo test --workspace --locked` (`ps2_bios` unit tests plus `ps2_core::tests::ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher`, `ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop`, `ps2_bios_sif_rpc_bind_call_and_rend_end_to_end`, and `ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware`) and `cargo test -p ps2emu-dev --features firmware --locked`:

| Call / Module | Boundary behavior implemented | Finding / test | Still a guess (settled by) |
|---|---|---|---|
| EE `76h`, `77h` (`SifDmaStat`, `SifSetDma`) | `77h` builds EE DMAC ch 6 (`SIF1`) source-chain `cnt` + 4-word IOP dest tag + `ref`/`refe` for `SifDmaTransfer[0..len]` and returns monotonic transfer ID; `76h` returns `0` while active or `-1` when done | `ps2tek` "BIOS EE Syscalls", "SIF DMA"; `ps2_bios_sif_rpc_bind_call_and_rend_end_to_end` | `SifDmaTransfer.attr` bits (e.g. `INT_O`, `ERT`, cache writeback), queue-full behavior, and `> 0` queued status (custom SIF test and boundary run) |
| `IOPBOOT` | `RESET` (`PRId < 59h`) locates `"IOPBOOT"` in `ROMDIR` and jumps with `$a0 = 2`; `IOPBOOT` clears `COP0.Status.BEV`, seeds `SYSMEM` table at `00000800h`, loads/relocates/starts `SYSMEM` and `LOADCORE` | `ps2tek` "BIOS IOP IOPBOOT"; `ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher` | Exact `lc_params` struct passed to `LOADCORE` `00h`, `!addr`/`!include` directives, and `IOPBTCON2` reboot path (boundary run and `IOPRP` test) |
| `SYSMEM` | 256-byte-aligned IOP RAM allocator (`04h` modes 0 first-fit, 1 last-fit, 2 fixed-address), free with neighbor coalescing (`05h`), size/free queries (`06h` to `08h`), bit-31 block queries (`09h`/`0Ah`), and `Kprintf` hook (`0Eh`/`0Fh`) | `ps2tek` "BIOS IOP SYSMEM"; `sysmem_allocation_modes_free_coalesce_and_bit31_queries`, `ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop` | Export-table 8-byte name (provisional `"sysmem"`, not known) and exact block-header layout in IOP RAM (IOP test and boundary run) |
| `LOADCORE` | Registers `41C00000h` export tables (`06h` with major/minor version replacement and import re-patching, `07h` release, `0Ah`..`0Dh`), parses `IOPBTCONF`, relocates ELF32 MIPS IRXs (`R_MIPS_32`/`26`/`HI16`/`LO16`), patches `41E00000h` stubs (`jr $ra` -> `j target`), flushes I-cache (`04h` via KSEG1), runs `14h` post-boot callbacks, and dispatches SIF1 packets | `ps2tek` "BIOS IOP LOADCORE", "BIOS IOP Module Linking", System V MIPS psABI 3rd Ed.; `relocates_all_four_mips_relocation_types_including_negative_lo16_carry`, `loadcore_export_version_rules_and_import_stub_repatching`, `ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop` | Export-table 8-byte name (provisional `"loadcore"`, not known), `export_table.mode` bits, and IRX-specific ELF header extensions (real IRX test and boundary run) |
| `EXCEPMAN`, `INTRMANI` (`"intrman"`), `DMACMAN`, `TIMEMANI` (`"timrman"`) | `EXCEPMAN` installs `j dispatch` at `0040h`/`0080h` (`04h`..`08h`); `INTRMANI` manages IRQ handlers (`04h`..`09h`, `11h`, `12h`); `DMACMAN` enables IOP DMAC and wraps ch `0..12` + `DPCR`/`DICR` (`04h`..`0Bh`, `0Eh`..`11h`, `14h`..`17h`, `22h`/`23h`); `TIMEMANI` wraps timers `0..5` and IRQ codes `4..6`/`14..16` (`07h`..`0Ah`, `10h`) | `ps2tek` "BIOS IOP EXCEPMAN"/"INTRMANI"/"DMACMAN"/"TIMEMANI"; `ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher`, `ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop` | Export-table names for `EXCEPMAN`/`DMACMAN` (provisional, not known), `INTRMANP`/`TIMEMANP` roles, and `DPCR3` (`12h`/`13h`) (IOP test and boundary run) |
| `IOMAN`, `ROMDRV`, `MODLOAD` | `IOMAN` driver registry (`14h`/`15h`) and `rom0:` `open`/`close`/`read`/`write`/`lseek` (`04h`..`08h`); `ROMDRV` registers `"rom0"`; `MODLOAD` loads/relocates/links/starts IRXs from `rom0:` paths (`06h`/`07h`) or memory buffers (`08h`..`0Ah`) | `ps2tek` "BIOS IOP IOMAN"/"ROMDRV"/"MODLOAD"; `ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop`, `ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware` | Export-table names for `IOMAN`/`MODLOAD` (provisional, not known), `IODevice`/`IOStat` layouts, and `04h` `UDNL`/`IOPRP` reboot (IOP test and boundary run) |
| `SIFMAN`, `SIFCMD`, `EESYNC` | `SIFMAN` arms IOP ch 10 (`SIF1`), publishes `SMCOM`, runs real IOP ch 9 (`SIF0`) transfers (`05h`..`08h`, `15h`..`1Bh`, `1Dh`, `1Eh`), sets `SMFLG 10000h`; `SIFCMD` handles `80000000h`..`80000003h`, `80000008h`..`8000000Ah`, `8000000Ch`, `SREG` (`06h`/`07h`), user handlers (`0Ah`/`0Bh`), and RPC registration/dispatch (`11h`, `13h`, `18h`), setting `SMFLG 20000h`; `EESYNC` sets `SMFLG 40000h` via post-boot callback | `ps2tek` "SIF DMA", "SIF RPC Basics"/"Structs"/"Commands", "BIOS IOP SIFMAN"/"SIFCMD"/"EESYNC"; `sif_cmd_header_and_rpc_packets_encode_and_decode_exact_offsets`, `ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher`, `ps2_bios_sif_rpc_bind_call_and_rend_end_to_end` | Export-table names for `SIFMAN`/`SIFCMD` (provisional, not known), `SifRpcCallPkt.rmode` async bits, and threaded RPC server queues (Stage 3 `THREADMAN` + boundary run) |
| `LOADFILE`, `FILEIO` | `LOADFILE` registers RPC `80000006h` (provisional `00h` load module, `02h`/`03h` set/get IOP word); `FILEIO` registers both `80000001h` and `80000003h` (provisional File I/O on `80000001h` and IOP Heap on `80000003h`) | `ps2tek` "SIF RPC System Servers", "BIOS IOP LOADFILE"/"FILEIO"; `ps2_bios_sif_rpc_bind_call_and_rend_end_to_end`, `ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware` | Exact RPC wire structs for `LOADFILE`/`FILEIO` and `ps2tek` `80000001h`/`80000003h` contradiction are **not known** (owner `compare` run and tests) |
| `rom0:SIO2MAN`, `rom0:PADMAN`, `rom0:MCMAN`, `rom0:MCSERV` | `SIO2MAN` accesses real `ps2-sio2` (`1F808200h`, exports `04h`..`0Eh`, `13h`..`19h`); `PADMAN` registers `80000100h`/`80000101h` and polls live DualShock 2 via `SIO2MAN`; `MCMAN` (`05h`, `12h`, `27h`) probes and reads 512-byte flash pages over real `ps2-sio2`; `MCSERV` registers `80000400h` bridging to `MCMAN` | `ps2tek` "SIO2 Registers"/"Controllers"/"PS2 Memcards", "BIOS IOP SIO2MAN"/"MCMAN", "SIF RPC System Servers"; `ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware` | Export-table names for `SIO2MAN`/`MCMAN`, `Sio2Transfer` struct layout, and `PADMAN`/`MCSERV` RPC wire formats (`(todo)` in `ps2tek`) are **not known** (tests and boundary runs) |
| `rom0:CDVDMAN`, `rom0:CDVDFSV`, `rom0:LIBSD` | `CDVDMAN` (`04h`..`09h`, `0Bh`..`0Dh`, `0Fh`, `1Ch`, `1Dh`) registers `"cdrom"` and drives real `ps2-cdvd` (`1F402004h` + IOP DMA ch 3); `CDVDFSV` registers all 5 RPC servers (`80000592h`, `80000593h`, `80000595h`, `80000597h`, `8000059Ah`); `LIBSD` (`02h`, `04h`..`0Ch`, `11h`, `13h`) drives real `ps2-spu2` (`1F900000h` + IOP DMA ch 4/7) | `ps2tek` "CDVD I/O Ports"/"N Commands"/"S Commands", "SPU2", "BIOS IOP CDVDMAN"/"CDVDFSV"/"LIBSD"; `ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware` | Export-table names for `CDVDMAN`/`LIBSD`, `CDVDFSV` RPC wire structs, `sceCdRMode`/`sceCdlFILE`/`sceSdBatch` layouts, and `LIBSD` `entry` bitfield encoding are **not known** (tests and boundary runs) |

#### Stage 3 P0 implemented calls (EE threads, semaphores, INTC/DMAC queues, SIF regs, `SIFCMD 17h`, and `FILEIO` stdout)

Verified end-to-end on real R5900 and R3000A execution via `cargo test --workspace --locked` (`ps2_bios` and `ps2_core` unit/integration tests), `cargo test -p ps2emu-dev --features firmware --locked`, and the pinned 55-ELF `ps2autotests` suite (`ps2emu-dev run --bios --headless --kputchar`):

| Call / Module | Boundary behavior implemented | Finding / test | Still a guess (settled by) |
|---|---|---|---|
| Boot TLB layout (`0` + `34..=46`) | Clears all 48 TLB entries to unreachable `kseg0` VPN2s on boot, places 16 KB Scratchpad (`70000000h`, `EntryLo0.S = 1`) at index `0`, and places the 13 remaining boot windows (`00000000h` cached RAM at index `34` through `1E000000h` ROM at index `46`) at `34..=46` with `COP0.Wired = 47`, keeping indices `1..=33` free so sequential shutdown `InitTLB` `SYSCALL 56h` overwrites (`0` Scratchpad, `1` `FFFF8000h` `0x6000`/`0x1e1f`/`0x1f1f`, and higher indices) never unmap cached user RAM (`0010xxxx`) | `ps2tek` "EE COP0 Memory Management"; `ps2autotests` (`97469ff`) shutdown `SYSCALL 56h` index-0 and index-1 observations; `boot_tlb_layout_survives_index_0_and_index_1_overwrites` | Exact 48-entry retail boot TLB indices (`TLBR` test) |
| EE `10h`..`13h` + `80000200h` dispatch | Registers and removes `INTC` (`10h`/`11h`) and `DMAC` (`12h`/`13h`) handlers queued by cause (`next == 0` head, `next == -1` tail, `next > 0` before `id == next`); re-entrant `80000200h` dispatcher saves full 128-bit context to `80011800h`, reserves the 16-byte MIPS ABI stack argument save area (`0($sp)..12($sp)`), clears `EXL` with `IE = 0, EIE = 0` so handlers invoke negative syscalls (`-43h`, `-77h`, `-78h`), continues the chain when a handler returns a non-negative 32-bit `int` (including `0`) and stops only on a negative return (`< 0`), refreshes `next` if the current node remains active, and reschedules on return if needed | `ps2tek` "BIOS EE Syscalls", "EE COP0 Exception Handling"; `ps2autotests` (`97469ff`) `dmac_order.elf` and `intc_order.elf` diffs (`0`/`> 0` continue, `< 0` stop) and `55 / 55` ELFs receiving `SIF0` `INT1` replies; `ee_kernel_p1_irq_return_check_and_thread_status_fields_present` | Exact `flag` (`$t0`) semantics and `Remove*Handler` non-zero success return value (tests and boundary run) |
| EE `20h`..`26h`, `29h`..`3Ah`, `3Ch`..`3Eh` | Cooperative strict-priority EE threads (`256` TCBs at `80020000h`, `128` priority queues at `80028000h`, `tid=0` `EENULL` at priority `128`, `tid=1` main thread); full 128-bit GPR/`HI`/`LO`/`HI1`/`LO1`/`SA`/`FCR`/`FPR` context save/restore; `21h` (`DeleteThread`), `22h` (`StartThread`), and `32h` (`SleepThread`) return the target/calling `tid` on success; `30h`/`31h` (`ReferThreadStatus`/`iReferThreadStatus`) resolves `tid == 0` to `cur_tid`, succeeds and returns `tcb.status` when the output struct pointer is `NULL`, and writes `wait_type` (`0x24`), `sema_id` (`0x28`), and `wakeup_count` (`0x2C`) after the 9 `ThreadParam` words (`0x00..=0x20`); `33h`/`34h` (`WakeupThread`/`iWakeupThread`) increments `wakeup_count` on `READY`, `SUSPEND`, and semaphore-waiting threads | `ps2tek` "BIOS EE Threading", "BIOS EE Syscalls"; `ps2autotests` (`97469ff`) `resume.elf` and `suspend.elf` passes plus `delete.elf`, `exit.elf`, `sleep.elf`, `stat.elf`, `terminate.elf`, and `wakeup.elf` diffs; `ee_kernel_p1_irq_return_check_and_thread_status_fields_present` | Exact `wait_id` (`0x28`) value when `wait_type == 0` (`-1` vs `0`) and `3Bh` `JoinThread` semantics (tests and boundary run) |
| EE `40h`..`46h` | Counting semaphores (`256` entries at `80030000h`) with FIFO waiter queues: create (`40h`), delete (`41h`), signal (`42h`/`-43h`), wait (`44h`), poll (`45h`/`-46h`) | `ps2tek` "BIOS EE Threading", "BIOS EE Syscalls"; `ps2autotests` (`55 / 55` ELFs blocking in `44h` and waking via `-43h`) | Out-of-range ID and max-count edge behavior (semaphore test and boundary run) |
| EE `4Ah`, `4Bh` | Stores and reads back a 32-bit kernel config word (`*($a0)`) at `EE_KERNEL_DATA_ADDR + 0x40` | Runtime `ps2autotests` 4-call save/write-`0x2000`/readback/restore trace (`4Bh` -> `4Ah` -> `4Bh` -> `4Ah` on `34 / 55` ELFs) | Hardware meaning of individual config bits (boundary run) |
| EE `6Bh` (`SifStopDma`) | Clears `D5_CHCR` (`1000C000h`) and `D5_QWC` (`1000C020h`) to `0` and returns `0` | Verified via `ps2emu-dev --features firmware compare` against an owner's BIOS dump with a synthetic probe ELF | Behavior when SIF0 is mid-packet (boundary run) |
| EE `79h`, `7Ah` (`SifSetReg`, `SifGetReg`) + SIF1 batching | Maps register `1` -> `MSCOM` (RW), `2` -> `SMCOM` (RO on EE, `79h` is a no-op returning `0`), `3` -> `MSFLG` (RW), `4` -> `SMFLG` (RW/W1C), and `80000000h..8000001Fh` -> software `SREG[0..32]` (`SREG[0]` initialized to `SMCOM` at boot); `79h` returns the readback value; `77h` sets `END|IRQ` (`0xC000`) on the final IOP SIF1 tag and `LOADCORE` re-arms IOP ch 10 after each `SIFCMD` dispatch | Verified via `ps2emu-dev --features firmware compare` against an owner's BIOS dump with a synthetic probe ELF plus `ps2autotests` (`55 / 55`) | Unlisted register numbers outside `1..=4` and `80000000h..8000001Fh` (boundary run) |
| EE INTC patch slots `120h..12Fh` + Timer 3 unmask | Clears `EE_SYSCALL_TABLE_ADDR + 120h*4..130h*4` and unmasks `INTC_MASK` bit 12 (`Timer3`) at boot; `80000200h` `INT0` invokes any non-zero handler installed via `SetSyscall(120h + cause, handler)` (such as Timer 3 `12Ch`) before walking the `AddIntcHandler` queue | Observed on Soulcalibur II (`SLUS_206.43`) installing its alarm patch via `SetSyscall(12Ch, ...)` and waking a thread from `SetAlarm` (`FCh`) | Interaction when both a patched slot and `AddIntcHandler` are registered on the same cause |
| `SIFMAN` `07h` (`SIF_DMA_INT_O`/`SIF_DMA_ERT`) + `SIFCMD` `80000003h` | `SIFMAN 07h` emits EE dest-chain `end|irq` (`F0000000h`) only when `attr & (SIF_DMA_INT_O | SIF_DMA_ERT)` is set and emits `cnt` (`0`) for raw data DMAs (`attr == 0`) so EE ch 5 stays armed across multi-sector reads; `SIFCMD 80000003h` (`SIF_CMD_RESET`) extracts optional `IOPRPnnn` digits into `STATE_IOP_RP_VERSION` (e.g. `"2500"`), clears EE recv state, republishes `SMCOM`, and raises `SMFLG |= 70000h` | Observed on Soulcalibur II (`SLUS_206.43`) IOP reset (`IOPRP250.IMG`) and multi-sector `sceCdRead` over `SIF0` | Full `UDNL`/`IOPRP` disc module replacement on reboot |
| `CDVDMAN` ISO 9660 + `CDVDFSV` + `LOADFILE` + `MODLOAD` `cdrom0:` + `rom0:SDRDRV` | `CDVDMAN` `06h` strips the 12-byte DVD header + 4-byte EDC so callers receive 2048-byte user sectors, and `0Ah` walks ECMA-119 ISO 9660 PVD/directories case-insensitively while stripping trailing `.` on extensionless entries (`FOO.;1` matches `\FOO`); `CDVDFSV` dispatches `80000593h` S-cmd by `fno` (`03h` and `22h` observed on Soulcalibur II; `00h`/`01h`/`04h`/`05h`/`0Bh`/`0Ch` provisional/unverified), `80000595h` N-cmd (`01h` `sceCdRead` -> `SIFMAN 07h` with `attr = 0`, `05h`..`07h`), and `80000597h` `CdSearchFile` (300-byte wire DMAing 36-byte `sceCdlFILE` to `ee_dest` at `+124h` and returning `found` at `+0`); `LOADFILE` returns `STATE_IOP_RP_VERSION` on `fno=FFh` and decodes observed 512-byte module-load RPC packets (`arglen` at `+0`, `path` at `+8`, `args` at `+104h`); `MODLOAD` normalizes basenames and falls back to `cdrom0:` ISO 9660 (scanning `e_phnum` for `PT_LOAD` and skipping `PT_SCE_IOPMOD`); `rom0:SDRDRV` registers `80000701h` bridging to `LIBSD` | Observed on Soulcalibur II (`SLUS_206.43`) loading `SIO2MAN`/`PADMAN`/`MCMAN`/`MCSERV`/`LIBSD`/`SDRDRV`/`NUSOUND.IRX`/`CRI_ADXI.IRX` and reading `\FLISTD.TXT;1` + resolving `\ROOT.OLK;1`, `\BGM.AFS;1`, and `\MOVIE.AFS;1`; verified end-to-end by `ps2_core::bios_tests::ps2_bios_pr1_paths_and_iso9660_trailing_dot_end_to_end` | Unverified `CDVDFSV` `80000593h` `fno`s outside `03h`/`22h`, remaining N/S subfunctions, and `SDRDRV` batch/voice RPC layouts (tests and boundary runs) |
| `THREADMAN` (`thbase v0102`, `thsemap v0101`), `SYSCLIB v0103`, `STDIO v0103`, `VBLANK v0101`, fast `LOADCORE v0103`, `INTRMANI v0102`, `TIMEMANI v0103`, `LIBSD v0105`, and threaded `SIFCMD` (`10h`/`14h`..`16h`) | `IOPBOOT` enables the IOP 4 KB L1 I-cache (`0xFFFE_0130` `IS1`), `SYSMEM` expands to 128 slots, and `LOADCORE v0103` skips redundant O(N^2) boot import re-links when `STATE_LC_UNRESOLVED_COUNT == 0` so all 20 boot IRXs finish well under 1 frame (`< 4.9M` EE cycles); `THREADMAN` implements cooperative strict-priority IOP threads (`thbase v0102`), counting semaphores (`thsemap v0101`), delays, monotonic system clock, and alarms; `SYSCLIB v0103` implements string/memory/`setjmp`/`longjmp`/`prnt`/`sprintf`/`vsprintf`/`strtok`/`strtol` helpers; `STDIO v0103` routes `printf`/`putchar`/`puts`/`fdprintf` to `IOMAN 07h` TTY ring; `VBLANK v0101` dispatches priority-ordered VBlank start/end handlers from `LOADCORE`'s idle loop with `STATE_INTR_DEPTH = 1`; `SIFCMD` adds `10h` and `14h`..`16h` (`sceSifRpcLoop`) with dual-mode inline (`sd->base == 0`) and threaded (`sd->base != 0`) RPC server dispatch; `INTRMANI v0102`, `TIMEMANI v0103`, `SIFMAN`, and `LIBSD v0105` add missing documented exports | `ps2tek` ("BIOS IOP THBASE"/"THSEMAP"/"SYSCLIB"/"STDIO"/"VBLANK"/"INTRMANI"/"TIMEMANI"/"LOADCORE"/"SIFMAN"/"SIFCMD"/"LIBSD"); `ps2autotests` (`97469ff`) `tests/kernel/iop/{thread,libc}/*`; verified end-to-end by `ps2_core::bios_tests::ps2_bios_game_irx_threads_stdio_vblank_and_custom_sif_rpc_end_to_end` (synthetic ISO 9660 custom IRX answering EE `sceSifBindRpc` + `sceSifCallRpc` on custom SID `0x90000200`) | Remaining `THREADMAN` export tables (`thevent`, `thmsgbx`, `thfpool`, `thvpool`), exact retail `ctype_table` bitflags, `wmemcopy`/`wmemset` unit size, and hardware IRQ-preemptive vs idle-loop VBlank/timer dispatch (IOP tests and boundary runs) |
| `SIFCMD` `17h` (`sceSifGetOtherData`) | Exports `17h`, preserves `try_call` `REND` header words across `srv->func`, re-arms IOP ch 10, sends `8000000Ch` (`OTHER_DATA`) over SIF0, and polls `DICR2.27` until EE replies with `80000008h` (`REND`, single- or two-batch) | `ps2tek` "BIOS IOP SIFCMD" `17h`, "SIF RPC Commands" `8000000Ch`; `sifcmd_exports_17h_and_fileio_links_ioman_write_and_get_other_data`, `ps2_bios_fileio_write_and_sifcmd_get_other_data_end_to_end` | Async `mode` flags (tests and boundary run) |
| `FILEIO` (`80000001h`) `fno=3` + `IOMAN` `07h` TTY ring | Decodes 32-byte `buff = [fd, ee_ptr, size, mis, mis_data[16]]`, emits `mis` inline bytes and pulls `size - mis` EE RAM bytes in `<= 2048 B` chunks via `SIFCMD 17h` to `IOMAN 07h` (`fd=1/2`), writing to a 4 KB read-only host-observable IOP TTY ring (`00000C00h` write cursor, `00001000h..00001FFFh` ring) and returning `size` (or `-1` for other `fd`) | Runtime `ps2autotests` trace (`1,060 / 1,060` calls across `55 / 55` ELFs, `578,501 B` captured, `21 / 55` exact `.expected` passes); `ps2_bios_fileio_write_and_sifcmd_get_other_data_end_to_end` | `FILEIO` functions other than `fno=3` (`open`/`close`/`read`/`lseek`) and `80000003h` IOP Heap wire structs remain **not known** |

## Interfaces needed from other crates

No breaking change to `ps2-types` is required. Stage 1 wires:

- `ps2-bus` holding the 4 MB ROM image produced by `ps2-bios` behind read-only `Arc<[u8]>` at `Region::Rom` (`1FC00000h`), with `ps2-iop` reading the same ROM slice.
- `ps2-ee::StepObserver` (defaulting to zero-sized `NoopObserver`), `ps2-iop::IopPeripherals::on_data_read` (default no-op), and `ps2-core::MachineObserver` for zero-cost PC, data-read, and I/O-write observation. The `firmware` Cargo feature lives strictly on `apps/ps2emu-dev` and never on `ps2-ee`, `ps2-iop`, `ps2-bus`, `ps2-bios`, or `ps2-core`, so the standard build stays untouched.
- `forge-firmware` default `Watched::returned(&self, call: &Call) -> bool` hook (`change-shared`, in local `forge` branch).
- `ATTRIBUTION.md` includes the public *System V ABI: MIPS RISC Processor Supplement* (3rd Edition, 1996) alongside the TIS ELF32 specification for Stage 2 `LOADCORE`/`MODLOAD` IRX relocation.
- Stage 2 `CDVDMAN` drives `ps2-cdvd` (`forge-disc`) sector reads; Stage 3 will also use `ps2-cdvd` for the disc/ELF launcher.

## Not known yet

Every item below is unsettled in our allowed sources and stays marked as not known until a test program, public specification, or boundary comparison run settles it:

- **Unlisted EE syscalls:** syscall numbers omitted from `ps2tek` (including `GetOsdConfigParam`, `SetOsdConfigParam`, and `GetGsVParam`, mentioned by name in "BIOS PlayStation Compatibility" without numbers, plus `3Bh` join-thread semantics, `7Eh` machine-type return values, and `10h`/`12h` `arg`/`flag` usage). Settled by `ps2autotests`, homebrew, and `forge-firmware` logs.
- **Boot TLB entries and initial hardware state** at ELF entry. Settled by a test program reading `TLBR`, COP0, DMAC, INTC, and GS registers at startup.
- **EE kernel patch table slot `12Ch`:** `SetSyscall(12Ch, handler)` is wired to `INTC` cause 12 (`Timer3`) via the `120h..12Fh` patch slots (`EE_SYSCALL_TABLE_ADDR + (120h + cause) * 4`), settled by Soulcalibur II's alarm patch; whether games rely on `37h` not rescheduling the current thread remains to be settled by tests.
- **`SifSetDma` `attr` flags, `SifRpcCallPkt.rmode` bits, and `80000003h` `mode` bits (beyond bit 31).** Settled by custom `$PS2_TESTS/custom/` tests and owner-run `forge-firmware` boundary runs.
- **`FILEIO` (`80000001h`) vs `IOPHEAP` (`80000003h`):** `80000001h` is settled as File I/O (with `fno=3` `write` 32-byte wire layout `[fd, ee_ptr, size, mis, mis_data[16]]`) by runtime `ps2autotests` binding and `CALL` observation, resolving the swap in `ps2tek`. Other `FILEIO` function wire structs and `80000003h` IOP Heap wire structs remain **not known**.
- **SIF RPC request and reply wire formats** for `LOADFILE`, `FILEIO` (other than `fno=3`), `IOPHEAP`, `CDVDFSV`, `MCSERV`, and `PADMAN` (the last two are `(todo)` in `ps2tek`, and `ps2tek` notes newer disc `LOADFILE`, `FILEIO`, and `CDVDFSV` modules change their interfaces). Settled one call at a time by tests and `forge-firmware` runs.
- **IOP `THREADMAN` scheduling algorithm, exact 8-byte export-table name strings (beyond `"intrman"` and `"timrman"`), `export_table.mode`, `LIBSD` `entry` bitfield encoding, and IOP module parameter structs** (`ThreadInfo`, `EventParam`, `SemaParam`, `MbxParam`, `FPoolParam`, `VPoolParam`, `SysClock`, `IODevice`, `IOStat`, `Sio2Transfer`, `sceCdRMode`, `sceCdlFILE`, `sceSdBatch`, `sceMcTblGetDir`). Settled by `ps2autotests` IOP tests and boundary runs.
- **IRX relocatable ELF header and relocation types.** Settled by the public ELF32 and MIPS psABI specifications (already listed in [`ATTRIBUTION.md`](../../ATTRIBUTION.md)) and test IRXs built outside the repository with `ps2sdk`.
- **`ROMDIR` padding for non-16-byte-aligned files, end-of-directory rule, `EXTINFO` record format, and `ROMVER` 16-byte format.** Settled by inspecting `IOPRP` images, test builds, and boundary runs.
- **`SYSTEM.CNF` key/value syntax for PS2 discs.** Settled by inspecting an owner's discs or an approved public reference.
- **`SSBUSC`, `EECONF`, `INTRMANP`, `TIMEMANP`, and `DMACMAN` `DPCR3` (`12h`/`13h`).** Marked as needing research or undocumented in `ps2tek`; settled by tests and boundary runs.
- **`SECRMAN` authentication boundary.** Settled only for unencrypted observable responses; encrypted or locked firmware is never broken.
- **PlayStation mode transition (`1F801570h` bit 3 vs `PRId < 0Fh`, `SIF_CTRL` bit 19) and `TBIN` differences.** Deferred until PlayStation compatibility mode is implemented.
