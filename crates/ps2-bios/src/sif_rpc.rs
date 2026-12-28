//! SIF CMD and SIF RPC protocol constants and packet framing helpers
//! (`ps2tek`, "SIF RPC Basics", "SIF RPC Structs and Definitions", "SIF RPC
//! Commands", "SIF RPC System Servers"; `docs/hw/bios.md`).
//!
//! All field offsets follow the documented 32-bit MIPS ABI layout from `ps2tek`.
//! `80000001h` is settled as File I/O (with `fno = 3` write payload layout
//! observed at runtime in `ps2autotests`). Unsettled details (including
//! `SifDmaTransfer.attr` flags, `rmode` bits, `80000003h` `mode` bits beyond
//! bit 31, and remaining per-server RPC payload wire structs for `LOADFILE`,
//! `FILEIO` functions other than `fno = 3`, `PADMAN`, `MCSERV`, and `CDVDFSV`)
//! are explicitly marked **not known** (`docs/hw/bios.md`).

/// System SIF CMD ID: update the EE SIF0 receive address on the IOP.
pub const SIF_CMD_CHANGE_SADDR: u32 = 0x8000_0000;
/// System SIF CMD ID: write a software SIF register (`SREG`).
pub const SIF_CMD_SET_SREG: u32 = 0x8000_0001;
/// System SIF CMD ID: initialize `SIFCMD` (`opt = 0` sets EE addr & `SMFLG |= 20000h`, `opt = 1` finishes).
pub const SIF_CMD_INIT: u32 = 0x8000_0002;
/// System SIF CMD ID: reboot IOP (`UDNL` / `IOPRP`).
pub const SIF_CMD_RESET: u32 = 0x8000_0003;
/// System SIF CMD ID: RPC request end (`REND`).
pub const SIF_CMD_RPC_END: u32 = 0x8000_0008;
/// System SIF CMD ID: RPC bind (`BIND`).
pub const SIF_CMD_RPC_BIND: u32 = 0x8000_0009;
/// System SIF CMD ID: RPC call (`CALL`).
pub const SIF_CMD_RPC_CALL: u32 = 0x8000_000A;
/// System SIF CMD ID: RPC get other data (`OTHER_DATA`).
pub const SIF_CMD_RPC_OTHER_DATA: u32 = 0x8000_000C;
/// System SIF CMD ID: `FILEIO` async operation completion notification (`0x8000_0011`).
pub const SIF_CMD_FIO: u32 = 0x8000_0011;

/// System SIF RPC server ID `80000001h` (`FILEIO` File I/O).
///
/// Settled as File I/O by `ps2autotests` runtime binding and `fno = 3`
/// (`write`) observation, matching `ps2tek`, "SIF RPC Basics" and "SIF RPC
/// System Servers" (resolving the swap in `ps2tek`, "BIOS IOP FILEIO").
pub const SID_FILEIO_80000001: u32 = 0x8000_0001;
/// System SIF RPC server ID `80000003h` (provisional IOP Heap; exact RPC wire
/// structs not known; `docs/hw/bios.md`).
pub const SID_FILEIO_80000003: u32 = 0x8000_0003;
/// System SIF RPC server ID for `LOADFILE` (`ps2tek`, "SIF RPC System Servers").
pub const SID_LOADFILE: u32 = 0x8000_0006;
/// System SIF RPC server ID for `PADMAN` primary server (`ps2tek`).
pub const SID_PADMAN_0: u32 = 0x8000_0100;
/// System SIF RPC server ID for `PADMAN` extension server (`ps2tek`).
pub const SID_PADMAN_1: u32 = 0x8000_0101;
/// Early SDK 1.5 `PADMAN` primary SIF RPC server ID (observed on `Ridge Racer V`, `IOPRP15.IMG`).
pub const SID_PADMAN_EARLY_0: u32 = 0x8000_010F;
/// Early SDK 1.5 `PADMAN` extension SIF RPC server ID (observed on `Ridge Racer V`, `IOPRP15.IMG`).
pub const SID_PADMAN_EARLY_1: u32 = 0x8000_011F;
/// System SIF RPC server ID for `MCSERV` (`ps2tek`).
pub const SID_MCSERV: u32 = 0x8000_0400;
/// System SIF RPC server ID for `CDVDFSV` Init (`ps2tek`).
pub const SID_CDVDFSV_INIT: u32 = 0x8000_0592;
/// System SIF RPC server ID for `CDVDFSV` S-commands (`ps2tek`).
pub const SID_CDVDFSV_SCMD: u32 = 0x8000_0593;
/// System SIF RPC server ID for `CDVDFSV` N-commands (`ps2tek`).
pub const SID_CDVDFSV_NCMD: u32 = 0x8000_0595;
/// System SIF RPC server ID `80000596h` (probed by early SDK 1.6..2.2 titles
/// during `sceCdInit` immediately after `80000592h`).
pub const SID_CDVDFSV_0596: u32 = 0x8000_0596;
/// System SIF RPC server ID for `CDVDFSV` SearchFile (`ps2tek`).
pub const SID_CDVDFSV_SEARCH: u32 = 0x8000_0597;
/// System SIF RPC server ID for `CDVDFSV` DiskReady (`ps2tek`).
pub const SID_CDVDFSV_DISKREADY: u32 = 0x8000_059A;
/// System SIF RPC server ID for `CDVDFSV` DiskReady v2 (SDK 2.7+, observed on
/// `GTA III (Japan)` and `Resident Evil 4` probing `0x8000059C` before `0x8000059A`).
pub const SID_CDVDFSV_DISKREADY_V2: u32 = 0x8000_059C;
/// System SIF RPC server ID for `SDRDRV` (`sceSdRemote` bridge to `LIBSD`).
pub const SID_SDRDRV: u32 = 0x8000_0701;

/// 16-byte `SifCmdHeader` (`ps2tek`, "SIF RPC Structs and Definitions").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SifCmdHeader {
    /// Command packet size in bytes (8-bit field).
    pub psize: u8,
    /// Optional extra payload size in bytes (24-bit field).
    pub dsize: u32,
    /// Destination address of extra payload, if any.
    pub dest: u32,
    /// Command ID (bit 31 set for system commands).
    pub cid: u32,
    /// Command-specific option word.
    pub opt: u32,
}

impl SifCmdHeader {
    /// Encodes this header into 16 little-endian bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        let w0 = u32::from(self.psize) | ((self.dsize & 0x00FF_FFFF) << 8);
        out[0..4].copy_from_slice(&w0.to_le_bytes());
        out[4..8].copy_from_slice(&self.dest.to_le_bytes());
        out[8..12].copy_from_slice(&self.cid.to_le_bytes());
        out[12..16].copy_from_slice(&self.opt.to_le_bytes());
        out
    }

    /// Decodes a 16-byte little-endian `SifCmdHeader`.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; 16]) -> Self {
        let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        Self {
            psize: (w0 & 0xFF) as u8,
            dsize: w0 >> 8,
            dest: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            cid: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            opt: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        }
    }
}

/// `SifDmaTransfer::attr` bit: raise destination-side interrupt (`INT_O`) and
/// terminate the peer receive DMA chain (`END | IRQ`).
pub const SIF_DMA_INT_O: u32 = 0x04;
/// `SifDmaTransfer::attr` bit: end-of-receive-tag (`ERT`, sets `END | IRQ` on
/// the EE destination DMAtag).
pub const SIF_DMA_ERT: u32 = 0x40;

/// 16-byte `SifDmaTransfer` descriptor passed to EE syscall `77h` and IOP
/// `SIFMAN` export `07h` (`ps2tek`, "SIF RPC Structs and Definitions").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SifDmaTransfer {
    /// Source RAM address.
    pub src: u32,
    /// Destination RAM address on the peer processor.
    pub dest: u32,
    /// Transfer size in bytes (rounded up to 16 bytes for SIF0/SIF1).
    pub size: u32,
    /// Transfer attributes (exact bit meanings not known; `docs/hw/bios.md`).
    pub attr: u32,
}

impl SifDmaTransfer {
    /// Encodes this descriptor into 16 little-endian bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.src.to_le_bytes());
        out[4..8].copy_from_slice(&self.dest.to_le_bytes());
        out[8..12].copy_from_slice(&self.size.to_le_bytes());
        out[12..16].copy_from_slice(&self.attr.to_le_bytes());
        out
    }
}

/// `80000009h` SIF RPC `BIND` packet (48 bytes = 3 quadwords; `ps2tek`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SifRpcBindPkt {
    /// Request record ID echoed in `REND`.
    pub rec_id: u32,
    /// Client packet address echoed in `REND`.
    pub pkt_addr: u32,
    /// RPC ID echoed in `REND`.
    pub rpc_id: u32,
    /// Client `SifRpcClientData*` pointer.
    pub client: u32,
    /// Target server ID (`sid`).
    pub sid: u32,
}

impl SifRpcBindPkt {
    /// Encodes a 48-byte quadword-aligned `BIND` packet.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let hdr = SifCmdHeader { psize: 48, dsize: 0, dest: 0, cid: SIF_CMD_RPC_BIND, opt: 0 };
        out[0..16].copy_from_slice(&hdr.to_bytes());
        out[16..20].copy_from_slice(&self.rec_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.pkt_addr.to_le_bytes());
        out[24..28].copy_from_slice(&self.rpc_id.to_le_bytes());
        out[28..32].copy_from_slice(&self.client.to_le_bytes());
        out[32..36].copy_from_slice(&self.sid.to_le_bytes());
        out
    }
}

/// `8000000Ah` SIF RPC `CALL` packet (64 bytes = 4 quadwords; `ps2tek`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SifRpcCallPkt {
    /// Request record ID echoed in `REND`.
    pub rec_id: u32,
    /// Client packet address echoed in `REND`.
    pub pkt_addr: u32,
    /// RPC ID echoed in `REND`.
    pub rpc_id: u32,
    /// Client `SifRpcClientData*` pointer.
    pub client: u32,
    /// Server function index (`fno`).
    pub rpc_number: u32,
    /// Send payload byte length.
    pub send_size: u32,
    /// Client reply destination buffer address (on EE).
    pub receive: u32,
    /// Client reply buffer byte length.
    pub recv_size: u32,
    /// Request mode (`rmode`; exact bit meanings not known).
    pub rmode: u32,
    /// Bound `SifRpcServerData*` pointer returned by `BIND`'s `REND`.
    pub server: u32,
}

impl SifRpcCallPkt {
    /// Encodes a 64-byte quadword-aligned `CALL` packet.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        let hdr = SifCmdHeader { psize: 64, dsize: 0, dest: 0, cid: SIF_CMD_RPC_CALL, opt: 0 };
        out[0..16].copy_from_slice(&hdr.to_bytes());
        out[16..20].copy_from_slice(&self.rec_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.pkt_addr.to_le_bytes());
        out[24..28].copy_from_slice(&self.rpc_id.to_le_bytes());
        out[28..32].copy_from_slice(&self.client.to_le_bytes());
        out[32..36].copy_from_slice(&self.rpc_number.to_le_bytes());
        out[36..40].copy_from_slice(&self.send_size.to_le_bytes());
        out[40..44].copy_from_slice(&self.receive.to_le_bytes());
        out[44..48].copy_from_slice(&self.recv_size.to_le_bytes());
        out[48..52].copy_from_slice(&self.rmode.to_le_bytes());
        out[52..56].copy_from_slice(&self.server.to_le_bytes());
        out
    }
}

/// `80000008h` SIF RPC `REND` packet (48 bytes = 3 quadwords; `ps2tek`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SifRpcRendPkt {
    /// Common 16-byte `SifCmdHeader`.
    pub header: SifCmdHeader,
    /// Echoed record ID.
    pub rec_id: u32,
    /// Echoed client packet address.
    pub pkt_addr: u32,
    /// Echoed RPC ID.
    pub rpc_id: u32,
    /// Client pointer.
    pub client: u32,
    /// Command ID that triggered this `REND` (`80000009h` BIND or `8000000Ah` CALL).
    pub trigger_cid: u32,
    /// IOP `SifRpcServerData*` pointer.
    pub server: u32,
    /// Server input/output buffer pointer on the IOP.
    pub buff: u32,
    /// Server cancel buffer pointer on the IOP.
    pub cbuff: u32,
}

impl SifRpcRendPkt {
    /// Decodes a 48-byte `REND` packet written into EE RAM over SIF0.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; 48]) -> Self {
        let hdr_arr: [u8; 16] = bytes[0..16].try_into().unwrap_or([0; 16]);
        let rd =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        Self {
            header: SifCmdHeader::from_bytes(&hdr_arr),
            rec_id: rd(16),
            pkt_addr: rd(20),
            rpc_id: rd(24),
            client: rd(28),
            trigger_cid: rd(32),
            server: rd(36),
            buff: rd(40),
            cbuff: rd(44),
        }
    }
}

/// Encodes a 32-byte `80000002h` `SIFCMD_INIT` packet (`opt = 0` or `1`,
/// `buff = ee_recv_addr`; `ps2tek`, "SIF RPC Commands").
#[must_use]
pub fn encode_init_pkt(opt: u32, ee_recv_addr: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    let hdr = SifCmdHeader { psize: 32, dsize: 0, dest: 0, cid: SIF_CMD_INIT, opt };
    out[0..16].copy_from_slice(&hdr.to_bytes());
    out[16..20].copy_from_slice(&ee_recv_addr.to_le_bytes());
    out
}

/// Encodes a 32-byte `80000001h` `SET_SREG` packet (`index`, `value`; `ps2tek`).
#[must_use]
pub fn encode_sreg_pkt(index: u32, value: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    let hdr = SifCmdHeader { psize: 32, dsize: 0, dest: 0, cid: SIF_CMD_SET_SREG, opt: 0 };
    out[0..16].copy_from_slice(&hdr.to_bytes());
    out[16..20].copy_from_slice(&index.to_le_bytes());
    out[20..24].copy_from_slice(&value.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sif_cmd_header_and_rpc_packets_encode_and_decode_exact_offsets() {
        let hdr = SifCmdHeader {
            psize: 48,
            dsize: 0x0012_3456,
            dest: 0x0000_5000,
            cid: SIF_CMD_RPC_BIND,
            opt: 0xABCD,
        };
        let raw = hdr.to_bytes();
        assert_eq!(SifCmdHeader::from_bytes(&raw), hdr);

        let bind = SifRpcBindPkt {
            rec_id: 1,
            pkt_addr: 0x0015_0000,
            rpc_id: 2,
            client: 0x0016_0000,
            sid: SID_LOADFILE,
        }
        .to_bytes();
        assert_eq!(u32::from_le_bytes(bind[8..12].try_into().unwrap()), SIF_CMD_RPC_BIND);
        assert_eq!(u32::from_le_bytes(bind[28..32].try_into().unwrap()), 0x0016_0000);
        assert_eq!(u32::from_le_bytes(bind[32..36].try_into().unwrap()), SID_LOADFILE);

        let call = SifRpcCallPkt {
            rec_id: 3,
            pkt_addr: 0x0015_0100,
            rpc_id: 4,
            client: 0x0016_0000,
            rpc_number: 0,
            send_size: 32,
            receive: 0x0022_0000,
            recv_size: 16,
            rmode: 0,
            server: 0x0000_8000,
        }
        .to_bytes();
        assert_eq!(u32::from_le_bytes(call[8..12].try_into().unwrap()), SIF_CMD_RPC_CALL);
        assert_eq!(u32::from_le_bytes(call[40..44].try_into().unwrap()), 0x0022_0000);
        assert_eq!(u32::from_le_bytes(call[52..56].try_into().unwrap()), 0x0000_8000);

        let mut rend_raw = [0u8; 48];
        rend_raw[0..16].copy_from_slice(
            &SifCmdHeader { psize: 48, dsize: 0, dest: 0, cid: SIF_CMD_RPC_END, opt: 0 }.to_bytes(),
        );
        rend_raw[28..32].copy_from_slice(&0x0016_0000u32.to_le_bytes());
        rend_raw[32..36].copy_from_slice(&SIF_CMD_RPC_BIND.to_le_bytes());
        rend_raw[36..40].copy_from_slice(&0x0000_8000u32.to_le_bytes());
        rend_raw[40..44].copy_from_slice(&0x0000_8100u32.to_le_bytes());
        let rend = SifRpcRendPkt::from_bytes(&rend_raw);
        assert_eq!(rend.header.cid, SIF_CMD_RPC_END);
        assert_eq!(rend.trigger_cid, SIF_CMD_RPC_BIND);
        assert_eq!(rend.server, 0x0000_8000);
        assert_eq!(rend.buff, 0x0000_8100);
    }
}
