//! Embedded precompiled Vulkan 1.1 SPIR-V shaders for `ps2-gs-vk`.

pub const RASTER_VERT: &[u8] = include_bytes!("../shaders/spv/raster_vert.spv");
pub const RASTER_FRAG: &[u8] = include_bytes!("../shaders/spv/raster_frag.spv");
pub const VRAM_BLIT_COMP: &[u8] = include_bytes!("../shaders/spv/vram_blit.spv");
pub const TEX_DECODE_COMP: &[u8] = include_bytes!("../shaders/spv/tex_decode.spv");
pub const DEINTERLACE_COMP: &[u8] = include_bytes!("../shaders/spv/deinterlace.spv");
pub const FXAA_COMP: &[u8] = include_bytes!("../shaders/spv/fxaa.spv");

/// Converts a SPIR-V byte slice into little-endian `u32` words.
#[must_use]
pub fn to_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "SPIR-V byte length must be a multiple of 4");
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_spirv_modules_have_valid_magic_and_sums_manifest() {
        for (name, bytes) in [
            ("raster_vert.spv", RASTER_VERT),
            ("raster_frag.spv", RASTER_FRAG),
            ("vram_blit.spv", VRAM_BLIT_COMP),
            ("tex_decode.spv", TEX_DECODE_COMP),
            ("deinterlace.spv", DEINTERLACE_COMP),
            ("fxaa.spv", FXAA_COMP),
        ] {
            let words = to_words(bytes);
            assert!(words.len() >= 5, "{name} too short");
            assert_eq!(words[0], 0x0723_0203, "{name} missing SPIR-V magic");
        }
        let sums = include_str!("../shaders/spv/SUMS");
        for spv in [
            "raster_vert.spv",
            "raster_frag.spv",
            "vram_blit.spv",
            "tex_decode.spv",
            "deinterlace.spv",
            "fxaa.spv",
        ] {
            assert!(sums.contains(spv), "spv/SUMS missing {spv}");
        }
    }
}
