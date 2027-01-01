//! Exact 1x software rasterizer for GS primitives and per-pixel pipeline.
//!
//! Rasterizes Points, Lines, LineStrips, Triangles, TriangleStrips,
//! TriangleFans, and Sprites through scissor, texturing, fog, alpha test,
//! destination alpha test, depth test, alpha blending (`COLCLAMP`), and
//! framebuffer/Z-buffer masking, following ps2tek ("GS Primitives", "GS Vertex
//! Attributes", "GS Frame and Z Buffers", "GS Textures", "GS Fog", "GS Alpha
//! Blending", "GS Tests and Pixel Control").
//!
//! **Provisional fill rules (not specified in ps2tek):**
//! - Triangles use a 64-bit integer edge-function top-left fill rule evaluated
//!   at pixel centers `(px * 16 + 8, py * 16 + 8)` with no backface culling
//!   (ps2tek notes the GS has no native culling).
//! - Sprites cover `[ceil(min/16)..ceil(max/16))` along X and Y so adjacent
//!   integer-aligned sprites (such as 64x32 clear tiles) leave no gaps or
//!   overlaps, and take texture coordinates at integer pixels, as games' sprites
//!   need (`docs/hw/gs.md`, "Where a pixel is sampled").
//! - Lines use major-axis integer DDA between `(sx >> 4, sy >> 4)` endpoints.
//! - Flat-shaded triangles and lines hold the provoking (last) vertex's RGBA
//!   while interpolating Z and fog per pixel; sprites use the provoking
//!   (second) vertex's RGBA, Z, and fog. ps2autotests `gs/` will verify
//!   subpixel tie-breaking and edge cases.

use crate::regs::{Context, DrawAttrs, PrimType, TestConfig, Tex0Config, Vertex};
use crate::texture::{
    ClampConfig, ClutCache, FAST_PSM_CT4, FAST_PSM_CT8, FAST_PSM_CT16, FAST_PSM_CT32,
    FAST_PSM_OTHER, TexSampler, apply_color_function, sample_texture_decoded, select_bilinear,
};
use crate::vram::{
    Psm, RowCt32, VRAM_LEN, mask_z_for_psm, read_fb_rgba32, read_pixel_raw, write_fb_rgba32,
    write_pixel_raw,
};

/// Shared per-draw state passed into the rasterizer.
pub struct DrawEnv<'a> {
    /// 4 MB VRAM.
    pub vram: &'a mut [u8],
    /// CLUT cache.
    pub clut: &'a ClutCache,
    /// Active drawing context (`ctx[0]` or `ctx[1]`).
    pub ctx: Context,
    /// Decoded `PRIM`/`PRMODE` attributes.
    pub attrs: DrawAttrs,
    /// `TEXA` register (`TA0` bits 0..=7, `AEM` bit 15, `TA1` bits 32..=39).
    pub texa: u64,
    /// `FOGCOL` register (bits 0..=7 R, 8..=15 G, 16..=23 B).
    pub fogcol: u64,
    /// `COLCLAMP` register (bit 0: `1` = clamp `[0, 255]`, `0` = AND `0xFF`).
    pub colclamp: u64,
    /// `PABE` register (bit 0: per-pixel alpha blending enable).
    pub pabe: u64,
    /// `SCANMSK` register (bits 0..=1: `2` = mask even Y, `3` = mask odd Y).
    pub scanmsk: u64,
}

/// Interpolated fragment input to the per-pixel pipeline.
#[derive(Clone, Copy)]
struct Fragment {
    x: i32,
    y: i32,
    z: u32,
    rgba: [u8; 4],
    fog: u8,
    u: f32,
    v: f32,
    q: f32,
}

/// Pre-decoded per-primitive context state hoisted out of the pixel loop.
#[derive(Clone, Copy)]
struct ShadeState {
    sx0: i32,
    sy0: i32,
    sx1: i32,
    sy1: i32,
    tex0: Tex0Config,
    tex1: u64,
    clamp: ClampConfig,
    texa: u64,
    sampler: TexSampler,
    test: TestConfig,
    fbp: u32,
    fbw: u32,
    fpsm: Psm,
    fb_mask: u32,
    zbp: u32,
    zpsm: Psm,
    zbuf_masked: bool,
    alpha_params: (u8, u8, u8, u8, u8),
    fog_rgb: [u32; 3],
    colclamp: bool,
    pabe: bool,
    fba: bool,
    scanmsk: u8,
}

impl ShadeState {
    #[inline]
    fn from_env(env: &DrawEnv<'_>) -> Self {
        let (sx0, sy0, sx1, sy1) = env.ctx.scissor_rect();
        let tex0 = Tex0Config::from_u64(env.ctx.tex0);
        let tex1 = env.ctx.tex1;
        let clamp = ClampConfig::from_u64(env.ctx.clamp);
        let texa = env.texa;
        Self {
            sx0,
            sy0,
            sx1,
            sy1,
            tex0,
            tex1,
            clamp,
            texa,
            sampler: TexSampler::new(tex0, tex1, clamp, texa),
            test: TestConfig::from_u64(env.ctx.test),
            fbp: env.ctx.frame_base_blocks(),
            fbw: env.ctx.frame_width_blocks(),
            fpsm: env.ctx.frame_psm(),
            fb_mask: env.ctx.frame_mask(),
            zbp: env.ctx.zbuf_base_blocks(),
            zpsm: env.ctx.zbuf_psm(),
            zbuf_masked: env.ctx.zbuf_masked(),
            alpha_params: env.ctx.alpha_params(),
            fog_rgb: [
                (env.fogcol & 0xFF) as u32,
                ((env.fogcol >> 8) & 0xFF) as u32,
                ((env.fogcol >> 16) & 0xFF) as u32,
            ],
            colclamp: (env.colclamp & 1) != 0,
            pabe: (env.pabe & 1) != 0,
            fba: (env.ctx.fba & 1) != 0,
            scanmsk: (env.scanmsk & 3) as u8,
        }
    }
}

/// Dispatches rasterization for a completed primitive.
pub fn draw_primitive(env: &mut DrawEnv<'_>, vertices: &[Vertex; 3], count: u8) {
    let state = ShadeState::from_env(env);
    match env.attrs.prim_type {
        PrimType::Point if count >= 1 => draw_point(env, &state, vertices[0]),
        PrimType::Line | PrimType::LineStrip if count >= 2 => {
            draw_line(env, &state, vertices[0], vertices[1]);
        }
        PrimType::Triangle | PrimType::TriangleStrip | PrimType::TriangleFan if count >= 3 => {
            draw_triangle(env, &state, vertices[0], vertices[1], vertices[2]);
        }
        PrimType::Sprite if count >= 2 => draw_sprite(env, &state, vertices[0], vertices[1]),
        _ => {}
    }
}

/// Rasterizes a single point primitive (ps2tek, "GS Primitives").
fn draw_point(env: &mut DrawEnv<'_>, state: &ShadeState, v0: Vertex) {
    let (u, v, q) = vertex_uv(v0, env.attrs.use_uv, state.tex0);
    let frag = Fragment {
        x: v0.sx >> 4,
        y: v0.sy >> 4,
        z: v0.z,
        rgba: [v0.r, v0.g, v0.b, v0.a],
        fog: v0.fog,
        u,
        v,
        q,
    };
    shade_pixel(env, state, frag);
}

/// Rasterizes an axis-aligned 2D sprite defined by two opposite corners
/// (ps2tek, "GS Primitives").
fn draw_sprite(env: &mut DrawEnv<'_>, state: &ShadeState, v0: Vertex, v1: Vertex) {
    if state.test.zte && state.test.ztst == 0 {
        return;
    }

    let min_x = (v0.sx.min(v1.sx) + 15) >> 4;
    let max_x = (v0.sx.max(v1.sx) + 15) >> 4;
    let min_y = (v0.sy.min(v1.sy) + 15) >> 4;
    let max_y = (v0.sy.max(v1.sy) + 15) >> 4;

    let x_start = min_x.max(state.sx0).max(0);
    let x_end = max_x.min(state.sx1 + 1);
    let y_start = min_y.max(state.sy0).max(0);
    let y_end = max_y.min(state.sy1 + 1);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let tex0 = state.tex0;
    let u0 = f32::from(v0.u) / 16.0;
    let v_0 = f32::from(v0.v) / 16.0;
    let u1 = f32::from(v1.u) / 16.0;
    let v_1 = f32::from(v1.v) / 16.0;
    let s0 = f32::from_bits(v0.s_bits);
    let t0 = f32::from_bits(v0.t_bits);
    let s1 = f32::from_bits(v1.s_bits);
    let t1 = f32::from_bits(v1.t_bits);
    // GS sprites take Q from the provoking (second) vertex.
    let q1 = f32::from_bits(v1.q_bits);
    let span_x = (v1.sx - v0.sx) as f32 / 16.0;
    let span_y = (v1.sy - v0.sy) as f32 / 16.0;
    let origin_x = v0.sx as f32 / 16.0;
    let origin_y = v0.sy as f32 / 16.0;
    // Sprites are flat-shaded using the provoking (second) vertex's color, Z,
    // and fog.
    let rgba = [v1.r, v1.g, v1.b, v1.a];
    let z = v1.z;
    let fog = v1.fog;

    // Fast path 1: untextured 32-bit FB sprites (solid fills, clears, and
    // alpha-blended full-screen overlays/fades) with unconditional Z test and
    // no fog.
    if !env.attrs.textured
        && !env.attrs.fog
        && state.fpsm == Psm::Ct32
        && (!state.test.zte || state.test.ztst == 1)
        && env.vram.len() >= VRAM_LEN
    {
        draw_sprite_untextured_ct32(env, state, x_start, x_end, y_start, y_end, rgba, z);
        return;
    }

    let inv_span_x = if span_x != 0.0 { 1.0 / span_x } else { 0.0 };
    let inv_span_y = if span_y != 0.0 { 1.0 / span_y } else { 0.0 };
    let du_dx = (u1 - u0) * inv_span_x;
    let ds_dx = (s1 - s0) * inv_span_x;
    let inv_q1_w = if q1 != 0.0 && q1.is_finite() { (tex0.width as f32) / q1 } else { 0.0 };
    let inv_q1_h = if q1 != 0.0 && q1.is_finite() { (tex0.height as f32) / q1 } else { 0.0 };

    let self_overlap = env.attrs.textured
        && state.fbp == state.tex0.tbp0
        && state.fbw == state.tex0.tbw.max(1)
        && state.fpsm == state.tex0.psm;

    // Fast path 2: textured UV or STQ sprites into 32-bit FB with unconditional
    // Z test and no fog (supports DATE). Because sprite Q is constant (`q1`),
    // STQ coordinates are linear in (x, y) just like UV. Hoists texture row
    // swizzle, PSM dispatch, and bilinear selection per primitive/scanline.
    // Self-overlapping sprites fall through to the scanline-buffered loop below
    // so read-before-write matches hardware.
    if env.attrs.textured
        && !self_overlap
        && !env.attrs.fog
        && state.fpsm == Psm::Ct32
        && (!state.test.zte || state.test.ztst == 1)
        && env.vram.len() >= VRAM_LEN
    {
        let bilinear = if env.attrs.use_uv {
            state.sampler.fixed_bilinear.unwrap_or_else(|| select_bilinear(state.tex1, 1.0))
        } else {
            state.sampler.is_bilinear_for_q(q1)
        };
        let tx0 = (x_start as f32 - origin_x) * inv_span_x;
        let (u_start, u_step, u_scale, sv0, sv1, v_scale) = if env.attrs.use_uv {
            (u0 + (u1 - u0) * tx0, du_dx, 1.0f32, v_0, v_1, 1.0f32)
        } else {
            (s0 + (s1 - s0) * tx0, ds_dx, inv_q1_w, t0, t1, inv_q1_h)
        };
        draw_sprite_tex_ct32(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, u_step, u_scale, sv0,
            sv1, v_scale, origin_y, inv_span_y, bilinear,
        );
        return;
    }

    let mut row_texels =
        if self_overlap { Vec::with_capacity((x_end - x_start) as usize) } else { Vec::new() };

    for py in y_start..y_end {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            continue;
        }
        let ty = (py as f32 - origin_y) * inv_span_y;
        let tx0 = (x_start as f32 - origin_x) * inv_span_x;
        let mut cur_u = u0 + (u1 - u0) * tx0;
        let cur_v = v_0 + (v_1 - v_0) * ty;
        let mut cur_s = s0 + (s1 - s0) * tx0;
        let cur_t = t0 + (t1 - t0) * ty;
        let tv_stq = cur_t * inv_q1_h;
        if self_overlap {
            // Mirror GS on-chip texture-cache reads across a self-overlapping horizontal
            // sprite strip (e.g. +8px PSMCT16 channel shifts) so earlier writes on the
            // same scanline do not corrupt later texel fetches in the same strip.
            row_texels.clear();
            for _ in x_start..x_end {
                let (tu, tv, tq) = if env.attrs.use_uv {
                    let res = (cur_u, cur_v, 1.0);
                    cur_u += du_dx;
                    res
                } else {
                    let res = (cur_s * inv_q1_w, tv_stq, q1);
                    cur_s += ds_dx;
                    res
                };
                let texel = if env.vram.len() >= VRAM_LEN {
                    let vram_words = env.vram[..VRAM_LEN].as_chunks::<4>().0;
                    state.sampler.sample_words(vram_words, env.clut, tu, tv, tq)
                } else {
                    sample_texture_decoded(
                        env.vram,
                        env.clut,
                        state.tex0,
                        state.tex1,
                        state.clamp,
                        state.texa,
                        tu,
                        tv,
                        tq,
                    )
                };
                row_texels.push(texel);
            }
            for (i, px) in (x_start..x_end).enumerate() {
                let frag = Fragment { x: px, y: py, z, rgba, fog, u: 0.0, v: 0.0, q: 1.0 };
                shade_pixel_clipped_with_texel(env, state, frag, Some(row_texels[i]));
            }
            continue;
        }
        for px in x_start..x_end {
            let (tu, tv, tq) = if !env.attrs.textured {
                (0.0, 0.0, 1.0)
            } else if env.attrs.use_uv {
                let res = (cur_u, cur_v, 1.0);
                cur_u += du_dx;
                res
            } else {
                let res = (cur_s * inv_q1_w, tv_stq, q1);
                cur_s += ds_dx;
                res
            };
            let frag = Fragment { x: px, y: py, z, rgba, fog, u: tu, v: tv, q: tq };
            shade_pixel_clipped(env, state, frag);
        }
    }
}

/// Fast path for untextured `PSMCT32` sprites (solid clears and alpha-blended
/// fills) using row-hoisted VRAM addressing. Bit-identical to `shade_pixel`.
#[allow(clippy::too_many_arguments)]
fn draw_sprite_untextured_ct32(
    env: &mut DrawEnv<'_>,
    state: &ShadeState,
    x_start: i32,
    x_end: i32,
    y_start: i32,
    y_end: i32,
    rgba: [u8; 4],
    z: u32,
) {
    let mut write_fb = true;
    let mut write_zb = true;
    let mut write_alpha = true;
    if state.test.ate && !alpha_test_passes(rgba[3], state.test.atst, state.test.aref) {
        match state.test.afail {
            0 => return,
            1 => write_zb = false,
            2 => write_fb = false,
            _ => {
                write_zb = false;
                write_alpha = false;
            }
        }
    }
    let do_zb = write_zb && !state.zbuf_masked;
    let masked_z = mask_z_for_psm(z, state.zpsm);
    let fast_z32 = do_zb && state.zpsm == Psm::Z32;
    let do_blend = env.attrs.alpha_blend && (!state.pabe || (rgba[3] & 0x80) != 0);
    let mask = state.fb_mask;
    let date = state.test.date;
    let datm = state.test.datm;

    if !date && !do_blend && write_alpha && mask == 0 {
        let out_a = if state.fba { rgba[3] | 0x80 } else { rgba[3] };
        let final_bytes = [rgba[0], rgba[1], rgba[2], out_a];
        let z_bytes = masked_z.to_le_bytes();
        if !do_zb || fast_z32 {
            let vram_words = env.vram[..VRAM_LEN].as_chunks_mut::<4>().0;
            for py in y_start as u32..y_end as u32 {
                if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
                    continue;
                }
                let fb_row = RowCt32::new(state.fbp, state.fbw, py, 0);
                if fast_z32 {
                    let z_row = RowCt32::new(state.zbp, state.fbw, py, 24);
                    for px in x_start as u32..x_end as u32 {
                        if write_fb {
                            vram_words[fb_row.word_addr(px)] = final_bytes;
                        }
                        vram_words[z_row.word_addr(px)] = z_bytes;
                    }
                } else if write_fb {
                    for px in x_start as u32..x_end as u32 {
                        vram_words[fb_row.word_addr(px)] = final_bytes;
                    }
                }
            }
            return;
        }
        for py in y_start as u32..y_end as u32 {
            if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
                continue;
            }
            let fb_row = RowCt32::new(state.fbp, state.fbw, py, 0);
            for px in x_start as u32..x_end as u32 {
                if write_fb {
                    let off = fb_row.word_addr(px) * 4;
                    env.vram[off..off + 4].copy_from_slice(&final_bytes);
                }
                write_pixel_raw(env.vram, state.zbp, state.fbw, state.zpsm, px, py, masked_z);
            }
        }
        return;
    }

    let (sa, sb, sc, sd, fix) = state.alpha_params;
    let clamp = state.colclamp;
    let bmode = BlendMode::from_params(sa, sb, sd, clamp);
    let src_r = i32::from(rgba[0]);
    let src_g = i32::from(rgba[1]);
    let src_b = i32::from(rgba[2]);
    let src_a = i32::from(rgba[3]);
    let out_a_const = if state.fba { rgba[3] | 0x80 } else { rgba[3] };
    let z_bytes = masked_z.to_le_bytes();

    // Tight inner loop for the dominant full-screen alpha-blended fill case
    // (no DATE, no Z write, no FB mask, write_fb && write_alpha && do_blend, constant C).
    if !date && write_fb && write_alpha && do_blend && !do_zb && mask == 0 && sc != 1 {
        let c_val = match sc {
            0 => src_a,
            2 => i32::from(fix),
            _ => 0,
        };
        let vram_words = env.vram[..VRAM_LEN].as_chunks_mut::<4>().0;
        for py in y_start as u32..y_end as u32 {
            if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
                continue;
            }
            let fb_row = RowCt32::new(state.fbp, state.fbw, py, 0);
            for px in x_start as u32..x_end as u32 {
                let waddr = fb_row.word_addr(px);
                let dst = vram_words[waddr];
                let [r, g, b] = blend_rgb_hoisted(
                    bmode,
                    sa,
                    sb,
                    sd,
                    clamp,
                    [src_r, src_g, src_b],
                    [dst[0], dst[1], dst[2]],
                    c_val,
                );
                vram_words[waddr] = [r, g, b, out_a_const];
            }
        }
        return;
    }

    for py in y_start as u32..y_end as u32 {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            continue;
        }
        let fb_row = RowCt32::new(state.fbp, state.fbw, py, 0);
        if !do_zb || fast_z32 {
            let z_row = RowCt32::new(state.zbp, state.fbw, py, 24);
            let vram_words = env.vram[..VRAM_LEN].as_chunks_mut::<4>().0;
            for px in x_start as u32..x_end as u32 {
                let waddr = fb_row.word_addr(px);
                let dst_rgba32 =
                    if date || write_fb { u32::from_le_bytes(vram_words[waddr]) } else { 0 };
                if date && (((dst_rgba32 >> 31) & 1) as u8) != datm {
                    continue;
                }
                if write_fb {
                    let mut r = rgba[0];
                    let mut g = rgba[1];
                    let mut b = rgba[2];
                    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as u8;
                    if do_blend {
                        let c_val = match sc {
                            0 => src_a,
                            1 => i32::from(dst_a),
                            2 => i32::from(fix),
                            _ => 0,
                        };
                        let [br, bg, bb] = blend_rgb_hoisted(
                            bmode,
                            sa,
                            sb,
                            sd,
                            clamp,
                            [src_r, src_g, src_b],
                            [
                                (dst_rgba32 & 0xFF) as u8,
                                ((dst_rgba32 >> 8) & 0xFF) as u8,
                                ((dst_rgba32 >> 16) & 0xFF) as u8,
                            ],
                            c_val,
                        );
                        r = br;
                        g = bg;
                        b = bb;
                    }
                    let out_a = if write_alpha { out_a_const } else { dst_a };
                    let new_rgba32 = u32::from(r)
                        | (u32::from(g) << 8)
                        | (u32::from(b) << 16)
                        | (u32::from(out_a) << 24);
                    let final_rgba32 = (new_rgba32 & !mask) | (dst_rgba32 & mask);
                    vram_words[waddr] = final_rgba32.to_le_bytes();
                }
                if fast_z32 {
                    vram_words[z_row.word_addr(px)] = z_bytes;
                }
            }
        } else {
            for px in x_start as u32..x_end as u32 {
                let off = fb_row.word_addr(px) * 4;
                let dst_rgba32 = if date || write_fb {
                    u32::from_le_bytes([
                        env.vram[off],
                        env.vram[off + 1],
                        env.vram[off + 2],
                        env.vram[off + 3],
                    ])
                } else {
                    0
                };
                if date && (((dst_rgba32 >> 31) & 1) as u8) != datm {
                    continue;
                }
                if write_fb {
                    let mut r = rgba[0];
                    let mut g = rgba[1];
                    let mut b = rgba[2];
                    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as u8;
                    if do_blend {
                        let c_val = match sc {
                            0 => src_a,
                            1 => i32::from(dst_a),
                            2 => i32::from(fix),
                            _ => 0,
                        };
                        let [br, bg, bb] = blend_rgb_hoisted(
                            bmode,
                            sa,
                            sb,
                            sd,
                            clamp,
                            [src_r, src_g, src_b],
                            [
                                (dst_rgba32 & 0xFF) as u8,
                                ((dst_rgba32 >> 8) & 0xFF) as u8,
                                ((dst_rgba32 >> 16) & 0xFF) as u8,
                            ],
                            c_val,
                        );
                        r = br;
                        g = bg;
                        b = bb;
                    }
                    let out_a = if write_alpha { out_a_const } else { dst_a };
                    let new_rgba32 = u32::from(r)
                        | (u32::from(g) << 8)
                        | (u32::from(b) << 16)
                        | (u32::from(out_a) << 24);
                    let final_rgba32 = (new_rgba32 & !mask) | (dst_rgba32 & mask);
                    env.vram[off..off + 4].copy_from_slice(&final_rgba32.to_le_bytes());
                }
                write_pixel_raw(env.vram, state.zbp, state.fbw, state.zpsm, px, py, masked_z);
            }
        }
    }
}

/// Fast path for textured `UV`/`STQ` sprites targeting `PSMCT32` with
/// unconditional Z test and no fog (supports `DATE`). Hoists texture row
/// swizzle, PSM dispatch, and bilinear selection per primitive/scanline.
#[allow(clippy::too_many_arguments)]
fn draw_sprite_tex_ct32(
    env: &mut DrawEnv<'_>,
    state: &ShadeState,
    x_start: i32,
    x_end: i32,
    y_start: i32,
    y_end: i32,
    rgba: [u8; 4],
    z: u32,
    u_start: f32,
    du_dx: f32,
    u_scale: f32,
    v_0: f32,
    v_1: f32,
    v_scale: f32,
    origin_y: f32,
    inv_span_y: f32,
    bilinear: bool,
) {
    match (state.sampler.fast_psm(), bilinear) {
        (FAST_PSM_CT32, false) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT32, false>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT32, true) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT32, true>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT8, false) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT8, false>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT8, true) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT8, true>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT4, false) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT4, false>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT4, true) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT4, true>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT16, false) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT16, false>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (FAST_PSM_CT16, true) => draw_sprite_tex_ct32_inst::<FAST_PSM_CT16, true>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (_, false) => draw_sprite_tex_ct32_inst::<FAST_PSM_OTHER, false>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
        (_, true) => draw_sprite_tex_ct32_inst::<FAST_PSM_OTHER, true>(
            env, state, x_start, x_end, y_start, y_end, rgba, z, u_start, du_dx, u_scale, v_0, v_1,
            v_scale, origin_y, inv_span_y,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_sprite_tex_ct32_inst<const PSM: u8, const BILINEAR: bool>(
    env: &mut DrawEnv<'_>,
    state: &ShadeState,
    x_start: i32,
    x_end: i32,
    y_start: i32,
    y_end: i32,
    rgba: [u8; 4],
    z: u32,
    u_start: f32,
    du_dx: f32,
    u_scale: f32,
    v_0: f32,
    v_1: f32,
    v_scale: f32,
    origin_y: f32,
    inv_span_y: f32,
) {
    let sampler = state.sampler;
    let tfx = state.tex0.tfx;
    let tcc_rgba = state.tex0.tcc_rgba;
    let test = state.test;
    let mask = state.fb_mask;
    let alpha_blend = env.attrs.alpha_blend;
    let (sa, sb, sc, sd, fix) = state.alpha_params;
    let clamp = state.colclamp;
    let bmode = BlendMode::from_params(sa, sb, sd, clamp);
    let pabe = state.pabe;
    let fba = state.fba;
    let zbuf_masked = state.zbuf_masked;
    let zpsm = state.zpsm;
    let masked_z = mask_z_for_psm(z, zpsm);
    let fast_z32 = !zbuf_masked && zpsm == Psm::Z32;
    let z_bytes = masked_z.to_le_bytes();

    for py in y_start..y_end {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            continue;
        }
        let ty = (py as f32 - origin_y) * inv_span_y;
        let cur_v = (v_0 + (v_1 - v_0) * ty) * v_scale;
        let (row0, row1, fy) = if BILINEAR {
            sampler.prepare_bilinear_rows(cur_v)
        } else {
            let r = sampler.prepare_nearest_row(cur_v);
            (r, r, 0)
        };
        let py_u = py as u32;
        let fb_row = RowCt32::new(state.fbp, state.fbw, py_u, 0);
        let z_row = RowCt32::new(state.zbp, state.fbw, py_u, 24);
        let mut cur_u = u_start;

        if zbuf_masked || fast_z32 {
            let vram_words = env.vram[..VRAM_LEN].as_chunks_mut::<4>().0;
            for px in x_start as u32..x_end as u32 {
                let u = cur_u * u_scale;
                cur_u += du_dx;
                let waddr = fb_row.word_addr(px);
                let mut dst_rgba32 = 0u32;
                let mut dst_loaded = false;
                if test.date {
                    dst_rgba32 = u32::from_le_bytes(vram_words[waddr]);
                    dst_loaded = true;
                    if (((dst_rgba32 >> 31) & 1) as u8) != test.datm {
                        continue;
                    }
                }
                let texel = sampler
                    .sample_row_psm::<PSM, BILINEAR>(vram_words, env.clut, &row0, &row1, u, fy);
                let mut color = apply_color_function(tfx, tcc_rgba, rgba, texel);
                let mut write_fb = true;
                let mut write_zb = true;
                let mut write_alpha = true;
                if test.ate && !alpha_test_passes(color[3], test.atst, test.aref) {
                    match test.afail {
                        0 => continue,
                        1 => write_zb = false,
                        2 => write_fb = false,
                        _ => {
                            write_zb = false;
                            write_alpha = false;
                        }
                    }
                }
                if write_fb {
                    let do_blend = alpha_blend && (!pabe || (color[3] & 0x80) != 0);
                    let need_dst = do_blend || !write_alpha || mask != 0;
                    if need_dst && !dst_loaded {
                        dst_rgba32 = u32::from_le_bytes(vram_words[waddr]);
                    }
                    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as u8;
                    if do_blend {
                        let c_val = match sc {
                            0 => i32::from(color[3]),
                            1 => i32::from(dst_a),
                            2 => i32::from(fix),
                            _ => 0,
                        };
                        let [br, bg, bb] = blend_rgb_hoisted(
                            bmode,
                            sa,
                            sb,
                            sd,
                            clamp,
                            [i32::from(color[0]), i32::from(color[1]), i32::from(color[2])],
                            [
                                (dst_rgba32 & 0xFF) as u8,
                                ((dst_rgba32 >> 8) & 0xFF) as u8,
                                ((dst_rgba32 >> 16) & 0xFF) as u8,
                            ],
                            c_val,
                        );
                        color[0] = br;
                        color[1] = bg;
                        color[2] = bb;
                    }
                    let out_a = if write_alpha {
                        if fba { color[3] | 0x80 } else { color[3] }
                    } else {
                        dst_a
                    };
                    let new_rgba32 = u32::from(color[0])
                        | (u32::from(color[1]) << 8)
                        | (u32::from(color[2]) << 16)
                        | (u32::from(out_a) << 24);
                    let final_rgba32 = if mask == 0 {
                        new_rgba32
                    } else {
                        (new_rgba32 & !mask) | (dst_rgba32 & mask)
                    };
                    vram_words[waddr] = final_rgba32.to_le_bytes();
                }
                if fast_z32 && write_zb {
                    vram_words[z_row.word_addr(px)] = z_bytes;
                }
            }
        } else {
            for px in x_start as u32..x_end as u32 {
                let u = cur_u * u_scale;
                cur_u += du_dx;
                let off = fb_row.word_addr(px) * 4;
                let mut dst_rgba32 = 0u32;
                let mut dst_loaded = false;
                if test.date {
                    dst_rgba32 = u32::from_le_bytes([
                        env.vram[off],
                        env.vram[off + 1],
                        env.vram[off + 2],
                        env.vram[off + 3],
                    ]);
                    dst_loaded = true;
                    if (((dst_rgba32 >> 31) & 1) as u8) != test.datm {
                        continue;
                    }
                }
                let texel = {
                    let vram_words = env.vram[..VRAM_LEN].as_chunks::<4>().0;
                    sampler
                        .sample_row_psm::<PSM, BILINEAR>(vram_words, env.clut, &row0, &row1, u, fy)
                };
                let mut color = apply_color_function(tfx, tcc_rgba, rgba, texel);
                let mut write_fb = true;
                let mut write_zb = true;
                let mut write_alpha = true;
                if test.ate && !alpha_test_passes(color[3], test.atst, test.aref) {
                    match test.afail {
                        0 => continue,
                        1 => write_zb = false,
                        2 => write_fb = false,
                        _ => {
                            write_zb = false;
                            write_alpha = false;
                        }
                    }
                }
                if write_fb {
                    let do_blend = alpha_blend && (!pabe || (color[3] & 0x80) != 0);
                    let need_dst = do_blend || !write_alpha || mask != 0;
                    if need_dst && !dst_loaded {
                        dst_rgba32 = u32::from_le_bytes([
                            env.vram[off],
                            env.vram[off + 1],
                            env.vram[off + 2],
                            env.vram[off + 3],
                        ]);
                    }
                    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as u8;
                    if do_blend {
                        let c_val = match sc {
                            0 => i32::from(color[3]),
                            1 => i32::from(dst_a),
                            2 => i32::from(fix),
                            _ => 0,
                        };
                        let [br, bg, bb] = blend_rgb_hoisted(
                            bmode,
                            sa,
                            sb,
                            sd,
                            clamp,
                            [i32::from(color[0]), i32::from(color[1]), i32::from(color[2])],
                            [
                                (dst_rgba32 & 0xFF) as u8,
                                ((dst_rgba32 >> 8) & 0xFF) as u8,
                                ((dst_rgba32 >> 16) & 0xFF) as u8,
                            ],
                            c_val,
                        );
                        color[0] = br;
                        color[1] = bg;
                        color[2] = bb;
                    }
                    let out_a = if write_alpha {
                        if fba { color[3] | 0x80 } else { color[3] }
                    } else {
                        dst_a
                    };
                    let new_rgba32 = u32::from(color[0])
                        | (u32::from(color[1]) << 8)
                        | (u32::from(color[2]) << 16)
                        | (u32::from(out_a) << 24);
                    let final_rgba32 = if mask == 0 {
                        new_rgba32
                    } else {
                        (new_rgba32 & !mask) | (dst_rgba32 & mask)
                    };
                    env.vram[off..off + 4].copy_from_slice(&final_rgba32.to_le_bytes());
                }
                if write_zb {
                    write_pixel_raw(env.vram, state.zbp, state.fbw, zpsm, px, py_u, masked_z);
                }
            }
        }
    }
}

/// Pre-classified RGB alpha-blending formula hoisted outside pixel loops.
#[derive(Clone, Copy)]
enum BlendMode {
    /// `((Cs - Cd) * C >> 7) + Cd`, clamped to `[0, 255]`.
    StandardClamp,
    /// `(Cs * C >> 7) + Cd`, clamped to `[0, 255]`.
    AdditiveClamp,
    /// Arbitrary `ALPHA` `(A, B, D, COLCLAMP)` combination.
    General,
}

impl BlendMode {
    #[inline(always)]
    const fn from_params(sa: u8, sb: u8, sd: u8, clamp: bool) -> Self {
        if clamp && sa == 0 && sd == 1 {
            if sb == 1 {
                Self::StandardClamp
            } else if sb == 2 {
                Self::AdditiveClamp
            } else {
                Self::General
            }
        } else {
            Self::General
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blend_rgb_hoisted(
    mode: BlendMode,
    sa: u8,
    sb: u8,
    sd: u8,
    clamp: bool,
    src: [i32; 3],
    dst: [u8; 3],
    c_val: i32,
) -> [u8; 3] {
    match mode {
        BlendMode::StandardClamp => [
            ((((src[0] - i32::from(dst[0])) * c_val) >> 7) + i32::from(dst[0])).clamp(0, 255) as u8,
            ((((src[1] - i32::from(dst[1])) * c_val) >> 7) + i32::from(dst[1])).clamp(0, 255) as u8,
            ((((src[2] - i32::from(dst[2])) * c_val) >> 7) + i32::from(dst[2])).clamp(0, 255) as u8,
        ],
        BlendMode::AdditiveClamp => [
            (((src[0] * c_val) >> 7) + i32::from(dst[0])).clamp(0, 255) as u8,
            (((src[1] * c_val) >> 7) + i32::from(dst[1])).clamp(0, 255) as u8,
            (((src[2] * c_val) >> 7) + i32::from(dst[2])).clamp(0, 255) as u8,
        ],
        BlendMode::General => [
            blend_ch(sa, sb, sd, src[0], i32::from(dst[0]), c_val, clamp),
            blend_ch(sa, sb, sd, src[1], i32::from(dst[1]), c_val, clamp),
            blend_ch(sa, sb, sd, src[2], i32::from(dst[2]), c_val, clamp),
        ],
    }
}

#[inline(always)]
fn blend_ch(sa: u8, sb: u8, sd: u8, src_c: i32, dst_c: i32, c_val: i32, clamp: bool) -> u8 {
    let a_val = select_blend_rgb(sa, src_c, dst_c);
    let b_val = select_blend_rgb(sb, src_c, dst_c);
    let d_val = select_blend_rgb(sd, src_c, dst_c);
    let out = (((a_val - b_val) * c_val) >> 7) + d_val;
    if clamp { out.clamp(0, 255) as u8 } else { (out & 0xFF) as u8 }
}

/// Rasterizes a line segment using major-axis integer DDA.
fn draw_line(env: &mut DrawEnv<'_>, state: &ShadeState, v0: Vertex, v1: Vertex) {
    let x0 = v0.sx >> 4;
    let y0 = v0.sy >> 4;
    let x1 = v1.sx >> 4;
    let y1 = v1.sy >> 4;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs());
    let tex0 = state.tex0;

    if steps == 0 {
        let (u, v, q) = vertex_uv(v1, env.attrs.use_uv, tex0);
        shade_pixel(
            env,
            state,
            Fragment {
                x: x0,
                y: y0,
                z: v1.z,
                rgba: [v1.r, v1.g, v1.b, v1.a],
                fog: v1.fog,
                u,
                v,
                q,
            },
        );
        return;
    }

    let inv_steps = 1.0 / (steps as f32);
    let s0 = f32::from_bits(v0.s_bits);
    let t0 = f32::from_bits(v0.t_bits);
    let q0 = f32::from_bits(v0.q_bits);
    let s1 = f32::from_bits(v1.s_bits);
    let t1 = f32::from_bits(v1.t_bits);
    let q1 = f32::from_bits(v1.q_bits);

    for step in 0..=steps {
        let frac = step as f32 * inv_steps;
        let px = x0 + ((i64::from(dx) * i64::from(step)) / i64::from(steps)) as i32;
        let py = y0 + ((i64::from(dy) * i64::from(step)) / i64::from(steps)) as i32;
        let z = lerp_u32(v0.z, v1.z, f64::from(frac));
        let rgba = if env.attrs.gouraud {
            [
                lerp_u8(v0.r, v1.r, frac),
                lerp_u8(v0.g, v1.g, frac),
                lerp_u8(v0.b, v1.b, frac),
                lerp_u8(v0.a, v1.a, frac),
            ]
        } else {
            [v1.r, v1.g, v1.b, v1.a]
        };
        let fog = lerp_u8(v0.fog, v1.fog, frac);
        let (u, v, q) = if env.attrs.use_uv {
            let u0 = f32::from(v0.u) / 16.0;
            let v_0 = f32::from(v0.v) / 16.0;
            let u1 = f32::from(v1.u) / 16.0;
            let v_1 = f32::from(v1.v) / 16.0;
            (u0 + (u1 - u0) * frac, v_0 + (v_1 - v_0) * frac, 1.0)
        } else {
            let s = s0 + (s1 - s0) * frac;
            let t = t0 + (t1 - t0) * frac;
            let q = q0 + (q1 - q0) * frac;
            stq_to_uv(s, t, q, tex0)
        };
        shade_pixel(env, state, Fragment { x: px, y: py, z, rgba, fog, u, v, q });
    }
}

/// Clips horizontal scanline offset range `[dx_lo, dx_hi]` against the linear
/// edge inequality `v + dx * step >= 0` (`v = e_row + bias`, `step = de_dx`).
#[inline(always)]
const fn clip_edge_span(v: i64, step: i64, dx_lo: &mut i64, dx_hi: &mut i64) -> bool {
    if step == 0 {
        return v >= 0;
    }
    if step > 0 {
        if v < 0 {
            let need = -v;
            let lo = (need + step - 1) / step;
            if lo > *dx_lo {
                *dx_lo = lo;
            }
        }
    } else {
        if v < 0 {
            return false;
        }
        let hi = v / (-step);
        if hi < *dx_hi {
            *dx_hi = hi;
        }
    }
    *dx_lo <= *dx_hi
}

/// Rasterizes a triangle with 64-bit integer edge functions and a watertight
/// top-left fill rule at pixel centers `(px * 16 + 8, py * 16 + 8)`.
///
/// The GS has no native backface culling (ps2tek, "GS Vertex Attributes"), so
/// both winding orders are rasterized.
fn draw_triangle(env: &mut DrawEnv<'_>, state: &ShadeState, v0: Vertex, v1: Vertex, v2: Vertex) {
    if state.test.zte && state.test.ztst == 0 {
        return;
    }
    let provoking = v2;
    let raw_area = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
    if raw_area == 0 {
        return;
    }
    // Orient edges so signed area is positive in screen coordinates (Y down).
    let (a, b, c, area) =
        if raw_area > 0 { (v0, v1, v2, raw_area) } else { (v0, v2, v1, -raw_area) };

    let min_x = (a.sx.min(b.sx).min(c.sx) >> 4).max(state.sx0).max(0);
    let max_x = ((a.sx.max(b.sx).max(c.sx) + 15) >> 4).min(state.sx1);
    let min_y = (a.sy.min(b.sy).min(c.sy) >> 4).max(state.sy0).max(0);
    let max_y = ((a.sy.max(b.sy).max(c.sy) + 15) >> 4).min(state.sy1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    // Top-left edge biases for clockwise triangles in Y-down screen space:
    // an edge (p -> q) is top-left if it goes up (q.y < p.y) or is a
    // horizontal top edge going right (q.y == p.y && q.x > p.x).
    let bias0 = if is_top_left(b, c) { 0i64 } else { -1i64 };
    let bias1 = if is_top_left(c, a) { 0i64 } else { -1i64 };
    let bias2 = if is_top_left(a, b) { 0i64 } else { -1i64 };

    let inv_area_f64 = 1.0 / (area as f64);
    let tex0 = state.tex0;

    let sa = f32::from_bits(a.s_bits);
    let ta = f32::from_bits(a.t_bits);
    let qa = f32::from_bits(a.q_bits);
    let sb = f32::from_bits(b.s_bits);
    let tb = f32::from_bits(b.t_bits);
    let qb = f32::from_bits(b.q_bits);
    let sc = f32::from_bits(c.s_bits);
    let tc = f32::from_bits(c.t_bits);
    let qc = f32::from_bits(c.q_bits);

    // Incremental 64-bit edge function steppers:
    // edge(p, q, x, y) = (q.x - p.x)*(y - p.y) - (q.y - p.y)*(x - p.x)
    // Per pixel step (+16 in x): -(q.y - p.y) * 16
    // Per row step   (+16 in y): +(q.x - p.x) * 16
    let de0_dx = -((c.sy - b.sy) as i64) << 4;
    let de0_dy = ((c.sx - b.sx) as i64) << 4;
    let de1_dx = -((a.sy - c.sy) as i64) << 4;
    let de1_dy = ((a.sx - c.sx) as i64) << 4;
    let de2_dx = -((b.sy - a.sy) as i64) << 4;
    let de2_dy = ((b.sx - a.sx) as i64) << 4;

    let start_cx = (min_x << 4) + 8;
    let start_cy = (min_y << 4) + 8;
    let mut e0_row = edge_fn(b.sx, b.sy, c.sx, c.sy, start_cx, start_cy);
    let mut e1_row = edge_fn(c.sx, c.sy, a.sx, a.sy, start_cx, start_cy);
    let mut e2_row = edge_fn(a.sx, a.sy, b.sx, b.sy, start_cx, start_cy);

    let inv_area_f32 = inv_area_f64 as f32;
    let tex_w = tex0.width as f32;
    let tex_h = tex0.height as f32;
    let span_max = (max_x - min_x) as i64;

    let need_z_test = state.test.zte && state.test.ztst != 1;
    let need_z_write = !state.zbuf_masked;
    let z_needed = need_z_test || need_z_write;
    let const_z = (a.z == b.z && b.z == c.z).then_some(a.z);
    let const_rgba = if !env.attrs.gouraud
        || (a.r == b.r
            && b.r == c.r
            && a.g == b.g
            && b.g == c.g
            && a.b == b.b
            && b.b == c.b
            && a.a == b.a
            && b.a == c.a)
    {
        Some([provoking.r, provoking.g, provoking.b, provoking.a])
    } else {
        None
    };
    let fast_ct32_fb = env.vram.len() >= VRAM_LEN && state.fpsm == Psm::Ct32;
    let fast_z32_zb = env.vram.len() >= VRAM_LEN && matches!(state.zpsm, Psm::Z32 | Psm::Z24);

    if fast_ct32_fb && (!z_needed || fast_z32_zb) {
        let vram_words = env.vram[..VRAM_LEN].as_chunks_mut::<4>().0;
        let args = TriFastArgs {
            a,
            b,
            c,
            sa,
            ta,
            qa,
            sb,
            tb,
            qb,
            sc,
            tc,
            qc,
            inv_area_f64,
            inv_area_f32,
            tex_w,
            tex_h,
            de0_dx,
            de0_dy,
            de1_dx,
            de1_dy,
            de2_dx,
            de2_dy,
            e0_row,
            e1_row,
            e2_row,
            bias0,
            bias1,
            bias2,
            min_x,
            min_y,
            max_y,
            span_max,
            z_needed,
            need_z_test,
            need_z_write,
            const_z,
            const_rgba,
        };
        if !env.attrs.textured {
            draw_triangle_ct32_untex(vram_words, env.attrs, state, &args);
        } else if let Some(bilin) = state.sampler.fixed_bilinear {
            match (state.sampler.fast_psm(), bilin) {
                (FAST_PSM_CT32, false) => draw_triangle_ct32_tex::<FAST_PSM_CT32, false>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT32, true) => draw_triangle_ct32_tex::<FAST_PSM_CT32, true>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT8, false) => draw_triangle_ct32_tex::<FAST_PSM_CT8, false>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT8, true) => draw_triangle_ct32_tex::<FAST_PSM_CT8, true>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT4, false) => draw_triangle_ct32_tex::<FAST_PSM_CT4, false>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT4, true) => draw_triangle_ct32_tex::<FAST_PSM_CT4, true>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT16, false) => draw_triangle_ct32_tex::<FAST_PSM_CT16, false>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (FAST_PSM_CT16, true) => draw_triangle_ct32_tex::<FAST_PSM_CT16, true>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (_, false) => draw_triangle_ct32_tex::<FAST_PSM_OTHER, false>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
                (_, true) => draw_triangle_ct32_tex::<FAST_PSM_OTHER, true>(
                    vram_words, env.clut, env.attrs, state, &args,
                ),
            }
        } else {
            draw_triangle_ct32_tex_dyn(vram_words, env.clut, env.attrs, state, &args);
        }
        return;
    }

    for py in min_y..=max_y {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
            continue;
        }
        let mut dx_lo = 0i64;
        let mut dx_hi = span_max;
        if !clip_edge_span(e0_row + bias0, de0_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e1_row + bias1, de1_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e2_row + bias2, de2_dx, &mut dx_lo, &mut dx_hi)
        {
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
            continue;
        }

        let mut e0 = e0_row + dx_lo * de0_dx;
        let mut e1 = e1_row + dx_lo * de1_dx;
        let mut e2 = e2_row + dx_lo * de2_dx;
        let px_start = min_x + dx_lo as i32;
        let px_end = min_x + dx_hi as i32;

        for px in px_start..=px_end {
            let z = if !z_needed {
                0
            } else if let Some(cz) = const_z {
                cz
            } else {
                let w0 = (e0 as f64) * inv_area_f64;
                let w1 = (e1 as f64) * inv_area_f64;
                let w2 = (e2 as f64) * inv_area_f64;
                let z_f = f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2;
                (z_f + 0.5).clamp(0.0, f64::from(u32::MAX)) as u32
            };

            if need_z_test {
                let masked_z = mask_z_for_psm(z, state.zpsm);
                let old_z = mask_z_for_psm(
                    read_pixel_raw(
                        env.vram, state.zbp, state.fbw, state.zpsm, px as u32, py as u32,
                    ),
                    state.zpsm,
                );
                let z_pass =
                    if state.test.ztst == 2 { masked_z >= old_z } else { masked_z > old_z };
                if !z_pass {
                    e0 += de0_dx;
                    e1 += de1_dx;
                    e2 += de2_dx;
                    continue;
                }
            }

            let w0f = (e0 as f32) * inv_area_f32;
            let w1f = (e1 as f32) * inv_area_f32;
            let w2f = (e2 as f32) * inv_area_f32;

            let rgba = if let Some(cr) = const_rgba {
                cr
            } else {
                [
                    bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                    bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                    bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                    bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                ]
            };

            let fog = if env.attrs.fog {
                bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f)
            } else {
                provoking.fog
            };

            let (u, v, q) = if !env.attrs.textured {
                (0.0, 0.0, 1.0)
            } else if env.attrs.use_uv {
                let u =
                    (f32::from(a.u) * w0f + f32::from(b.u) * w1f + f32::from(c.u) * w2f) * 0.0625;
                let v =
                    (f32::from(a.v) * w0f + f32::from(b.v) * w1f + f32::from(c.v) * w2f) * 0.0625;
                (u, v, 1.0)
            } else {
                let s = sa * w0f + sb * w1f + sc * w2f;
                let t = ta * w0f + tb * w1f + tc * w2f;
                let q = qa * w0f + qb * w1f + qc * w2f;
                if q == 0.0 || !q.is_finite() {
                    (0.0, 0.0, q)
                } else {
                    let inv_q = 1.0 / q;
                    (s * inv_q * tex_w, t * inv_q * tex_h, q)
                }
            };

            shade_pixel_clipped(env, state, Fragment { x: px, y: py, z, rgba, fog, u, v, q });
            e0 += de0_dx;
            e1 += de1_dx;
            e2 += de2_dx;
        }
        e0_row += de0_dy;
        e1_row += de1_dy;
        e2_row += de2_dy;
    }
}

/// Per-triangle parameters for specialized `PSMCT32` triangle rendering.
struct TriFastArgs {
    a: Vertex,
    b: Vertex,
    c: Vertex,
    sa: f32,
    ta: f32,
    qa: f32,
    sb: f32,
    tb: f32,
    qb: f32,
    sc: f32,
    tc: f32,
    qc: f32,
    inv_area_f64: f64,
    inv_area_f32: f32,
    tex_w: f32,
    tex_h: f32,
    de0_dx: i64,
    de0_dy: i64,
    de1_dx: i64,
    de1_dy: i64,
    de2_dx: i64,
    de2_dy: i64,
    e0_row: i64,
    e1_row: i64,
    e2_row: i64,
    bias0: i64,
    bias1: i64,
    bias2: i64,
    min_x: i32,
    min_y: i32,
    max_y: i32,
    span_max: i64,
    z_needed: bool,
    need_z_test: bool,
    need_z_write: bool,
    const_z: Option<u32>,
    const_rgba: Option<[u8; 4]>,
}

/// Shared pixel tail for fast `PSMCT32` triangle loops (fog, ATE, DATE, blend,
/// FB/Z writes).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn finish_tri_ct32_pixel(
    vram_words: &mut [[u8; 4]],
    attrs: DrawAttrs,
    state: &ShadeState,
    bmode: BlendMode,
    fb_row: RowCt32,
    z_row: RowCt32,
    px_u: u32,
    mut color: [u8; 4],
    fog_v: u8,
    masked_z: u32,
    z_is_24: bool,
    z_waddr_opt: Option<usize>,
    need_z_write: bool,
) {
    if attrs.fog {
        let f = u32::from(fog_v);
        let inv_f = 255 - f;
        for (ch, &fog_c) in color[..3].iter_mut().zip(&state.fog_rgb) {
            let c_val = ((f * u32::from(*ch)) >> 8) + ((inv_f * fog_c) >> 8);
            *ch = c_val.min(255) as u8;
        }
    }

    let test = state.test;
    let mut write_fb = true;
    let mut write_zb = true;
    let mut write_alpha = true;
    if test.ate && !alpha_test_passes(color[3], test.atst, test.aref) {
        match test.afail {
            0 => return,
            1 => write_zb = false,
            2 => write_fb = false,
            _ => {
                write_zb = false;
                write_alpha = false;
            }
        }
    }

    let fb_waddr = fb_row.word_addr(px_u);
    let mut dst_rgba32 = 0u32;
    let mut dst_loaded = false;
    if test.date {
        dst_rgba32 = u32::from_le_bytes(vram_words[fb_waddr]);
        dst_loaded = true;
        if (((dst_rgba32 >> 31) & 1) as u8) != test.datm {
            return;
        }
    }

    let mask = state.fb_mask;
    let do_blend = attrs.alpha_blend && (!state.pabe || (color[3] & 0x80) != 0);
    let need_dst = do_blend || (write_fb && (!write_alpha || mask != 0));
    if need_dst && !dst_loaded {
        dst_rgba32 = u32::from_le_bytes(vram_words[fb_waddr]);
    }
    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as u8;

    if do_blend {
        let (sa_p, sb_p, sc_p, sd_p, fix) = state.alpha_params;
        let c_val = match sc_p {
            0 => i32::from(color[3]),
            1 => i32::from(dst_a),
            2 => i32::from(fix),
            _ => 0,
        };
        let [br, bg, bb] = blend_rgb_hoisted(
            bmode,
            sa_p,
            sb_p,
            sd_p,
            state.colclamp,
            [i32::from(color[0]), i32::from(color[1]), i32::from(color[2])],
            [
                (dst_rgba32 & 0xFF) as u8,
                ((dst_rgba32 >> 8) & 0xFF) as u8,
                ((dst_rgba32 >> 16) & 0xFF) as u8,
            ],
            c_val,
        );
        color[0] = br;
        color[1] = bg;
        color[2] = bb;
    }

    if write_fb {
        let out_a =
            if write_alpha { if state.fba { color[3] | 0x80 } else { color[3] } } else { dst_a };
        let new_rgba32 = u32::from(color[0])
            | (u32::from(color[1]) << 8)
            | (u32::from(color[2]) << 16)
            | (u32::from(out_a) << 24);
        let final_rgba32 =
            if mask == 0 { new_rgba32 } else { (new_rgba32 & !mask) | (dst_rgba32 & mask) };
        vram_words[fb_waddr] = final_rgba32.to_le_bytes();
    }

    if write_zb && need_z_write {
        let z_waddr = z_waddr_opt.unwrap_or_else(|| z_row.word_addr(px_u));
        if z_is_24 {
            let old = u32::from_le_bytes(vram_words[z_waddr]);
            vram_words[z_waddr] = ((old & 0xFF00_0000) | masked_z).to_le_bytes();
        } else {
            vram_words[z_waddr] = masked_z.to_le_bytes();
        }
    }
}

fn draw_triangle_ct32_untex(
    vram_words: &mut [[u8; 4]],
    attrs: DrawAttrs,
    state: &ShadeState,
    args: &TriFastArgs,
) {
    let z_is_24 = state.zpsm == Psm::Z24;
    let test = state.test;
    let (sa_p, sb_p, _, sd_p, _) = state.alpha_params;
    let bmode = BlendMode::from_params(sa_p, sb_p, sd_p, state.colclamp);
    let a = args.a;
    let b = args.b;
    let c = args.c;
    let mut e0_row = args.e0_row;
    let mut e1_row = args.e1_row;
    let mut e2_row = args.e2_row;

    for py in args.min_y..=args.max_y {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut dx_lo = 0i64;
        let mut dx_hi = args.span_max;
        if !clip_edge_span(e0_row + args.bias0, args.de0_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e1_row + args.bias1, args.de1_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e2_row + args.bias2, args.de2_dx, &mut dx_lo, &mut dx_hi)
        {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut e0 = e0_row + dx_lo * args.de0_dx;
        let mut e1 = e1_row + dx_lo * args.de1_dx;
        let mut e2 = e2_row + dx_lo * args.de2_dx;
        let px_start = args.min_x + dx_lo as i32;
        let px_end = args.min_x + dx_hi as i32;
        let py_u = py as u32;
        let fb_row = RowCt32::new(state.fbp, state.fbw, py_u, 0);
        let z_row = RowCt32::new(state.zbp, state.fbw, py_u, 24);

        for px in px_start..=px_end {
            let px_u = px as u32;
            let z = if !args.z_needed {
                0
            } else if let Some(cz) = args.const_z {
                cz
            } else {
                let w0 = (e0 as f64) * args.inv_area_f64;
                let w1 = (e1 as f64) * args.inv_area_f64;
                let w2 = (e2 as f64) * args.inv_area_f64;
                let z_f = f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2;
                (z_f + 0.5).clamp(0.0, f64::from(u32::MAX)) as u32
            };
            let masked_z = if z_is_24 { z & 0x00FF_FFFF } else { z };
            let z_waddr_opt = if args.need_z_test {
                let zw = z_row.word_addr(px_u);
                let old_raw = u32::from_le_bytes(vram_words[zw]);
                let old_z = if z_is_24 { old_raw & 0x00FF_FFFF } else { old_raw };
                let z_pass = if test.ztst == 2 { masked_z >= old_z } else { masked_z > old_z };
                if !z_pass {
                    e0 += args.de0_dx;
                    e1 += args.de1_dx;
                    e2 += args.de2_dx;
                    continue;
                }
                Some(zw)
            } else {
                None
            };
            let (color, fog_v) = if let Some(cr) = args.const_rgba {
                let fg = if attrs.fog {
                    let w0f = (e0 as f32) * args.inv_area_f32;
                    let w1f = (e1 as f32) * args.inv_area_f32;
                    let w2f = (e2 as f32) * args.inv_area_f32;
                    bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f)
                } else {
                    0
                };
                (cr, fg)
            } else {
                let w0f = (e0 as f32) * args.inv_area_f32;
                let w1f = (e1 as f32) * args.inv_area_f32;
                let w2f = (e2 as f32) * args.inv_area_f32;
                let col = [
                    bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                    bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                    bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                    bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                ];
                let fg = if attrs.fog { bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f) } else { 0 };
                (col, fg)
            };
            finish_tri_ct32_pixel(
                vram_words,
                attrs,
                state,
                bmode,
                fb_row,
                z_row,
                px_u,
                color,
                fog_v,
                masked_z,
                z_is_24,
                z_waddr_opt,
                args.need_z_write,
            );
            e0 += args.de0_dx;
            e1 += args.de1_dx;
            e2 += args.de2_dx;
        }
        e0_row += args.de0_dy;
        e1_row += args.de1_dy;
        e2_row += args.de2_dy;
    }
}

fn draw_triangle_ct32_tex<const PSM: u8, const BILIN: bool>(
    vram_words: &mut [[u8; 4]],
    clut: &ClutCache,
    attrs: DrawAttrs,
    state: &ShadeState,
    args: &TriFastArgs,
) {
    let z_is_24 = state.zpsm == Psm::Z24;
    let test = state.test;
    let (sa_p, sb_p, _, sd_p, _) = state.alpha_params;
    let bmode = BlendMode::from_params(sa_p, sb_p, sd_p, state.colclamp);
    let tfx = state.tex0.tfx;
    let tcc_rgba = state.tex0.tcc_rgba;
    let decal_rgba = tfx == 1 && tcc_rgba;
    let a = args.a;
    let b = args.b;
    let c = args.c;
    let mut e0_row = args.e0_row;
    let mut e1_row = args.e1_row;
    let mut e2_row = args.e2_row;

    for py in args.min_y..=args.max_y {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut dx_lo = 0i64;
        let mut dx_hi = args.span_max;
        if !clip_edge_span(e0_row + args.bias0, args.de0_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e1_row + args.bias1, args.de1_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e2_row + args.bias2, args.de2_dx, &mut dx_lo, &mut dx_hi)
        {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut e0 = e0_row + dx_lo * args.de0_dx;
        let mut e1 = e1_row + dx_lo * args.de1_dx;
        let mut e2 = e2_row + dx_lo * args.de2_dx;
        let px_start = args.min_x + dx_lo as i32;
        let px_end = args.min_x + dx_hi as i32;
        let py_u = py as u32;
        let fb_row = RowCt32::new(state.fbp, state.fbw, py_u, 0);
        let z_row = RowCt32::new(state.zbp, state.fbw, py_u, 24);

        for px in px_start..=px_end {
            let px_u = px as u32;
            let z = if !args.z_needed {
                0
            } else if let Some(cz) = args.const_z {
                cz
            } else {
                let w0 = (e0 as f64) * args.inv_area_f64;
                let w1 = (e1 as f64) * args.inv_area_f64;
                let w2 = (e2 as f64) * args.inv_area_f64;
                let z_f = f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2;
                (z_f + 0.5).clamp(0.0, f64::from(u32::MAX)) as u32
            };
            let masked_z = if z_is_24 { z & 0x00FF_FFFF } else { z };
            let z_waddr_opt = if args.need_z_test {
                let zw = z_row.word_addr(px_u);
                let old_raw = u32::from_le_bytes(vram_words[zw]);
                let old_z = if z_is_24 { old_raw & 0x00FF_FFFF } else { old_raw };
                let z_pass = if test.ztst == 2 { masked_z >= old_z } else { masked_z > old_z };
                if !z_pass {
                    e0 += args.de0_dx;
                    e1 += args.de1_dx;
                    e2 += args.de2_dx;
                    continue;
                }
                Some(zw)
            } else {
                None
            };

            let w0f = (e0 as f32) * args.inv_area_f32;
            let w1f = (e1 as f32) * args.inv_area_f32;
            let w2f = (e2 as f32) * args.inv_area_f32;

            let (u, v) = if attrs.use_uv {
                (
                    (f32::from(a.u) * w0f + f32::from(b.u) * w1f + f32::from(c.u) * w2f) * 0.0625,
                    (f32::from(a.v) * w0f + f32::from(b.v) * w1f + f32::from(c.v) * w2f) * 0.0625,
                )
            } else {
                let s = args.sa * w0f + args.sb * w1f + args.sc * w2f;
                let t = args.ta * w0f + args.tb * w1f + args.tc * w2f;
                let q = args.qa * w0f + args.qb * w1f + args.qc * w2f;
                if q == 0.0 || !q.is_finite() {
                    (0.0, 0.0)
                } else {
                    let inv_q = 1.0 / q;
                    (s * inv_q * args.tex_w, t * inv_q * args.tex_h)
                }
            };
            let texel = state.sampler.sample_words_psm::<PSM, BILIN>(vram_words, clut, u, v);
            let color = if decal_rgba {
                texel
            } else {
                let vcol = if let Some(cr) = args.const_rgba {
                    cr
                } else {
                    [
                        bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                        bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                        bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                        bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                    ]
                };
                apply_color_function(tfx, tcc_rgba, vcol, texel)
            };
            let fog_v = if attrs.fog { bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f) } else { 0 };
            finish_tri_ct32_pixel(
                vram_words,
                attrs,
                state,
                bmode,
                fb_row,
                z_row,
                px_u,
                color,
                fog_v,
                masked_z,
                z_is_24,
                z_waddr_opt,
                args.need_z_write,
            );
            e0 += args.de0_dx;
            e1 += args.de1_dx;
            e2 += args.de2_dx;
        }
        e0_row += args.de0_dy;
        e1_row += args.de1_dy;
        e2_row += args.de2_dy;
    }
}

fn draw_triangle_ct32_tex_dyn(
    vram_words: &mut [[u8; 4]],
    clut: &ClutCache,
    attrs: DrawAttrs,
    state: &ShadeState,
    args: &TriFastArgs,
) {
    let z_is_24 = state.zpsm == Psm::Z24;
    let test = state.test;
    let (sa_p, sb_p, _, sd_p, _) = state.alpha_params;
    let bmode = BlendMode::from_params(sa_p, sb_p, sd_p, state.colclamp);
    let tfx = state.tex0.tfx;
    let tcc_rgba = state.tex0.tcc_rgba;
    let a = args.a;
    let b = args.b;
    let c = args.c;
    let mut e0_row = args.e0_row;
    let mut e1_row = args.e1_row;
    let mut e2_row = args.e2_row;

    for py in args.min_y..=args.max_y {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut dx_lo = 0i64;
        let mut dx_hi = args.span_max;
        if !clip_edge_span(e0_row + args.bias0, args.de0_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e1_row + args.bias1, args.de1_dx, &mut dx_lo, &mut dx_hi)
            || !clip_edge_span(e2_row + args.bias2, args.de2_dx, &mut dx_lo, &mut dx_hi)
        {
            e0_row += args.de0_dy;
            e1_row += args.de1_dy;
            e2_row += args.de2_dy;
            continue;
        }
        let mut e0 = e0_row + dx_lo * args.de0_dx;
        let mut e1 = e1_row + dx_lo * args.de1_dx;
        let mut e2 = e2_row + dx_lo * args.de2_dx;
        let px_start = args.min_x + dx_lo as i32;
        let px_end = args.min_x + dx_hi as i32;
        let py_u = py as u32;
        let fb_row = RowCt32::new(state.fbp, state.fbw, py_u, 0);
        let z_row = RowCt32::new(state.zbp, state.fbw, py_u, 24);

        for px in px_start..=px_end {
            let px_u = px as u32;
            let z = if !args.z_needed {
                0
            } else if let Some(cz) = args.const_z {
                cz
            } else {
                let w0 = (e0 as f64) * args.inv_area_f64;
                let w1 = (e1 as f64) * args.inv_area_f64;
                let w2 = (e2 as f64) * args.inv_area_f64;
                let z_f = f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2;
                (z_f + 0.5).clamp(0.0, f64::from(u32::MAX)) as u32
            };
            let masked_z = if z_is_24 { z & 0x00FF_FFFF } else { z };
            let z_waddr_opt = if args.need_z_test {
                let zw = z_row.word_addr(px_u);
                let old_raw = u32::from_le_bytes(vram_words[zw]);
                let old_z = if z_is_24 { old_raw & 0x00FF_FFFF } else { old_raw };
                let z_pass = if test.ztst == 2 { masked_z >= old_z } else { masked_z > old_z };
                if !z_pass {
                    e0 += args.de0_dx;
                    e1 += args.de1_dx;
                    e2 += args.de2_dx;
                    continue;
                }
                Some(zw)
            } else {
                None
            };

            let w0f = (e0 as f32) * args.inv_area_f32;
            let w1f = (e1 as f32) * args.inv_area_f32;
            let w2f = (e2 as f32) * args.inv_area_f32;
            let (u, v, q) = if attrs.use_uv {
                (
                    (f32::from(a.u) * w0f + f32::from(b.u) * w1f + f32::from(c.u) * w2f) * 0.0625,
                    (f32::from(a.v) * w0f + f32::from(b.v) * w1f + f32::from(c.v) * w2f) * 0.0625,
                    1.0,
                )
            } else {
                let s = args.sa * w0f + args.sb * w1f + args.sc * w2f;
                let t = args.ta * w0f + args.tb * w1f + args.tc * w2f;
                let q = args.qa * w0f + args.qb * w1f + args.qc * w2f;
                if q == 0.0 || !q.is_finite() {
                    (0.0, 0.0, q)
                } else {
                    let inv_q = 1.0 / q;
                    (s * inv_q * args.tex_w, t * inv_q * args.tex_h, q)
                }
            };
            let texel = state.sampler.sample_words(vram_words, clut, u, v, q);
            let vcol = if let Some(cr) = args.const_rgba {
                cr
            } else {
                [
                    bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                    bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                    bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                    bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                ]
            };
            let color = apply_color_function(tfx, tcc_rgba, vcol, texel);
            let fog_v = if attrs.fog { bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f) } else { 0 };
            finish_tri_ct32_pixel(
                vram_words,
                attrs,
                state,
                bmode,
                fb_row,
                z_row,
                px_u,
                color,
                fog_v,
                masked_z,
                z_is_24,
                z_waddr_opt,
                args.need_z_write,
            );
            e0 += args.de0_dx;
            e1 += args.de1_dx;
            e2 += args.de2_dx;
        }
        e0_row += args.de0_dy;
        e1_row += args.de1_dy;
        e2_row += args.de2_dy;
    }
}

/// Per-pixel pipeline: scissor -> texture -> fog -> alpha test -> destination
/// alpha test -> depth test -> alpha blend + COLCLAMP -> FBMASK + FB write ->
/// ZBUF write.
#[inline]
fn shade_pixel(env: &mut DrawEnv<'_>, state: &ShadeState, frag: Fragment) {
    // 1. Scissor test (ps2tek, "GS Tests and Pixel Control").
    if frag.x < state.sx0
        || frag.x > state.sx1
        || frag.y < state.sy0
        || frag.y > state.sy1
        || frag.x < 0
        || frag.y < 0
    {
        return;
    }
    let py = frag.y as u32;

    // 1b. Scanline mask (`SCANMSK`: 2 = mask even Y, 3 = mask odd Y).
    if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
        return;
    }

    shade_pixel_clipped(env, state, frag);
}

/// Per-pixel pipeline for fragments already clipped to `SCISSOR` and `SCANMSK`.
#[inline]
fn shade_pixel_clipped(env: &mut DrawEnv<'_>, state: &ShadeState, frag: Fragment) {
    shade_pixel_clipped_with_texel(env, state, frag, None);
}

#[inline]
fn shade_pixel_clipped_with_texel(
    env: &mut DrawEnv<'_>,
    state: &ShadeState,
    frag: Fragment,
    pre_sampled_texel: Option<[u8; 4]>,
) {
    let px = frag.x as u32;
    let py = frag.y as u32;

    // Early depth test before texture sampling/fog/alpha-test (ps2tek, "GS
    // Tests and Pixel Control"): failing depth test aborts all writes and no
    // earlier stage has side effects.
    let test = state.test;
    let zbp = state.zbp;
    let fbw = state.fbw;
    let zpsm = state.zpsm;
    let masked_z = mask_z_for_psm(frag.z, zpsm);
    if test.zte {
        let z_pass = match test.ztst {
            0 => false, // NEVER
            1 => true,  // ALWAYS
            2 => masked_z >= mask_z_for_psm(read_pixel_raw(env.vram, zbp, fbw, zpsm, px, py), zpsm),
            _ => masked_z > mask_z_for_psm(read_pixel_raw(env.vram, zbp, fbw, zpsm, px, py), zpsm),
        };
        if !z_pass {
            return;
        }
    }

    // 2. Texture mapping & color function (ps2tek, "GS Textures").
    let mut color = frag.rgba;
    if env.attrs.textured {
        let texel = if let Some(t) = pre_sampled_texel {
            t
        } else if env.vram.len() >= VRAM_LEN {
            let vram_words = env.vram[..VRAM_LEN].as_chunks::<4>().0;
            state.sampler.sample_words(vram_words, env.clut, frag.u, frag.v, frag.q)
        } else {
            sample_texture_decoded(
                env.vram,
                env.clut,
                state.tex0,
                state.tex1,
                state.clamp,
                state.texa,
                frag.u,
                frag.v,
                frag.q,
            )
        };
        color = apply_color_function(state.tex0.tfx, state.tex0.tcc_rgba, color, texel);
    }

    // 3. Fog (ps2tek, "GS Fog"):
    // Output = ((F * input) >> 8) + (((255 - F) * FOGCOL) >> 8)
    if env.attrs.fog {
        let f = u32::from(frag.fog);
        let inv_f = 255 - f;
        for (ch, &fog_c) in color[..3].iter_mut().zip(&state.fog_rgb) {
            let c = ((f * u32::from(*ch)) >> 8) + ((inv_f * fog_c) >> 8);
            *ch = c.min(255) as u8;
        }
    }

    // 4. Alpha test (ps2tek, "GS Tests and Pixel Control").
    let mut write_fb = true;
    let mut write_zb = true;
    let mut write_alpha = true;

    if test.ate && !alpha_test_passes(color[3], test.atst, test.aref) {
        match test.afail {
            0 => return, // KEEP: neither framebuffer nor zbuffer updated.
            1 => write_zb = false,
            2 => write_fb = false,
            _ => {
                write_zb = false;
                write_alpha = false;
            }
        }
    }

    let fbp = state.fbp;
    let fpsm = state.fpsm;
    let mask = state.fb_mask;

    // 5. Destination alpha test (ps2tek, "GS Tests and Pixel Control").
    let mut dst_rgba32 = 0u32;
    let mut dst_loaded = false;
    if test.date {
        let dst_pass = match fpsm {
            Psm::Ct24 | Psm::Z24 => true,
            Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
                let raw16 = read_pixel_raw(env.vram, fbp, fbw, fpsm, px, py);
                (((raw16 >> 15) & 1) as u8) == test.datm
            }
            _ => {
                dst_rgba32 = read_fb_rgba32(env.vram, fbp, fbw, fpsm, px, py);
                dst_loaded = true;
                (((dst_rgba32 >> 31) & 1) as u8) == test.datm
            }
        };
        if !dst_pass {
            return;
        }
    }

    // Load destination pixel only if blending or partial FB masking/alpha-keep needs it.
    let do_blend = env.attrs.alpha_blend && (!state.pabe || (color[3] & 0x80) != 0);
    let need_dst = do_blend || (write_fb && (!write_alpha || mask != 0));
    if need_dst && !dst_loaded {
        dst_rgba32 = read_fb_rgba32(env.vram, fbp, fbw, fpsm, px, py);
    }

    // 7. Alpha blending + COLCLAMP (ps2tek, "GS Alpha Blending"):
    // Output = (((A - B) * C) >> 7) + D
    let dst_a = ((dst_rgba32 >> 24) & 0xFF) as i32;

    if do_blend {
        let dst_r = (dst_rgba32 & 0xFF) as i32;
        let dst_g = ((dst_rgba32 >> 8) & 0xFF) as i32;
        let dst_b = ((dst_rgba32 >> 16) & 0xFF) as i32;
        let (sa, sb, sc, sd, fix) = state.alpha_params;
        let src_rgb = [i32::from(color[0]), i32::from(color[1]), i32::from(color[2])];
        let dst_rgb = [dst_r, dst_g, dst_b];
        let c_val = match sc {
            0 => i32::from(color[3]),
            1 => dst_a,
            2 => i32::from(fix),
            _ => 0,
        };
        let clamp = state.colclamp;
        for (ch, (&src_c, &dst_c)) in color[..3].iter_mut().zip(src_rgb.iter().zip(&dst_rgb)) {
            let a_val = select_blend_rgb(sa, src_c, dst_c);
            let b_val = select_blend_rgb(sb, src_c, dst_c);
            let d_val = select_blend_rgb(sd, src_c, dst_c);
            let out = (((a_val - b_val) * c_val) >> 7) + d_val;
            *ch = if clamp { out.clamp(0, 255) as u8 } else { (out & 0xFF) as u8 };
        }
    }

    // 8. Framebuffer mask, FBA alpha correction, and write (ps2tek, "GS Frame
    // and Z Buffers"):
    // final_color = (final_color & ~mask) | (frame_color & mask)
    // Applied before format conversion.
    if write_fb {
        let out_a = if write_alpha {
            if state.fba { color[3] | 0x80 } else { color[3] }
        } else {
            dst_a as u8
        };
        let new_rgba32 = u32::from(color[0])
            | (u32::from(color[1]) << 8)
            | (u32::from(color[2]) << 16)
            | (u32::from(out_a) << 24);
        let final_rgba32 = (new_rgba32 & !mask) | (dst_rgba32 & mask);
        write_fb_rgba32(env.vram, fbp, fbw, fpsm, px, py, final_rgba32);
    }

    // 9. Z-buffer write (ps2tek, "GS Frame and Z Buffers").
    if write_zb && !state.zbuf_masked {
        write_pixel_raw(env.vram, zbp, fbw, zpsm, px, py, masked_z);
    }
}

#[inline]
const fn alpha_test_passes(alpha: u8, atst: u8, aref: u8) -> bool {
    match atst & 0x7 {
        0 => false,         // NEVER
        1 => true,          // ALWAYS
        2 => alpha < aref,  // LESS
        3 => alpha <= aref, // LEQUAL
        4 => alpha == aref, // EQUAL
        5 => alpha >= aref, // GEQUAL
        6 => alpha > aref,  // GREATER
        _ => alpha != aref, // NEQUAL
    }
}

#[inline]
const fn select_blend_rgb(spec: u8, src: i32, dst: i32) -> i32 {
    match spec & 0x3 {
        0 => src,
        1 => dst,
        _ => 0,
    }
}

#[inline]
const fn edge_fn(ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32) -> i64 {
    ((bx - ax) as i64) * ((py - ay) as i64) - ((by - ay) as i64) * ((px - ax) as i64)
}

#[inline]
const fn is_top_left(p: Vertex, q: Vertex) -> bool {
    q.sy < p.sy || (q.sy == p.sy && q.sx > p.sx)
}

#[inline]
fn vertex_uv(v: Vertex, use_uv: bool, tex0: Tex0Config) -> (f32, f32, f32) {
    if use_uv {
        (f32::from(v.u) / 16.0, f32::from(v.v) / 16.0, 1.0)
    } else {
        stq_to_uv(
            f32::from_bits(v.s_bits),
            f32::from_bits(v.t_bits),
            f32::from_bits(v.q_bits),
            tex0,
        )
    }
}

/// Converts perspective `(S, T, Q)` to texel `(U, V, Q)` (ps2tek, "GS
/// Textures": `U = (S/Q) * texwidth`, `V = (T/Q) * texheight`).
#[inline]
fn stq_to_uv(s: f32, t: f32, q: f32, tex0: Tex0Config) -> (f32, f32, f32) {
    if q == 0.0 || !q.is_finite() {
        return (0.0, 0.0, q);
    }
    ((s / q) * (tex0.width as f32), (t / q) * (tex0.height as f32), q)
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let v = f32::from(a) + (f32::from(b) - f32::from(a)) * t;
    v.round().clamp(0.0, 255.0) as u8
}

#[inline]
fn lerp_u32(a: u32, b: u32, t: f64) -> u32 {
    let v = f64::from(a) + (f64::from(b) - f64::from(a)) * t;
    v.round().clamp(0.0, f64::from(u32::MAX)) as u32
}

#[inline(always)]
fn bary_u8(a: u8, b: u8, c: u8, w0: f32, w1: f32, w2: f32) -> u8 {
    let v = f32::from(a) * w0 + f32::from(b) * w1 + f32::from(c) * w2 + 0.5;
    v.clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u32(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    #[test]
    fn clip_edge_span_matches_bruteforce_over_random_triangles() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..500 {
            let mut mk_v = || Vertex {
                sx: ((next_u32(&mut seed) % 2048) as i32) - 256,
                sy: ((next_u32(&mut seed) % 2048) as i32) - 256,
                ..Vertex::default()
            };
            let (v0, v1, v2) = (mk_v(), mk_v(), mk_v());
            let raw_area = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
            if raw_area == 0 {
                continue;
            }
            let (a, b, c) = if raw_area > 0 { (v0, v1, v2) } else { (v0, v2, v1) };
            let min_x = (a.sx.min(b.sx).min(c.sx) >> 4).max(0);
            let max_x = ((a.sx.max(b.sx).max(c.sx) + 15) >> 4).min(127);
            let min_y = (a.sy.min(b.sy).min(c.sy) >> 4).max(0);
            let max_y = ((a.sy.max(b.sy).max(c.sy) + 15) >> 4).min(127);
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let bias0 = if is_top_left(b, c) { 0i64 } else { -1i64 };
            let bias1 = if is_top_left(c, a) { 0i64 } else { -1i64 };
            let bias2 = if is_top_left(a, b) { 0i64 } else { -1i64 };
            let de0_dx = -((c.sy - b.sy) as i64) << 4;
            let de0_dy = ((c.sx - b.sx) as i64) << 4;
            let de1_dx = -((a.sy - c.sy) as i64) << 4;
            let de1_dy = ((a.sx - c.sx) as i64) << 4;
            let de2_dx = -((b.sy - a.sy) as i64) << 4;
            let de2_dy = ((b.sx - a.sx) as i64) << 4;
            let start_cx = (min_x << 4) + 8;
            let start_cy = (min_y << 4) + 8;
            let mut e0_row = edge_fn(b.sx, b.sy, c.sx, c.sy, start_cx, start_cy);
            let mut e1_row = edge_fn(c.sx, c.sy, a.sx, a.sy, start_cx, start_cy);
            let mut e2_row = edge_fn(a.sx, a.sy, b.sx, b.sy, start_cx, start_cy);
            let span_max = (max_x - min_x) as i64;

            for _py in min_y..=max_y {
                let mut dx_lo = 0i64;
                let mut dx_hi = span_max;
                let non_empty = clip_edge_span(e0_row + bias0, de0_dx, &mut dx_lo, &mut dx_hi)
                    && clip_edge_span(e1_row + bias1, de1_dx, &mut dx_lo, &mut dx_hi)
                    && clip_edge_span(e2_row + bias2, de2_dx, &mut dx_lo, &mut dx_hi);

                let mut e0 = e0_row;
                let mut e1 = e1_row;
                let mut e2 = e2_row;
                for dx in 0..=span_max {
                    let brute = (e0 + bias0) >= 0 && (e1 + bias1) >= 0 && (e2 + bias2) >= 0;
                    let clipped = non_empty && dx >= dx_lo && dx <= dx_hi;
                    assert_eq!(brute, clipped);
                    e0 += de0_dx;
                    e1 += de1_dx;
                    e2 += de2_dx;
                }
                e0_row += de0_dy;
                e1_row += de1_dy;
                e2_row += de2_dy;
            }
        }
    }

    #[test]
    fn fast_sprite_paths_match_reference_shade_pixel() {
        let mut vram_fast = vec![0u8; VRAM_LEN];
        let mut seed = 0xDEAD_BEEF_0123_4567u64;
        // Seed first 4 pages (color + texture) and Z buffer pages with deterministic pattern.
        for px in 0..64u32 {
            for py in 0..64u32 {
                let w = next_u32(&mut seed);
                write_pixel_raw(&mut vram_fast, 0, 1, Psm::Ct32, px, py, w);
                write_pixel_raw(&mut vram_fast, 64, 1, Psm::Ct32, px, py, w.rotate_left(7));
                write_pixel_raw(&mut vram_fast, 128, 1, Psm::Z32, px, py, next_u32(&mut seed));
            }
        }
        let mut clut = ClutCache::default();
        for i in 0..256usize {
            clut.set(i, next_u32(&mut seed));
        }

        let cases = [
            // (textured, use_uv, alpha_blend, date, datm, scanmsk, fb_mask, fba, tpsm, bilinear)
            // Untextured alpha-blended sprite with mask & fba.
            (false, true, true, false, 0u64, 0u8, 0x00FF_0000u32, 1u64, Psm::Ct32, false),
            // Untextured solid sprite with scanmsk=2 and DATE=1.
            (false, true, false, true, 1u64, 2u8, 0u32, 0u64, Psm::Ct32, false),
            // Textured bilinear UV sprite (Ct32 -> Ct32) with DATE=1.
            (true, true, false, true, 0u64, 0u8, 0u32, 0u64, Psm::Ct32, true),
            // Textured bilinear UV sprite (Ct8 -> Ct32) with alpha blend & mask.
            (true, true, true, false, 0u64, 3u8, 0x0000_00FFu32, 1u64, Psm::Ct8, true),
            // Textured bilinear STQ sprite (Ct4 -> Ct32) with alpha blend.
            (true, false, true, false, 0u64, 0u8, 0u32, 0u64, Psm::Ct4, true),
            // Textured nearest UV sprite (Ct16 -> Ct32) with alpha blend & DATE=1.
            (true, true, true, true, 1u64, 0u8, 0u32, 0u64, Psm::Ct16, false),
        ];

        for (textured, use_uv, alpha_blend, date, datm, scanmsk, fb_mask, fba, tpsm, bilinear) in
            cases
        {
            let mut vram_ref = vram_fast.clone();
            let tex0 = 64u64
                | (1u64 << 14)
                | ((tpsm as u64) << 20)
                | (6u64 << 26)
                | (6u64 << 30)
                | (1u64 << 34);
            let tex1 = if bilinear { (1u64 << 5) | (1u64 << 6) } else { 0u64 };
            let test_reg =
                (1u64 << 16) | (1u64 << 17) | (u64::from(date) << 14) | ((datm & 1) << 15);
            let ctx = Context {
                tex0,
                tex1,
                clamp: (1u64) | (1u64 << 2),
                scissor: (63u64 << 16) | (63u64 << 48),
                alpha: (1u64 << 2) | (1u64 << 6) | (0x40u64 << 32),
                test: test_reg,
                fba,
                frame: (1u64 << 16) | (u64::from(fb_mask) << 32),
                zbuf: 4u64, // page 4 = block 128, Z32, unmasked
                ..Context::default()
            };
            let attrs = DrawAttrs {
                prim_type: PrimType::Sprite,
                gouraud: false,
                textured,
                fog: false,
                alpha_blend,
                antialias: false,
                use_uv,
                context: 0,
                fix_fragment: false,
            };
            let v0 = Vertex {
                sx: 5 << 4,
                sy: 3 << 4,
                z: 0x1234_5678,
                r: 0x90,
                g: 0x50,
                b: 0xC0,
                a: 0x60,
                fog: 0xFF,
                u: 2 << 4,
                v: 4 << 4,
                s_bits: 0.125f32.to_bits(),
                t_bits: 0.25f32.to_bits(),
                q_bits: 2.0f32.to_bits(),
            };
            let v1 = Vertex {
                sx: 45 << 4,
                sy: 37 << 4,
                z: 0x2222_3333,
                r: 0xA0,
                g: 0x70,
                b: 0x40,
                a: 0x55,
                fog: 0xFF,
                u: 50 << 4,
                v: 44 << 4,
                s_bits: 1.5f32.to_bits(),
                t_bits: 1.25f32.to_bits(),
                q_bits: 2.0f32.to_bits(),
            };

            let mut env_fast = DrawEnv {
                vram: &mut vram_fast,
                clut: &clut,
                ctx,
                attrs,
                texa: 0x0000_0080_0000_0000,
                fogcol: 0,
                colclamp: 1,
                pabe: 0,
                scanmsk: u64::from(scanmsk),
            };
            draw_primitive(&mut env_fast, &[v0, v1, Vertex::default()], 2);

            // Reference: run per-pixel through `shade_pixel`.
            let mut env_ref = DrawEnv {
                vram: &mut vram_ref,
                clut: &clut,
                ctx,
                attrs,
                texa: 0x0000_0080_0000_0000,
                fogcol: 0,
                colclamp: 1,
                pabe: 0,
                scanmsk: u64::from(scanmsk),
            };
            let state = ShadeState::from_env(&env_ref);
            let span_x = (v1.sx - v0.sx) as f32 / 16.0;
            let span_y = (v1.sy - v0.sy) as f32 / 16.0;
            let origin_x = v0.sx as f32 / 16.0;
            let origin_y = v0.sy as f32 / 16.0;
            let q1 = f32::from_bits(v1.q_bits);
            let inv_q1_w = (state.tex0.width as f32) / q1;
            let inv_q1_h = (state.tex0.height as f32) / q1;
            let (u0, v_0, u1, v_1) = if use_uv {
                (
                    f32::from(v0.u) / 16.0,
                    f32::from(v0.v) / 16.0,
                    f32::from(v1.u) / 16.0,
                    f32::from(v1.v) / 16.0,
                )
            } else {
                (
                    f32::from_bits(v0.s_bits) * inv_q1_w,
                    f32::from_bits(v0.t_bits) * inv_q1_h,
                    f32::from_bits(v1.s_bits) * inv_q1_w,
                    f32::from_bits(v1.t_bits) * inv_q1_h,
                )
            };
            let du_dx = (u1 - u0) / span_x;
            for py in 3..37 {
                let ty = (py as f32 - origin_y) / span_y;
                let tx0 = (5.0 - origin_x) / span_x;
                let mut cur_u = u0 + (u1 - u0) * tx0;
                let cur_v = v_0 + (v_1 - v_0) * ty;
                for px in 5..45 {
                    let tu = if textured {
                        let r = cur_u;
                        cur_u += du_dx;
                        r
                    } else {
                        0.0
                    };
                    let frag = Fragment {
                        x: px,
                        y: py,
                        z: v1.z,
                        rgba: [v1.r, v1.g, v1.b, v1.a],
                        fog: v1.fog,
                        u: tu,
                        v: if textured { cur_v } else { 0.0 },
                        q: if use_uv { 1.0 } else { q1 },
                    };
                    shade_pixel(&mut env_ref, &state, frag);
                }
            }
            assert_eq!(
                vram_fast, vram_ref,
                "fast sprite mismatch for tpsm={tpsm:?} uv={use_uv} date={date} blend={alpha_blend}"
            );
        }
    }

    #[test]
    fn fast_triangle_paths_match_reference_shade_pixel() {
        let mut vram_base = vec![0u8; VRAM_LEN];
        let mut seed = 0x1357_2468_9ABC_DEF0u64;
        for px in 0..64u32 {
            for py in 0..64u32 {
                let w = next_u32(&mut seed);
                write_pixel_raw(&mut vram_base, 0, 1, Psm::Ct32, px, py, w);
                write_pixel_raw(&mut vram_base, 64, 1, Psm::Ct32, px, py, w.rotate_right(5));
                write_pixel_raw(&mut vram_base, 128, 1, Psm::Z32, px, py, next_u32(&mut seed));
            }
        }
        let mut clut = ClutCache::default();
        for i in 0..256usize {
            clut.set(i, next_u32(&mut seed));
        }
        let cases = [
            // (textured, gouraud, alpha_blend, ztest, tpsm, bilinear, const_q)
            (false, true, true, true, Psm::Ct32, false, true),
            (true, false, true, false, Psm::Ct32, true, true),
            (true, true, true, true, Psm::Ct8, true, false),
            (true, true, false, true, Psm::Ct4, true, true),
            (true, false, true, true, Psm::Ct16, false, false),
            (true, true, true, false, Psm::Ct8H, true, false),
        ];
        for (textured, gouraud, alpha_blend, ztest, tpsm, bilinear, const_q) in cases {
            let mut vram_fast = vram_base.clone();
            let mut vram_ref = vram_base.clone();
            let tex0 = 64u64
                | (1u64 << 14)
                | ((tpsm as u64) << 20)
                | (6u64 << 26)
                | (6u64 << 30)
                | (1u64 << 34);
            let tex1 = if bilinear { (1u64 << 5) | (1u64 << 6) } else { 0u64 };
            let ztst = if ztest { 2u64 } else { 1u64 };
            let ctx = Context {
                tex0,
                tex1,
                clamp: 0, // REPEAT
                scissor: (63u64 << 16) | (63u64 << 48),
                alpha: (2u64 << 2) | (1u64 << 6) | (0x50u64 << 32), // AdditiveClamp
                test: (1u64 << 16) | (ztst << 17),
                fba: 0,
                frame: 1u64 << 16,
                zbuf: 4u64,
                ..Context::default()
            };
            let attrs = DrawAttrs {
                prim_type: PrimType::Triangle,
                gouraud,
                textured,
                fog: false,
                alpha_blend,
                antialias: false,
                use_uv: false,
                context: 0,
                fix_fragment: false,
            };
            let v0 = Vertex {
                sx: 4 << 4,
                sy: 5 << 4,
                z: 0x3000_0000,
                r: 0x80,
                g: 0x40,
                b: 0xC0,
                a: 0x60,
                fog: 0xFF,
                s_bits: 0.1f32.to_bits(),
                t_bits: 0.2f32.to_bits(),
                q_bits: 1.0f32.to_bits(),
                ..Vertex::default()
            };
            let v1 = Vertex {
                sx: 52 << 4,
                sy: 11 << 4,
                z: 0x9000_0000,
                r: 0x40,
                g: 0xA0,
                b: 0x20,
                a: 0x70,
                fog: 0xFF,
                s_bits: 1.4f32.to_bits(),
                t_bits: 0.3f32.to_bits(),
                q_bits: (if const_q { 1.0f32 } else { 1.5f32 }).to_bits(),
                ..Vertex::default()
            };
            let v2 = Vertex {
                sx: 18 << 4,
                sy: 54 << 4,
                z: 0x6000_0000,
                r: 0xC0,
                g: 0x80,
                b: 0x90,
                a: 0x80,
                fog: 0xFF,
                s_bits: 0.3f32.to_bits(),
                t_bits: 1.7f32.to_bits(),
                q_bits: (if const_q { 1.0f32 } else { 0.75f32 }).to_bits(),
                ..Vertex::default()
            };

            let mut env_fast = DrawEnv {
                vram: &mut vram_fast,
                clut: &clut,
                ctx,
                attrs,
                texa: 0x0000_0080_0000_0000,
                fogcol: 0,
                colclamp: 1,
                pabe: 0,
                scanmsk: 0,
            };
            draw_primitive(&mut env_fast, &[v0, v1, v2], 3);

            // Reference: brute-force edge evaluation calling `shade_pixel`.
            let mut env_ref = DrawEnv {
                vram: &mut vram_ref,
                clut: &clut,
                ctx,
                attrs,
                texa: 0x0000_0080_0000_0000,
                fogcol: 0,
                colclamp: 1,
                pabe: 0,
                scanmsk: 0,
            };
            let state = ShadeState::from_env(&env_ref);
            let raw_area = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
            let (a, b, c, area) =
                if raw_area > 0 { (v0, v1, v2, raw_area) } else { (v0, v2, v1, -raw_area) };
            let bias0 = if is_top_left(b, c) { 0i64 } else { -1i64 };
            let bias1 = if is_top_left(c, a) { 0i64 } else { -1i64 };
            let bias2 = if is_top_left(a, b) { 0i64 } else { -1i64 };
            let inv_area_f64 = 1.0 / (area as f64);
            let inv_area_f32 = inv_area_f64 as f32;
            for py in 0..64 {
                for px in 0..64 {
                    let cx = (px << 4) + 8;
                    let cy = (py << 4) + 8;
                    let e0 = edge_fn(b.sx, b.sy, c.sx, c.sy, cx, cy);
                    let e1 = edge_fn(c.sx, c.sy, a.sx, a.sy, cx, cy);
                    let e2 = edge_fn(a.sx, a.sy, b.sx, b.sy, cx, cy);
                    if e0 + bias0 < 0 || e1 + bias1 < 0 || e2 + bias2 < 0 {
                        continue;
                    }
                    let w0 = (e0 as f64) * inv_area_f64;
                    let w1 = (e1 as f64) * inv_area_f64;
                    let w2 = (e2 as f64) * inv_area_f64;
                    let z = (f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2 + 0.5)
                        .clamp(0.0, f64::from(u32::MAX)) as u32;
                    let w0f = (e0 as f32) * inv_area_f32;
                    let w1f = (e1 as f32) * inv_area_f32;
                    let w2f = (e2 as f32) * inv_area_f32;
                    let rgba = if gouraud {
                        [
                            bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                            bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                            bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                            bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                        ]
                    } else {
                        [v2.r, v2.g, v2.b, v2.a]
                    };
                    let (u, v, q) = if !textured {
                        (0.0, 0.0, 1.0)
                    } else {
                        let s = f32::from_bits(a.s_bits) * w0f
                            + f32::from_bits(b.s_bits) * w1f
                            + f32::from_bits(c.s_bits) * w2f;
                        let t = f32::from_bits(a.t_bits) * w0f
                            + f32::from_bits(b.t_bits) * w1f
                            + f32::from_bits(c.t_bits) * w2f;
                        let q = f32::from_bits(a.q_bits) * w0f
                            + f32::from_bits(b.q_bits) * w1f
                            + f32::from_bits(c.q_bits) * w2f;
                        let inv_q = 1.0 / q;
                        (
                            s * inv_q * (state.tex0.width as f32),
                            t * inv_q * (state.tex0.height as f32),
                            q,
                        )
                    };
                    shade_pixel(
                        &mut env_ref,
                        &state,
                        Fragment { x: px, y: py, z, rgba, fog: v2.fog, u, v, q },
                    );
                }
            }
            assert_eq!(
                vram_fast, vram_ref,
                "fast triangle mismatch for tpsm={tpsm:?} bilin={bilinear} const_q={const_q}"
            );
        }
    }

    #[test]
    fn self_overlapping_ct16_sprite_preserves_pre_row_texels() {
        let mut vram = vec![0u8; VRAM_LEN];
        // Write distinct G bytes in 32-bit block 0 (x=0..7: G=0x1F) vs block 2 (x=8..15: G=0xE0)
        // in PSMCT32 at page 0 (fbw=1). In PSMCT16, block 0 low16 is x=0..7, high16 is x=8..15,
        // and block 2 low16 is x=16..23, high16 is x=24..31.
        for x in 0..8u32 {
            write_pixel_raw(&mut vram, 0, 1, Psm::Ct32, x, 0, 0x0000_1F00);
            write_pixel_raw(&mut vram, 0, 1, Psm::Ct32, x, 8, 0x0000_E000);
        }
        let ctx = Context {
            frame: (1u64 << 16) | (2u64 << 24) | (0x3FFFu64 << 32), // page 0, fbw=1, Ct16, fbmsk=0x3fff
            tex0: (1u64 << 14)
                | (2u64 << 20)
                | (6u64 << 26)
                | (6u64 << 30)
                | (1u64 << 34)
                | (1u64 << 35), // tbp=0, tbw=1, Ct16, 64x64, RGBA, DECAL
            clamp: 0xAu64 | (63u64 << 14) | (63u64 << 34),
            scissor: (31u64 << 16) | (7u64 << 48),
            ..Context::default()
        };
        let attrs = DrawAttrs {
            prim_type: PrimType::Sprite,
            textured: true,
            use_uv: true,
            ..DrawAttrs::default()
        };
        let clut = ClutCache::default();
        let mut env = DrawEnv {
            vram: &mut vram,
            clut: &clut,
            ctx,
            attrs,
            texa: 0xFFu64 << 32,
            fogcol: 0,
            colclamp: 1,
            pabe: 0,
            scanmsk: 0,
        };
        let v0 = Vertex { sx: 8 * 16, sy: 0, u: 8, v: 8, ..Vertex::default() };
        let v1 =
            Vertex { sx: 40 * 16, sy: 8 * 16, u: 32 * 16 + 8, v: 8 * 16 + 8, ..Vertex::default() };
        draw_primitive(&mut env, &[v0, v1, Vertex::default()], 2);

        // Block 0 (y=0) must copy 0x1F -> alpha, and block 2 (y=8) must copy its own 0xE0 -> alpha
        // without being smeared by block 0's 0x1F written into x=16..23 earlier on the same scanline.
        let p0 = read_pixel_raw(&vram, 0, 1, Psm::Ct32, 0, 0);
        let p2 = read_pixel_raw(&vram, 0, 1, Psm::Ct32, 0, 8);
        assert_eq!((p0 >> 24) & 0xFF, 0x1F, "block 0 alpha should be 0x1F, got {p0:#010x}");
        assert_eq!((p2 >> 24) & 0xFF, 0xE0, "block 2 alpha should be 0xE0, got {p2:#010x}");
    }
}
