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
use crate::texture::{ClampConfig, ClutCache, apply_color_function, sample_texture_decoded};
use crate::vram::{
    Psm, VRAM_LEN, mask_z_for_psm, pixel_word_ct32, pixel_word_z32, read_fb_rgba32, read_pixel_raw,
    write_fb_rgba32, write_pixel_raw, write_word,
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
        Self {
            sx0,
            sy0,
            sx1,
            sy1,
            tex0: Tex0Config::from_u64(env.ctx.tex0),
            tex1: env.ctx.tex1,
            clamp: ClampConfig::from_u64(env.ctx.clamp),
            texa: env.texa,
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

    // Fast path for untextured solid fills/clears (no fog, no blend, no DATE,
    // no scanline mask, unmasked 32-bit FB, unconditional Z test).
    if !env.attrs.textured
        && !env.attrs.fog
        && !env.attrs.alpha_blend
        && !state.test.date
        && state.scanmsk < 2
        && state.fb_mask == 0
        && state.fpsm == Psm::Ct32
        && (!state.test.zte || state.test.ztst == 1)
        && env.vram.len() >= VRAM_LEN
    {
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
        if write_alpha {
            let out_a = if state.fba { rgba[3] | 0x80 } else { rgba[3] };
            let final_rgba32 = u32::from(rgba[0])
                | (u32::from(rgba[1]) << 8)
                | (u32::from(rgba[2]) << 16)
                | (u32::from(out_a) << 24);
            let do_zb = write_zb && !state.zbuf_masked;
            let masked_z = mask_z_for_psm(z, state.zpsm);
            let fast_z32 = do_zb && state.zpsm == Psm::Z32;
            let fbp = state.fbp;
            let fbw = state.fbw;
            let zbp = state.zbp;
            let zpsm = state.zpsm;
            for py in y_start as u32..y_end as u32 {
                for px in x_start as u32..x_end as u32 {
                    if write_fb {
                        let w = pixel_word_ct32(fbp, fbw, px, py);
                        write_word(env.vram, w, final_rgba32);
                    }
                    if fast_z32 {
                        let zw = pixel_word_z32(zbp, fbw, px, py);
                        write_word(env.vram, zw, masked_z);
                    } else if do_zb {
                        write_pixel_raw(env.vram, zbp, fbw, zpsm, px, py, masked_z);
                    }
                }
            }
            return;
        }
    }

    let inv_span_x = if span_x != 0.0 { 1.0 / span_x } else { 0.0 };
    let inv_span_y = if span_y != 0.0 { 1.0 / span_y } else { 0.0 };
    let du_dx = (u1 - u0) * inv_span_x;
    let ds_dx = (s1 - s0) * inv_span_x;
    let inv_q1_w = if q1 != 0.0 && q1.is_finite() { (tex0.width as f32) / q1 } else { 0.0 };
    let inv_q1_h = if q1 != 0.0 && q1.is_finite() { (tex0.height as f32) / q1 } else { 0.0 };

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
            shade_pixel(env, state, frag);
        }
    }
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

/// Rasterizes a triangle with 64-bit integer edge functions and a watertight
/// top-left fill rule at pixel centers `(px * 16 + 8, py * 16 + 8)`.
///
/// The GS has no native backface culling (ps2tek, "GS Vertex Attributes"), so
/// both winding orders are rasterized.
fn draw_triangle(env: &mut DrawEnv<'_>, state: &ShadeState, v0: Vertex, v1: Vertex, v2: Vertex) {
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

    for py in min_y..=max_y {
        if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
            e0_row += de0_dy;
            e1_row += de1_dy;
            e2_row += de2_dy;
            continue;
        }
        let mut e0 = e0_row;
        let mut e1 = e1_row;
        let mut e2 = e2_row;
        for px in min_x..=max_x {
            if (e0 + bias0) >= 0 && (e1 + bias1) >= 0 && (e2 + bias2) >= 0 {
                let w0 = (e0 as f64) * inv_area_f64;
                let w1 = (e1 as f64) * inv_area_f64;
                let w2 = (e2 as f64) * inv_area_f64;
                let w0f = (e0 as f32) * inv_area_f32;
                let w1f = (e1 as f32) * inv_area_f32;
                let w2f = (e2 as f32) * inv_area_f32;

                let z_f = f64::from(a.z) * w0 + f64::from(b.z) * w1 + f64::from(c.z) * w2;
                let z = (z_f + 0.5).clamp(0.0, f64::from(u32::MAX)) as u32;

                let rgba = if env.attrs.gouraud {
                    [
                        bary_u8(a.r, b.r, c.r, w0f, w1f, w2f),
                        bary_u8(a.g, b.g, c.g, w0f, w1f, w2f),
                        bary_u8(a.b, b.b, c.b, w0f, w1f, w2f),
                        bary_u8(a.a, b.a, c.a, w0f, w1f, w2f),
                    ]
                } else {
                    [provoking.r, provoking.g, provoking.b, provoking.a]
                };

                let fog = if env.attrs.fog {
                    bary_u8(a.fog, b.fog, c.fog, w0f, w1f, w2f)
                } else {
                    provoking.fog
                };

                let (u, v, q) = if !env.attrs.textured {
                    (0.0, 0.0, 1.0)
                } else if env.attrs.use_uv {
                    let u = (f32::from(a.u) * w0f + f32::from(b.u) * w1f + f32::from(c.u) * w2f)
                        * 0.0625;
                    let v = (f32::from(a.v) * w0f + f32::from(b.v) * w1f + f32::from(c.v) * w2f)
                        * 0.0625;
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

                shade_pixel(env, state, Fragment { x: px, y: py, z, rgba, fog, u, v, q });
            }
            e0 += de0_dx;
            e1 += de1_dx;
            e2 += de2_dx;
        }
        e0_row += de0_dy;
        e1_row += de1_dy;
        e2_row += de2_dy;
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
    let px = frag.x as u32;
    let py = frag.y as u32;

    // 1b. Scanline mask (`SCANMSK`: 2 = mask even Y, 3 = mask odd Y).
    if (state.scanmsk == 2 && (py & 1) == 0) || (state.scanmsk == 3 && (py & 1) == 1) {
        return;
    }

    // 2. Texture mapping & color function (ps2tek, "GS Textures").
    let mut color = frag.rgba;
    if env.attrs.textured {
        let texel = sample_texture_decoded(
            env.vram,
            env.clut,
            state.tex0,
            state.tex1,
            state.clamp,
            state.texa,
            frag.u,
            frag.v,
            frag.q,
        );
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
    let test = state.test;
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
    let fbw = state.fbw;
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

    // 6. Depth test (ps2tek, "GS Tests and Pixel Control").
    let zbp = state.zbp;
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
