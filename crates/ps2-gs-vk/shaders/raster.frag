#version 450

// Hardware PlayStation 2 GS fragment shader.
// Samples directly from canonical swizzled 4 MiB VRAM + CLUT cache SSBOs across
// all PS2 pixel storage modes (PSMCT32/24/16/16S, PSMT8/4/8H/4HL/4HH), with
// hardware dFdx/dFdy anisotropic filtering (1x..16x), CLAMP modes, TEXA, TFX color
// functions, fog, alpha test, and PS2 alpha blend scaling.

layout(location = 0) in vec4 v_rgba;
layout(location = 1) in vec3 v_stq;
layout(location = 2) in float v_fog;
layout(location = 3) flat in uint v_meta_idx;

layout(location = 0) out vec4 out_color;

struct DrawMeta {
    // Word 0: tbp0 (bits 0..13), tbw (14..20), tpsm (21..26), tcc (27), tfx (28..29), use_uv (30), textured (31)
    uint tex_info;
    // Word 1: tw (bits 0..15), th (16..31)
    uint tex_dims;
    // Word 2: wms (0..1), wmt (2..3), minu (4..13), maxu (14..23), filter_mode (24..25), aniso (26..30), fba (31)
    uint clamp_u_info;
    // Word 3: minv (0..9), maxv (10..19), csa_off (20..28), is_16bit_clut (29), colclamp (30), fog_en (31)
    uint clamp_v_clut;
    // Word 4: ta0 (0..7), ta1 (8..15), aem (16), ate (17), atst (18..20), afail (21..22), aref (24..31)
    uint texa_atest;
    // Word 5: fogcol RGB (0..23), alpha_blend (24), alpha_scale_src (25), pabe (26), scanmsk (27..28),
    // reserved (29..30), C is FIX (31)
    uint fog_blend;
    // Word 6: clut_slot index (0..N)
    uint clut_slot;
    // Word 7: alpha_fix (0..7) | use_rt_tex (bit 8) | source form (bits 9..11) | reserved
    uint extra;
};

layout(push_constant) uniform Push {
    vec2 inv_rt_size; // (2.0 / rt_w_1x, 2.0 / rt_h_1x)
    uint render_scale;
    uint invert_ate;  // 0 = normal ATE pass, 1 = inverted ATE second pass (AFAIL = 1/2/3)
} pc;

layout(constant_id = 0) const uint SPEC_TEX_MODE = 0u;
layout(constant_id = 1) const uint SPEC_ALLOW_DISCARD = 1u;
layout(constant_id = 2) const uint SPEC_ALLOW_FOG_FORM = 1u;

layout(set = 0, binding = 0, std430) readonly buffer VramBuf {
    uint vram[];
};

layout(set = 0, binding = 1, std430) readonly buffer ClutBuf {
    uint cluts[];
};

layout(set = 0, binding = 2, std430) readonly buffer MetaBuf {
    DrawMeta metas[];
};

layout(set = 0, binding = 3) uniform sampler2D rt_tex;

layout(set = 1, binding = 0) uniform sampler2D cached_tex;

const uint BLOCK_32[32] = uint[32](
     0u,  1u,  4u,  5u, 16u, 17u, 20u, 21u,
     2u,  3u,  6u,  7u, 18u, 19u, 22u, 23u,
     8u,  9u, 12u, 13u, 24u, 25u, 28u, 29u,
    10u, 11u, 14u, 15u, 26u, 27u, 30u, 31u
);

const uint BLOCK_16[32] = uint[32](
     0u,  2u,  8u, 10u,
     1u,  3u,  9u, 11u,
     4u,  6u, 12u, 14u,
     5u,  7u, 13u, 15u,
    16u, 18u, 24u, 26u,
    17u, 19u, 25u, 27u,
    20u, 22u, 28u, 30u,
    21u, 23u, 29u, 31u
);

const uint BLOCK_16S[32] = uint[32](
     0u,  2u, 16u, 18u,
     1u,  3u, 17u, 19u,
     8u, 10u, 24u, 26u,
     9u, 11u, 25u, 27u,
     4u,  6u, 20u, 22u,
     5u,  7u, 21u, 23u,
    12u, 14u, 28u, 30u,
    13u, 15u, 29u, 31u
);

const uint COL_32[16] = uint[16](
    0u, 1u, 4u, 5u, 8u, 9u, 12u, 13u,
    2u, 3u, 6u, 7u, 10u, 11u, 14u, 15u
);

uint read_vram_pixel(uint base_blocks, uint bw_blocks, uint psm, uint x, uint y) {
    uint bw_b = max(bw_blocks, 1u);
    if (psm == 0x00u || psm == 0x01u || psm == 0x1Bu || psm == 0x24u || psm == 0x2Cu || psm == 0x30u || psm == 0x31u) {
        uint page = (y >> 5u) * bw_b + (x >> 6u);
        uint bx = (x & 63u) >> 3u;
        uint by = (y & 31u) >> 3u;
        uint blk = BLOCK_32[(by << 3u) | bx];
        if (psm == 0x30u || psm == 0x31u) blk ^= 24u;
        uint lx = x & 7u;
        uint ly = y & 7u;
        uint wib = ((ly >> 1u) << 4u) | COL_32[((ly & 1u) << 3u) | lx];
        uint word = ((base_blocks << 6u) + (page << 11u) + (blk << 6u) + wib) & 0xFFFFFu;
        uint val = vram[word];
        if (psm == 0x00u || psm == 0x30u) return val;
        if (psm == 0x01u || psm == 0x31u) return val & 0x00FFFFFFu;
        if (psm == 0x1Bu) return (val >> 24u) & 0xFFu;
        if (psm == 0x24u) return (val >> 24u) & 0x0Fu;
        return (val >> 28u) & 0x0Fu;
    } else if (psm == 0x02u || psm == 0x0Au || psm == 0x32u || psm == 0x3Au) {
        uint page = (y >> 6u) * bw_b + (x >> 6u);
        uint bx = (x & 63u) >> 4u;
        uint by = (y & 63u) >> 3u;
        uint blk = (psm == 0x02u || psm == 0x32u) ? BLOCK_16[(by << 2u) | bx] : BLOCK_16S[(by << 2u) | bx];
        if (psm == 0x32u || psm == 0x3Au) blk ^= 24u;
        uint lx = x & 15u;
        uint ly = y & 7u;
        uint wib = ((ly >> 1u) << 4u) | COL_32[((ly & 1u) << 3u) | (lx & 7u)];
        uint sub = lx >> 3u;
        uint word = ((base_blocks << 6u) + (page << 11u) + (blk << 6u) + wib) & 0xFFFFFu;
        return (vram[word] >> (sub << 4u)) & 0xFFFFu;
    } else if (psm == 0x13u) {
        uint ppr = max(bw_b >> 1u, 1u);
        uint page = (y >> 6u) * ppr + (x >> 7u);
        uint bx = (x & 127u) >> 4u;
        uint by = (y & 63u) >> 4u;
        uint blk = BLOCK_32[(by << 3u) | bx];
        uint lx = x & 15u;
        uint ly = y & 15u;
        uint col = ly >> 2u;
        uint cy = ly & 3u;
        uint xr = ((col ^ (cy >> 1u)) & 1u) << 2u;
        uint wx = (lx & 7u) ^ xr;
        uint wib = (col << 4u) | COL_32[((cy & 1u) << 3u) | wx];
        uint sub = ((lx >> 3u) << 1u) | (cy >> 1u);
        uint word = ((base_blocks << 6u) + (page << 11u) + (blk << 6u) + wib) & 0xFFFFFu;
        return (vram[word] >> (sub << 3u)) & 0xFFu;
    } else if (psm == 0x14u) {
        uint ppr = max(bw_b >> 1u, 1u);
        uint page = (y >> 7u) * ppr + (x >> 7u);
        uint bx = (x & 127u) >> 5u;
        uint by = (y & 127u) >> 4u;
        uint blk = BLOCK_16[(by << 2u) | bx];
        uint lx = x & 31u;
        uint ly = y & 15u;
        uint col = ly >> 2u;
        uint cy = ly & 3u;
        uint xr = ((col ^ (cy >> 1u)) & 1u) << 2u;
        uint wx = (lx & 7u) ^ xr;
        uint wib = (col << 4u) | COL_32[((cy & 1u) << 3u) | wx];
        uint sub = ((lx >> 3u) << 1u) | (cy >> 1u);
        uint word = ((base_blocks << 6u) + (page << 11u) + (blk << 6u) + wib) & 0xFFFFFu;
        return (vram[word] >> (sub << 2u)) & 0x0Fu;
    }
    return 0u;
}

uint clamp_coord(int c, uint size, uint mode, uint cmin, uint cmax) {
    uint mask = max(size, 1u) - 1u;
    if (mode == 0u) {
        return uint(c) & mask;
    } else if (mode == 1u) {
        return uint(clamp(c, 0, int(mask)));
    } else if (mode == 2u) {
        return uint(max(clamp(c, int(cmin), int(cmax)), 0));
    } else {
        return (uint(c) & cmin) | cmax;
    }
}

vec4 fetch_texel(DrawMeta m, uint x, uint y) {
    uint tbp0 = m.tex_info & 0x3FFFu;
    uint tbw = (m.tex_info >> 14u) & 0x3Fu;
    uint tpsm = (m.tex_info >> 21u) & 0x3Fu;
    uint raw = read_vram_pixel(tbp0, tbw, tpsm, x, y);

    uint rgba;
    if (tpsm == 0x00u || tpsm == 0x30u) {
        rgba = raw;
    } else if (tpsm == 0x01u || tpsm == 0x31u) {
        uint ta0 = m.texa_atest & 0xFFu;
        bool aem = ((m.texa_atest >> 16u) & 1u) != 0u;
        uint a = (aem && raw == 0u) ? 0u : ta0;
        rgba = raw | (a << 24u);
    } else if (tpsm == 0x02u || tpsm == 0x0Au || tpsm == 0x32u || tpsm == 0x3Au) {
        uint r = (raw & 0x1Fu) << 3u;
        uint g = ((raw >> 5u) & 0x1Fu) << 3u;
        uint b = ((raw >> 10u) & 0x1Fu) << 3u;
        uint ta0 = m.texa_atest & 0xFFu;
        uint ta1 = (m.texa_atest >> 8u) & 0xFFu;
        bool aem = ((m.texa_atest >> 16u) & 1u) != 0u;
        uint a = ((raw & 0x8000u) != 0u) ? ta1 : ((aem && (raw & 0x7FFFu) == 0u) ? 0u : ta0);
        rgba = r | (g << 8u) | (b << 16u) | (a << 24u);
    } else {
        uint csa_off = (m.clamp_v_clut >> 20u) & 0x1FFu;
        uint entry_mask = (((m.clamp_v_clut >> 29u) & 1u) != 0u) ? 0x1FFu : 0xFFu;
        uint idx = (csa_off + raw) & entry_mask;
        rgba = cluts[m.clut_slot * 512u + idx];
    }

    return vec4(
        float(rgba & 255u),
        float((rgba >> 8u) & 255u),
        float((rgba >> 16u) & 255u),
        float((rgba >> 24u) & 255u)
    );
}

vec4 sample_bilinear(DrawMeta m, vec2 uv) {
    uint tw = m.tex_dims & 0xFFFFu;
    uint th = m.tex_dims >> 16u;
    uint wms = m.clamp_u_info & 3u;
    uint wmt = (m.clamp_u_info >> 2u) & 3u;
    uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
    uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
    uint minv = m.clamp_v_clut & 0x3FFu;
    uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;

    vec2 f = uv - vec2(0.5);
    ivec2 p0 = ivec2(floor(f));
    vec2 frac = clamp(f - vec2(p0), vec2(0.0), vec2(1.0));
    uint ix0 = clamp_coord(p0.x, tw, wms, minu, maxu);
    uint iy0 = clamp_coord(p0.y, th, wmt, minv, maxv);
    uint ix1 = clamp_coord(p0.x + 1, tw, wms, minu, maxu);
    uint iy1 = clamp_coord(p0.y + 1, th, wmt, minv, maxv);

    vec4 c00 = fetch_texel(m, ix0, iy0);
    vec4 c10 = fetch_texel(m, ix1, iy0);
    vec4 c01 = fetch_texel(m, ix0, iy1);
    vec4 c11 = fetch_texel(m, ix1, iy1);
    return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
}

uint clamp_coord_scaled(int c, uint size_1x, uint mode, uint cmin_1x, uint cmax_1x, uint scale) {
    uint size_s = max(size_1x, 1u) * scale;
    if (mode == 0u) {
        int m = int(size_s);
        int r = c % m;
        return uint(r < 0 ? r + m : r);
    } else if (mode == 1u) {
        return uint(clamp(c, 0, int(size_s) - 1));
    } else if (mode == 2u) {
        int lo = int(cmin_1x * scale);
        int hi = int((cmax_1x + 1u) * scale) - 1;
        return uint(max(clamp(c, lo, max(hi, lo)), 0));
    } else {
        int sc = int(scale);
        int c1 = (c >= 0) ? (c / sc) : ((c - sc + 1) / sc);
        int sub = c - c1 * sc;
        uint w1 = (uint(c1) & cmin_1x) | cmax_1x;
        return w1 * scale + uint(sub);
    }
}

vec4 fetch_rt_texel(DrawMeta m, uint ix_s, uint iy_s) {
    ivec2 sz = textureSize(rt_tex, 0);
    ivec2 p = clamp(ivec2(int(ix_s), int(iy_s)), ivec2(0), max(sz - ivec2(1), ivec2(0)));
    vec4 c = texelFetch(rt_tex, p, 0) * 255.0;
    uint tpsm = (m.tex_info >> 21u) & 0x3Fu;
    if (tpsm == 0x01u || tpsm == 0x31u) {
        uint ta0 = m.texa_atest & 0xFFu;
        bool aem = ((m.texa_atest >> 16u) & 1u) != 0u;
        bool zero_rgb = (c.r < 0.5 && c.g < 0.5 && c.b < 0.5);
        c.a = (aem && zero_rgb) ? 0.0 : float(ta0);
    } else if (tpsm == 0x02u || tpsm == 0x0Au) {
        uint ta0 = m.texa_atest & 0xFFu;
        uint ta1 = (m.texa_atest >> 8u) & 0xFFu;
        bool aem = ((m.texa_atest >> 16u) & 1u) != 0u;
        bool zero_rgb = (c.r < 0.5 && c.g < 0.5 && c.b < 0.5);
        c.a = (c.a >= 128.0) ? float(ta1) : ((aem && zero_rgb) ? 0.0 : float(ta0));
    }
    return c;
}

vec4 sample_rt_bilinear(DrawMeta m, vec2 uv_s, uint scale) {
    uint tw = m.tex_dims & 0xFFFFu;
    uint th = m.tex_dims >> 16u;
    uint wms = m.clamp_u_info & 3u;
    uint wmt = (m.clamp_u_info >> 2u) & 3u;
    uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
    uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
    uint minv = m.clamp_v_clut & 0x3FFu;
    uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;

    vec2 f = uv_s - vec2(0.5);
    ivec2 p0 = ivec2(floor(f));
    vec2 frac = clamp(f - vec2(p0), vec2(0.0), vec2(1.0));
    uint ix0 = clamp_coord_scaled(p0.x, tw, wms, minu, maxu, scale);
    uint iy0 = clamp_coord_scaled(p0.y, th, wmt, minv, maxv, scale);
    uint ix1 = clamp_coord_scaled(p0.x + 1, tw, wms, minu, maxu, scale);
    uint iy1 = clamp_coord_scaled(p0.y + 1, th, wmt, minv, maxv, scale);

    vec4 c00 = fetch_rt_texel(m, ix0, iy0);
    vec4 c10 = fetch_rt_texel(m, ix1, iy0);
    vec4 c01 = fetch_rt_texel(m, ix0, iy1);
    vec4 c11 = fetch_rt_texel(m, ix1, iy1);
    return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
}

vec4 sample_rt_tex(DrawMeta m, vec2 uv) {
    uint tw = m.tex_dims & 0xFFFFu;
    uint th = m.tex_dims >> 16u;
    uint wms = m.clamp_u_info & 3u;
    uint wmt = (m.clamp_u_info >> 2u) & 3u;
    uint filter_mode = (m.clamp_u_info >> 24u) & 3u;
    uint tpsm = (m.tex_info >> 21u) & 0x3Fu;
    uint scale = max(pc.render_scale, 1u);
    vec2 uv_s = uv * float(scale);

    // Hardware bilinear path for CLAMP / REGION_CLAMP direct RT sampling.
    bool aem = ((m.texa_atest >> 16u) & 1u) != 0u;
    if (filter_mode != 0u
        && (wms == 1u || wms == 2u)
        && (wmt == 1u || wmt == 2u)
        && (tpsm == 0x00u || (tpsm == 0x01u && !aem)))
    {
        vec2 sz = vec2(textureSize(rt_tex, 0));
        uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
        uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
        uint minv = m.clamp_v_clut & 0x3FFu;
        uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;
        float lo_x = (wms == 2u) ? (float(minu * scale) + 0.5) : 0.5;
        float hi_x = (wms == 2u) ? (float((maxu + 1u) * scale) - 0.5) : (float(tw * scale) - 0.5);
        hi_x = min(max(hi_x, lo_x), sz.x - 0.5);
        lo_x = min(lo_x, hi_x);
        float lo_y = (wmt == 2u) ? (float(minv * scale) + 0.5) : 0.5;
        float hi_y = (wmt == 2u) ? (float((maxv + 1u) * scale) - 0.5) : (float(th * scale) - 0.5);
        hi_y = min(max(hi_y, lo_y), sz.y - 0.5);
        lo_y = min(lo_y, hi_y);
        vec2 uv_c = clamp(uv_s, vec2(lo_x, lo_y), vec2(hi_x, hi_y));
        vec4 c = textureLod(rt_tex, uv_c / sz, 0.0) * 255.0;
        if (tpsm == 0x01u) {
            c.a = float(m.texa_atest & 0xFFu);
        }
        return c;
    }

    if (filter_mode == 0u) {
        uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
        uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
        uint minv = m.clamp_v_clut & 0x3FFu;
        uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;
        ivec2 ip = ivec2(floor(uv_s));
        uint ix = clamp_coord_scaled(ip.x, tw, wms, minu, maxu, scale);
        uint iy = clamp_coord_scaled(ip.y, th, wmt, minv, maxv, scale);
        return fetch_rt_texel(m, ix, iy);
    }
    return sample_rt_bilinear(m, uv_s, scale);
}

vec4 sample_texture(DrawMeta m, vec2 uv) {
    uint tw = m.tex_dims & 0xFFFFu;
    uint th = m.tex_dims >> 16u;
    uint wms = m.clamp_u_info & 3u;
    uint wmt = (m.clamp_u_info >> 2u) & 3u;
    uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
    uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
    uint minv = m.clamp_v_clut & 0x3FFu;
    uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;
    uint filter_mode = (m.clamp_u_info >> 24u) & 3u; // 0=nearest, 1=bilinear
    uint max_aniso = (m.clamp_u_info >> 26u) & 31u;

    if (SPEC_TEX_MODE != 3u && (m.extra & 0x100u) != 0u) {
        return sample_rt_tex(m, uv);
    }

    if (filter_mode == 0u) {
        // A coordinate on a texel's edge must not fall to the texel before it.
        ivec2 ip = ivec2(floor(uv + vec2(1.0 / 512.0)));
        uint ix = clamp_coord(ip.x, tw, wms, minu, maxu);
        uint iy = clamp_coord(ip.y, th, wmt, minv, maxv);
        return fetch_texel(m, ix, iy);
    }

    if (max_aniso <= 1u) {
        return sample_bilinear(m, uv);
    }

    // Hardware screen-space derivative anisotropic filtering (2x..16x).
    vec2 dx = dFdx(uv);
    vec2 dy = dFdy(uv);
    float len_x = length(dx);
    float len_y = length(dy);
    vec2 major = (len_x >= len_y) ? dx : dy;
    float major_len = max(len_x, len_y);
    float minor_len = min(len_x, len_y);
    if (major_len <= 1.0 || minor_len <= 1e-4) {
        return sample_bilinear(m, uv);
    }
    int taps = clamp(int(ceil(major_len / minor_len)), 1, int(max_aniso));
    if (taps <= 1) {
        return sample_bilinear(m, uv);
    }
    vec4 acc = vec4(0.0);
    float inv_taps = 1.0 / float(taps);
    for (int i = 0; i < taps; ++i) {
        float offset = (float(i) + 0.5) * inv_taps - 0.5;
        acc += sample_bilinear(m, uv + major * offset);
    }
    return acc * inv_taps;
}

bool alpha_test_pass(float a_255, uint atst, float aref) {
    int a = int(round(a_255));
    int r = int(aref);
    if (atst == 0u) return false;       // NEVER
    if (atst == 1u) return true;        // ALWAYS
    if (atst == 2u) return a < r;       // LESS
    if (atst == 3u) return a <= r;      // LEQUAL
    if (atst == 4u) return a == r;      // EQUAL
    if (atst == 5u) return a >= r;      // GEQUAL
    if (atst == 6u) return a > r;       // GREATER
    return a != r;                      // NOTEQUAL
}

vec4 sample_cached_tex(DrawMeta m, bool use_uv) {
    uint tw = m.tex_dims & 0xFFFFu;
    uint th = m.tex_dims >> 16u;
    uint wms = m.clamp_u_info & 3u;
    uint wmt = (m.clamp_u_info >> 2u) & 3u;
    vec2 uv_px;
    if (use_uv) {
        uv_px = v_stq.xy;
    } else {
        float inv_q = (abs(v_stq.z) > 1e-12) ? (1.0 / v_stq.z) : 1.0;
        uv_px = v_stq.xy * (inv_q * vec2(float(tw), float(th)));
    }
    uint filter_mode = (m.clamp_u_info >> 24u) & 3u;
    if (filter_mode == 0u) {
        uv_px += vec2(1.0 / 512.0);
    }
    float rw = float(tw);
    float rh = float(th);
    if (wms == 2u) {
        uint minu = (m.clamp_u_info >> 4u) & 0x3FFu;
        uint maxu = (m.clamp_u_info >> 14u) & 0x3FFu;
        uv_px.x -= float(minu);
        rw = float(maxu - minu + 1u);
    }
    if (wmt == 2u) {
        uint minv = m.clamp_v_clut & 0x3FFu;
        uint maxv = (m.clamp_v_clut >> 10u) & 0x3FFu;
        uv_px.y -= float(minv);
        rh = float(maxv - minv + 1u);
    }
    return textureLod(cached_tex, uv_px / vec2(rw, rh), 0.0) * 255.0;
}

void main() {
    DrawMeta m = metas[v_meta_idx];

    // SCANMSK even/odd scanline discard (evaluated in 1x GS scanline coordinates).
    if (SPEC_ALLOW_DISCARD != 0u) {
        uint scanmsk = (m.fog_blend >> 27u) & 3u;
        if (scanmsk >= 2u) {
            uint y_1x = uint(gl_FragCoord.y) / max(pc.render_scale, 1u);
            if (scanmsk == 2u && ((y_1x & 1u) == 0u)) discard;
            if (scanmsk == 3u && ((y_1x & 1u) != 0u)) discard;
        }
    }

    vec4 col = floor(clamp(v_rgba, vec4(0.0), vec4(255.0)) + vec4(0.5));

    if (SPEC_TEX_MODE != 1u) {
        bool textured = (SPEC_TEX_MODE >= 2u) || ((m.tex_info & 0x80000000u) != 0u);
        if (textured) {
            bool use_uv = (m.tex_info & 0x40000000u) != 0u;
            vec4 tex;
            if (SPEC_TEX_MODE == 2u || (SPEC_TEX_MODE == 0u && (m.extra & 0x1000u) != 0u)) {
                tex = sample_cached_tex(m, use_uv);
            } else {
                vec2 uv;
                if (use_uv) {
                    uv = v_stq.xy;
                } else {
                    float inv_q = (abs(v_stq.z) > 1e-12) ? (1.0 / v_stq.z) : 1.0;
                    uint tw = m.tex_dims & 0xFFFFu;
                    uint th = m.tex_dims >> 16u;
                    uv = vec2(v_stq.x * inv_q * float(tw), v_stq.y * inv_q * float(th));
                }
                if (SPEC_TEX_MODE == 4u) {
                    tex = sample_rt_tex(m, uv);
                } else {
                    tex = sample_texture(m, uv);
                }
            }
            uint tcc = (m.tex_info >> 27u) & 1u;
            uint tfx = (m.tex_info >> 28u) & 3u;
            // The products are shifted right by 7, which drops the fraction
            // (ps2tek, "GS Textures").
            tex = floor(tex + vec4(0.5));
            vec4 product = min(floor(tex * col * (1.0 / 128.0)), vec4(255.0));
            if (tfx == 0u) {
                // MODULATE
                col.rgb = product.rgb;
                col.a = (tcc != 0u) ? product.a : col.a;
            } else if (tfx == 1u) {
                // DECAL
                col.rgb = tex.rgb;
                col.a = (tcc != 0u) ? tex.a : col.a;
            } else if (tfx == 2u) {
                // HIGHLIGHT
                col.rgb = min(product.rgb + vec3(col.a), vec3(255.0));
                col.a = (tcc != 0u) ? min(tex.a + col.a, 255.0) : col.a;
            } else {
                // HIGHLIGHT2
                col.rgb = min(product.rgb + vec3(col.a), vec3(255.0));
                col.a = (tcc != 0u) ? tex.a : col.a;
            }
        }
    }

    // Fog: ((F * color) >> 8) + (((255 - F) * FOGCOL) >> 8) (ps2tek, "GS Fog").
    if (SPEC_ALLOW_FOG_FORM != 0u) {
        bool fog_en = (m.clamp_v_clut & 0x80000000u) != 0u;
        if (fog_en) {
            vec3 fog_rgb = vec3(
                float(m.fog_blend & 255u),
                float((m.fog_blend >> 8u) & 255u),
                float((m.fog_blend >> 16u) & 255u)
            );
            float f = floor(clamp(v_fog, 0.0, 1.0) * 255.0 + 0.5);
            col.rgb = floor(f * col.rgb * (1.0 / 256.0))
                    + floor((255.0 - f) * fog_rgb * (1.0 / 256.0));
        }
    }

    // Alpha test (`ATE`). When `pc.invert_ate != 0`, invert the pass predicate so a
    // batched second pass (`AFAIL = 1/2/3`) reuses the same vertex and metadata slice.
    if (SPEC_ALLOW_DISCARD != 0u) {
        bool ate = ((m.texa_atest >> 17u) & 1u) != 0u;
        if (ate) {
            uint atst = (m.texa_atest >> 18u) & 7u;
            float aref = float((m.texa_atest >> 24u) & 255u);
            bool passed = alpha_test_pass(col.a, atst, aref);
            if (pc.invert_ate != 0u) {
                passed = !passed;
            }
            if (!passed) {
                discard;
            }
        }
    }

    // Blending uses the alpha from before FBA, which only changes what is stored.
    float source_a = col.a;

    // FBA bit sets bit 7 of output alpha.
    bool fba = (m.clamp_u_info & 0x80000000u) != 0u;
    if (fba) {
        col.a = (col.a < 128.0) ? col.a + 128.0 : col.a;
    }

    // PS2 alpha blending uses 0x80 (128) as 1.0 (100% weight).
    bool alpha_blend = ((m.fog_blend >> 24u) & 1u) != 0u;
    bool alpha_scale_src = ((m.fog_blend >> 25u) & 1u) != 0u;
    bool pabe = ((m.fog_blend >> 26u) & 1u) != 0u;
    float out_a = col.a * (1.0 / 255.0);
    if (alpha_blend && alpha_scale_src) {
        if (pabe && col.a < 128.0) {
            out_a = 1.0;
        } else {
            out_a = clamp(col.a * (1.0 / 128.0), 0.0, 1.0);
        }
    }

    // What a blend equation adds to Cd, or takes from it, where that is more than
    // a blend factor can do (`SourceForm` in lib.rs). `C` is As or FIX, from 0 to
    // 255 / 128. A product that is subtracted rounds up, as it is negative when
    // the GS shifts it. The target's 8 bits clamp as `COLCLAMP` does.
    if (SPEC_ALLOW_FOG_FORM != 0u) {
        uint form = (m.extra >> 9u) & 7u;
        if (form != 0u) {
            float c = ((m.fog_blend & 0x80000000u) != 0u) ? float(m.extra & 0xFFu) : source_a;
            vec3 scaled = col.rgb * c * (1.0 / 128.0);
            if (form == 1u) {
                col.rgb = floor(scaled);
            } else if (form == 2u) {
                col.rgb = ceil(scaled);
            } else if (form == 3u) {
                col.rgb += floor(scaled);
            } else if (form == 4u) {
                col.rgb -= ceil(scaled);
            } else if (form == 5u) {
                col.rgb = vec3(c * (255.0 / 128.0));
            } else {
                col.rgb = floor(col.rgb * min(c, 128.0) * (1.0 / 128.0));
            }
        }
    }

    out_color = vec4(clamp(col.rgb * (1.0 / 255.0), vec3(0.0), vec3(1.0)), out_a);
}
