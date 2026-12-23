#version 450

// Hardware PlayStation 2 GS vertex shader.
// Decodes the vertices that the GS was given: 12.4 positions, 8-bit colors and fog, and
// texture coordinates as S, T, Q or as 10.4 U, V. A triangle's vertices are found by index,
// so a vertex of a strip or a fan is there once.
// Coordinates are in 1x GS framebuffer pixel space; the viewport scales them
// to `(rt_width * render_scale, rt_height * render_scale)`. Because `gl_Position.w == 1.0`,
// `STQ` (`s = u*q, t = v*q, q = 1/w`) interpolates linearly in screen space and divides
// by `q` in the fragment shader, matching PS2 GS perspective-correct texturing exactly.

// Eight words a vertex (`HwVertex` in ps2-gs).
layout(set = 0, binding = 4, std430) readonly buffer VertexBuf {
    uvec4 half_vertex[];
} vb;

layout(push_constant) uniform Push {
    vec2 inv_rt_size; // (2.0 / rt_w_1x, 2.0 / rt_h_1x)
    uint render_scale;
    uint _pad;
} pc;

layout(location = 0) out vec4 v_rgba;
layout(location = 1) out vec3 v_stq;
layout(location = 2) out float v_fog;
layout(location = 3) flat out uint v_meta_idx;

const uint META_MASK = 0x07FFFFFFu;
const uint UV_FIXED = 0x08000000u;
// Floats, with the color in the next eight words.
const uint WIDE = 0x10000000u;

void main() {
    uvec4 lo = vb.half_vertex[gl_VertexIndex * 2];
    uvec4 hi = vb.half_vertex[gl_VertexIndex * 2 + 1];
    vec4 pos_z_fog;
    if ((hi.w & WIDE) != 0u) {
        pos_z_fog = uintBitsToFloat(lo);
        v_rgba = uintBitsToFloat(vb.half_vertex[gl_VertexIndex * 2 + 2]);
    } else {
        uint z_bits = hi.w >> 29;
        float z = z_bits == 2u ? float(lo.z & 0xFFFFu) * (1.0 / 65536.0)
            : z_bits == 1u ? float(lo.z & 0xFFFFFFu) * (1.0 / 16777216.0)
            : float(lo.z) * (1.0 / 4294967296.0);
        pos_z_fog = vec4(
            float(bitfieldExtract(int(lo.x), 0, 24)) * (1.0 / 16.0),
            float(int(lo.y)) * (1.0 / 16.0),
            z,
            float(lo.x >> 24) * (1.0 / 255.0)
        );
        v_rgba = vec4((uvec4(lo.w) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu);
    }
    if ((hi.w & UV_FIXED) != 0u) {
        v_stq = vec3(float(hi.x & 0xFFFFu) * (1.0 / 16.0), float(hi.x >> 16) * (1.0 / 16.0), 1.0);
    } else {
        // Compared as bits: a tiny Q is not zero, whatever the GPU does with denormals.
        bool no_q = (hi.w & WIDE) == 0u && (hi.z & 0x7FFFFFFFu) == 0u;
        v_stq = uintBitsToFloat(uvec3(hi.xy, no_q ? 0x3F800000u : hi.z));
    }
    float ndc_x = pos_z_fog.x * pc.inv_rt_size.x - 1.0;
    float ndc_y = pos_z_fog.y * pc.inv_rt_size.y - 1.0;
    gl_Position = vec4(ndc_x, ndc_y, clamp(pos_z_fog.z, 0.0, 1.0), 1.0);
    v_fog = pos_z_fog.w;
    v_meta_idx = hi.w & META_MASK;
}
