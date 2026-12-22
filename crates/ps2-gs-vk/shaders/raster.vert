#version 450

// Hardware PlayStation 2 GS vertex shader.
// Coordinates are in 1x GS framebuffer pixel space; the viewport scales them
// to `(rt_width * render_scale, rt_height * render_scale)`. Because `gl_Position.w == 1.0`,
// `STQ` (`s = u*q, t = v*q, q = 1/w`) interpolates linearly in screen space and divides
// by `q` in the fragment shader, matching PS2 GS perspective-correct texturing exactly.

layout(location = 0) in vec4 in_pos_z_fog; // (x_px, y_px, z_norm, fog_0_1)
layout(location = 1) in vec4 in_rgba;      // (r, g, b, a) in 0..255
layout(location = 2) in vec3 in_stq;       // (s_or_u, t_or_v, q)
layout(location = 3) in uint in_meta_idx;

layout(push_constant) uniform Push {
    vec2 inv_rt_size; // (2.0 / rt_w_1x, 2.0 / rt_h_1x)
    uint render_scale;
    uint _pad;
} pc;

layout(location = 0) out vec4 v_rgba;
layout(location = 1) out vec3 v_stq;
layout(location = 2) out float v_fog;
layout(location = 3) flat out uint v_meta_idx;

void main() {
    float ndc_x = in_pos_z_fog.x * pc.inv_rt_size.x - 1.0;
    float ndc_y = in_pos_z_fog.y * pc.inv_rt_size.y - 1.0;
    gl_Position = vec4(ndc_x, ndc_y, clamp(in_pos_z_fog.z, 0.0, 1.0), 1.0);
    v_rgba = in_rgba;
    v_stq = in_stq;
    v_fog = in_pos_z_fog.w;
    v_meta_idx = in_meta_idx;
}
