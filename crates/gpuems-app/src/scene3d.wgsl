// 3D wgpu scene shaders: shaded geometry meshes, wireframe lines, 3D live field cut plane, and blit.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;

struct MeshVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
}

struct MeshVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs_mesh(in: MeshVertIn) -> MeshVertOut {
    var out: MeshVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_mesh(in: MeshVertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let l = normalize(cam.light_dir.xyz);
    let ndotl = abs(dot(n, l));
    let shade = 0.38 + 0.62 * ndotl;
    return vec4<f32>(in.color.rgb * shade, in.color.a);
}

@fragment
fn fs_line(in: MeshVertOut) -> @location(0) vec4<f32> {
    return in.color;
}

// ---------------------------------------------------------------------------
// 3D Live Field Cut Plane (positioned in 3D world space, physical graded lookup)
// ---------------------------------------------------------------------------

struct CutPlaneUniform {
    view_proj: mat4x4<f32>,
    origin: vec4<f32>,  // xyz = bottom-left corner in normalized 3D scene coords
    axis_u: vec4<f32>,  // xyz = U edge vector
    axis_v: vec4<f32>,  // xyz = V edge vector
    width: u32,
    height: u32,
    colormap: u32,
    log_scale: u32,
    max_abs: f32,
    db_floor: f32,
    has_axis_coords: u32,
    opacity: f32,
}

@group(0) @binding(0) var<uniform> cut: CutPlaneUniform;
@group(0) @binding(1) var<storage, read> cut_data: array<f32>;
@group(0) @binding(2) var<storage, read> cut_axis: array<f32>;

struct CutOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_cut(@builtin(vertex_index) vid: u32) -> CutOut {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let uv = uvs[vid];
    let world = cut.origin.xyz + cut.axis_u.xyz * uv.x + cut.axis_v.xyz * uv.y;
    var out: CutOut;
    out.clip_pos = cut.view_proj * vec4<f32>(world, 1.0);
    out.uv = uv;
    return out;
}

fn cut_find_axis(coord: f32, offset: u32, count: u32) -> vec2<f32> {
    if count <= 1u {
        return vec2<f32>(0.0, 0.0);
    }
    let c = clamp(coord, 0.0, 1.0);
    var lo: u32 = 0u;
    var hi: u32 = count - 1u;
    for (var iter: u32 = 0u; iter < 14u; iter = iter + 1u) {
        if hi <= lo + 1u {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if cut_axis[offset + mid] <= c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c0 = cut_axis[offset + lo];
    let c1 = cut_axis[offset + hi];
    let frac = clamp((c - c0) / max(c1 - c0, 1e-12), 0.0, 1.0);
    return vec2<f32>(f32(lo), frac);
}

fn cm_amber(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.094, 0.094, 0.094);
    let c1 = vec3<f32>(0.42, 0.09, 0.22);
    let c2 = vec3<f32>(1.00, 0.671, 0.251);
    let c3 = vec3<f32>(1.00, 0.97, 0.88);
    if t < 0.35 {
        return mix(c0, c1, t / 0.35);
    } else if t < 0.78 {
        return mix(c1, c2, (t - 0.35) / 0.43);
    } else {
        return mix(c2, c3, (t - 0.78) / 0.22);
    }
}

fn cm_diverging(s_in: f32) -> vec3<f32> {
    let s = clamp(s_in, -1.0, 1.0);
    let zero_c = vec3<f32>(0.129, 0.129, 0.129);
    let neg_c  = vec3<f32>(0.18, 0.58, 0.95);
    let pos_c  = vec3<f32>(1.00, 0.671, 0.251);
    if s >= 0.0 {
        return mix(zero_c, pos_c, pow(s, 0.8));
    } else {
        return mix(zero_c, neg_c, pow(-s, 0.8));
    }
}

fn cm_viridis(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.11, 0.09, 0.22);
    let c1 = vec3<f32>(0.13, 0.56, 0.55);
    let c2 = vec3<f32>(0.99, 0.91, 0.15);
    if t < 0.5 {
        return mix(c0, c1, t * 2.0);
    } else {
        return mix(c1, c2, (t - 0.5) * 2.0);
    }
}

@fragment
fn fs_cut(in: CutOut) -> @location(0) vec4<f32> {
    let w = max(cut.width, 1u);
    let h = max(cut.height, 1u);
    var ix0: u32;
    var ix1: u32;
    var fx: f32;
    var iy0: u32;
    var iy1: u32;
    var fy: f32;

    if cut.has_axis_coords != 0u {
        let px = cut_find_axis(in.uv.x, 0u, w);
        let py = cut_find_axis(in.uv.y, w, h);
        ix0 = min(u32(px.x), w - 1u);
        ix1 = min(ix0 + 1u, w - 1u);
        fx = px.y;
        iy0 = min(u32(py.x), h - 1u);
        iy1 = min(iy0 + 1u, h - 1u);
        fy = py.y;
    } else {
        let gx = clamp(in.uv.x, 0.0, 1.0) * f32(w - 1u);
        let gy = clamp(in.uv.y, 0.0, 1.0) * f32(h - 1u);
        ix0 = min(u32(gx), w - 1u);
        ix1 = min(ix0 + 1u, w - 1u);
        fx = fract(gx);
        iy0 = min(u32(gy), h - 1u);
        iy1 = min(iy0 + 1u, h - 1u);
        fy = fract(gy);
    }

    let v00 = cut_data[iy0 * w + ix0];
    let v10 = cut_data[iy0 * w + ix1];
    let v01 = cut_data[iy1 * w + ix0];
    let v11 = cut_data[iy1 * w + ix1];
    let val = mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);

    let scale = max(cut.max_abs, 1e-12);
    var rgb: vec3<f32>;
    if cut.colormap == 1u {
        let mag = abs(val) / scale;
        var norm_mag: f32;
        if cut.log_scale != 0u {
            let db = 20.0 * log(max(mag, 1e-7)) / log(10.0);
            norm_mag = clamp((db - cut.db_floor) / (-cut.db_floor), 0.0, 1.0);
        } else {
            norm_mag = clamp(mag, 0.0, 1.0);
        }
        rgb = cm_diverging(select(-norm_mag, norm_mag, val >= 0.0));
    } else {
        let mag = abs(val) / scale;
        var t: f32;
        if cut.log_scale != 0u {
            let db = 20.0 * log(max(mag, 1e-7)) / log(10.0);
            t = clamp((db - cut.db_floor) / (-cut.db_floor), 0.0, 1.0);
        } else {
            t = pow(clamp(mag, 0.0, 1.0), 0.75);
        }
        if cut.colormap == 0u {
            rgb = cm_amber(t);
        } else {
            rgb = cm_viridis(t);
        }
    }
    return vec4<f32>(rgb, cut.opacity);
}

// ---------------------------------------------------------------------------
// Blit offscreen 3D texture into egui's render pass
// ---------------------------------------------------------------------------

@group(0) @binding(0) var blit_tex: texture_2d<f32>;
@group(0) @binding(1) var blit_samp: sampler;

struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );
    var out: BlitOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(blit_tex, blit_samp, in.uv);
}
