// Hardware-accelerated 2D FDTD field slice colormap shader (wgpu / WGSL).
// Supports exact sub-rect UV clipping for arbitrary zoom levels and physical-coordinate
// binary search for non-uniform graded rectilinear meshes.

struct Uniforms {
    width: u32,
    height: u32,
    colormap: u32,   // 0 = Amber/Inferno, 1 = Diverging (Blue-Charcoal-Amber), 2 = Viridis
    log_scale: u32,  // 0 = linear, 1 = dB log
    max_abs: f32,
    db_floor: f32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_max_x: f32,
    uv_max_y: f32,
    has_axis_coords: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> field_data: array<f32>;
@group(0) @binding(2) var<storage, read> axis_coords: array<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

// Binary search normalized 1D grid coordinates in `axis_coords[offset .. offset + count]`.
// Returns (index_lo, fraction_to_next) for smooth physical-space interpolation.
fn find_axis_pos(coord: f32, offset: u32, count: u32) -> vec2<f32> {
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
        if axis_coords[offset + mid] <= c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c0 = axis_coords[offset + lo];
    let c1 = axis_coords[offset + hi];
    let frac = clamp((c - c0) / max(c1 - c0, 1e-12), 0.0, 1.0);
    return vec2<f32>(f32(lo), frac);
}

fn colormap_amber(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.094, 0.094, 0.094);
    let c1 = vec3<f32>(0.42, 0.09, 0.22);
    let c2 = vec3<f32>(1.00, 0.671, 0.251); // #ffab40
    let c3 = vec3<f32>(1.00, 0.97, 0.88);
    if t < 0.35 {
        return mix(c0, c1, t / 0.35);
    } else if t < 0.78 {
        return mix(c1, c2, (t - 0.35) / 0.43);
    } else {
        return mix(c2, c3, (t - 0.78) / 0.22);
    }
}

fn colormap_diverging(s_in: f32) -> vec3<f32> {
    let s = clamp(s_in, -1.0, 1.0);
    let zero_c = vec3<f32>(0.129, 0.129, 0.129); // #212121
    let neg_c  = vec3<f32>(0.18, 0.58, 0.95);
    let pos_c  = vec3<f32>(1.00, 0.671, 0.251);  // #ffab40
    if s >= 0.0 {
        return mix(zero_c, pos_c, pow(s, 0.8));
    } else {
        return mix(zero_c, neg_c, pow(-s, 0.8));
    }
}

fn colormap_viridis(t_in: f32) -> vec3<f32> {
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
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let w = max(u.width, 1u);
    let h = max(u.height, 1u);

    // Map clipped viewport UV back into physical [0, 1] space of the full quad.
    let phys_u = mix(u.uv_min_x, u.uv_max_x, in.uv.x);
    let phys_v = mix(u.uv_min_y, u.uv_max_y, in.uv.y);

    var ix0: u32;
    var ix1: u32;
    var fx: f32;
    var iy0: u32;
    var iy1: u32;
    var fy: f32;

    if u.has_axis_coords != 0u {
        let px = find_axis_pos(phys_u, 0u, w);
        let py = find_axis_pos(phys_v, w, h);
        ix0 = min(u32(px.x), w - 1u);
        ix1 = min(ix0 + 1u, w - 1u);
        fx = px.y;
        iy0 = min(u32(py.x), h - 1u);
        iy1 = min(iy0 + 1u, h - 1u);
        fy = py.y;
    } else {
        let gx = clamp(phys_u, 0.0, 1.0) * f32(w - 1u);
        let gy = clamp(phys_v, 0.0, 1.0) * f32(h - 1u);
        ix0 = min(u32(gx), w - 1u);
        ix1 = min(ix0 + 1u, w - 1u);
        fx = fract(gx);
        iy0 = min(u32(gy), h - 1u);
        iy1 = min(iy0 + 1u, h - 1u);
        fy = fract(gy);
    }

    let v00 = field_data[iy0 * w + ix0];
    let v10 = field_data[iy0 * w + ix1];
    let v01 = field_data[iy1 * w + ix0];
    let v11 = field_data[iy1 * w + ix1];
    let val = mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);

    let scale = max(u.max_abs, 1e-12);

    var rgb: vec3<f32>;
    if u.colormap == 1u {
        let mag = abs(val) / scale;
        var norm_mag: f32;
        if u.log_scale != 0u {
            let db = 20.0 * log(max(mag, 1e-7)) / log(10.0);
            norm_mag = clamp((db - u.db_floor) / (-u.db_floor), 0.0, 1.0);
        } else {
            norm_mag = clamp(mag, 0.0, 1.0);
        }
        let signed_val = select(-norm_mag, norm_mag, val >= 0.0);
        rgb = colormap_diverging(signed_val);
    } else {
        let mag = abs(val) / scale;
        var t: f32;
        if u.log_scale != 0u {
            let db = 20.0 * log(max(mag, 1e-7)) / log(10.0);
            t = clamp((db - u.db_floor) / (-u.db_floor), 0.0, 1.0);
        } else {
            t = pow(clamp(mag, 0.0, 1.0), 0.75);
        }
        if u.colormap == 0u {
            rgb = colormap_amber(t);
        } else {
            rgb = colormap_viridis(t);
        }
    }

    return vec4<f32>(rgb, 1.0);
}
