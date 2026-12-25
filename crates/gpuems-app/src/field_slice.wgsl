// Hardware-accelerated 2D FDTD field slice colormap shader (wgpu / WGSL).

struct Uniforms {
    width: u32,
    height: u32,
    colormap: u32,   // 0 = Amber/Inferno, 1 = Diverging (Blue-Charcoal-Amber), 2 = Viridis
    log_scale: u32,  // 0 = linear, 1 = dB log
    max_abs: f32,
    db_floor: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> field_data: array<f32>;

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

fn colormap_amber(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    // Dark charcoal #181818 -> deep crimson -> #ffab40 -> hot white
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
        return mix(zero_c, pos_c, pow(s, 0.75));
    } else {
        return mix(zero_c, neg_c, pow(-s, 0.75));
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
    let x = min(u32(in.uv.x * f32(w)), w - 1u);
    let y = min(u32(in.uv.y * f32(h)), h - 1u);
    let val = field_data[y * w + x];

    let scale = max(u.max_abs, 1e-12);

    var rgb: vec3<f32>;
    if u.colormap == 1u {
        // Signed diverging colormap
        let signed_norm = val / scale;
        rgb = colormap_diverging(signed_norm);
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
