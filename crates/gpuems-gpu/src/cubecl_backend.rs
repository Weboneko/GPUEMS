//! Portable high-throughput CubeCL 3D Yee FDTD backend (CUDA, WGPU, HIP).
//!
//! Design invariants:
//! - Every kernel binds <= 8 storage buffers (strict WebGPU/Metal/Vulkan/DX12 compatibility).
//! - Unit-stride X layout padded to 32 floats for 100% warp-coalesced DRAM transactions.
//! - Uniform-magnetic fast path (`update_h_uniform_kernel`) reads zero material tables.
//! - E-field update reads one packed `u32` (4 bytes/cell) + L1-cached LUT + 1D inverse steps.
//! - Slab-only CPML kernels launch strictly over thin boundary slabs; interior stays branchless.
//! - Zero host-device synchronization inside `step_batch`.

use std::time::Instant;

use cubecl::prelude::*;
use cubecl::server::Handle;
use gpuems_core::{BackendChoice, CompiledScene, FieldComponent, FieldQuantity, SlicePlane};

use crate::backend::{
    BackendInfo, FieldSlice2D, PortHistory, ProbeHistory, SolverBackend, StepStats,
};
use crate::error::{SolverError, SolverResult};

// ---------------------------------------------------------------------------
// Portable CubeCL Kernels (#[cube(launch_unchecked)])
// ---------------------------------------------------------------------------

/// Fast-path H update for non-magnetic media (`mu_r == 1, sigma_m == 0`).
/// Binds 7 storage buffers: ex, ey, ez (RO), hx, hy, hz (RW), inv_d_h (RO).
#[cube(launch_unchecked)]
fn update_h_uniform_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    hx: &mut Array<f32>,
    hy: &mut Array<f32>,
    hz: &mut Array<f32>,
    inv_d: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    da: f32,
    db: f32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;

    if i < nx - 1u32 && j < ny - 1u32 && k < nz - 1u32 {
        let plane = nx_pad * ny;
        let g = (k * plane + j * nx_pad + i) as usize;
        let g_y1 = g + nx_pad as usize;
        let g_z1 = g + plane as usize;

        let idx_val = inv_d[i as usize];
        let idy_val = inv_d[(nx + j) as usize];
        let idz_val = inv_d[(nx + ny + k) as usize];

        let ex_c = ex[g];
        let ey_c = ey[g];
        let ez_c = ez[g];

        let dez_dy = (ez[g_y1] - ez_c) * idy_val;
        let dey_dz = (ey[g_z1] - ey_c) * idz_val;
        hx[g] = da * hx[g] - db * (dez_dy - dey_dz);

        let dex_dz = (ex[g_z1] - ex_c) * idz_val;
        let dez_dx = (ez[g + 1usize] - ez_c) * idx_val;
        hy[g] = da * hy[g] - db * (dex_dz - dez_dx);

        let dey_dx = (ey[g + 1usize] - ey_c) * idx_val;
        let dex_dy = (ex[g_y1] - ex_c) * idy_val;
        hz[g] = da * hz[g] - db * (dey_dx - dex_dy);
    }
}

/// General H update supporting per-cell magnetic LUT entries.
/// `h_params` packs `[inv_dx_h_k(nx) | inv_dy_h_k(ny) | inv_dz_h_k(nz) | h_da(lut_len) | h_db(lut_len)]`.
/// Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn update_h_general_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    hx: &mut Array<f32>,
    hy: &mut Array<f32>,
    hz: &mut Array<f32>,
    mat_ids: &Array<u32>,
    h_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    da_off: u32,
    db_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;

    if i < nx - 1u32 && j < ny - 1u32 && k < nz - 1u32 {
        let plane = nx_pad * ny;
        let g = (k * plane + j * nx_pad + i) as usize;
        let g_y1 = g + nx_pad as usize;
        let g_z1 = g + plane as usize;

        let hid = (mat_ids[g] >> 24u32) & 255u32;
        let da = h_params[(da_off + hid) as usize];
        let db = h_params[(db_off + hid) as usize];

        let idx_val = h_params[i as usize];
        let idy_val = h_params[(nx + j) as usize];
        let idz_val = h_params[(nx + ny + k) as usize];

        let ex_c = ex[g];
        let ey_c = ey[g];
        let ez_c = ez[g];

        let dez_dy = (ez[g_y1] - ez_c) * idy_val;
        let dey_dz = (ey[g_z1] - ey_c) * idz_val;
        hx[g] = da * hx[g] - db * (dez_dy - dey_dz);

        let dex_dz = (ex[g_z1] - ex_c) * idz_val;
        let dez_dx = (ez[g + 1usize] - ez_c) * idx_val;
        hy[g] = da * hy[g] - db * (dex_dz - dez_dx);

        let dey_dx = (ey[g + 1usize] - ey_c) * idx_val;
        let dex_dy = (ex[g_y1] - ex_c) * idy_val;
        hz[g] = da * hz[g] - db * (dey_dx - dex_dy);
    }
}

/// 3D Yee E-field update using packed `u32` material IDs + L1-cached LUT.
/// `e_params` packs `[inv_dx_e_k(nx) | inv_dy_e_k(ny) | inv_dz_e_k(nz) | e_ca(lut_len) | e_cb(lut_len)]`.
/// Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn update_e_kernel(
    hx: &Array<f32>,
    hy: &Array<f32>,
    hz: &Array<f32>,
    ex: &mut Array<f32>,
    ey: &mut Array<f32>,
    ez: &mut Array<f32>,
    mat_ids: &Array<u32>,
    e_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    ca_off: u32,
    cb_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;

    if i < nx - 1u32 && j < ny - 1u32 && k < nz - 1u32 {
        let plane = nx_pad * ny;
        let g = (k * plane + j * nx_pad + i) as usize;
        let packed = mat_ids[g];

        let idx_val = e_params[i as usize];
        let idy_val = e_params[(nx + j) as usize];
        let idz_val = e_params[(nx + ny + k) as usize];

        let hx_c = hx[g];
        let hy_c = hy[g];
        let hz_c = hz[g];

        if j >= 1u32 && k >= 1u32 {
            let id = packed & 255u32;
            let ca = e_params[(ca_off + id) as usize];
            let cb = e_params[(cb_off + id) as usize];
            let dhz_dy = (hz_c - hz[g - nx_pad as usize]) * idy_val;
            let dhy_dz = (hy_c - hy[g - plane as usize]) * idz_val;
            ex[g] = ca * ex[g] + cb * (dhz_dy - dhy_dz);
        }

        if i >= 1u32 && k >= 1u32 {
            let id = (packed >> 8u32) & 255u32;
            let ca = e_params[(ca_off + id) as usize];
            let cb = e_params[(cb_off + id) as usize];
            let dhx_dz = (hx_c - hx[g - plane as usize]) * idz_val;
            let dhz_dx = (hz_c - hz[g - 1usize]) * idx_val;
            ey[g] = ca * ey[g] + cb * (dhx_dz - dhz_dx);
        }

        if i >= 1u32 && j >= 1u32 {
            let id = (packed >> 16u32) & 255u32;
            let ca = e_params[(ca_off + id) as usize];
            let cb = e_params[(cb_off + id) as usize];
            let dhy_dx = (hy_c - hy[g - 1usize]) * idx_val;
            let dhx_dy = (hx_c - hx[g - nx_pad as usize]) * idy_val;
            ez[g] = ca * ez[g] + cb * (dhy_dx - dhx_dy);
        }
    }
}

/// Slab-only CPML H-update for a single X face (`is_hi == 0` -> xmin, `1` -> xmax).
/// `face_params` packs `[inv_d_h(n) | b_h(cells) | c_h(cells) | h_db(lut_len)]`.
/// Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_h_x_kernel(
    ey: &Array<f32>,
    ez: &Array<f32>,
    hy: &mut Array<f32>,
    hz: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    db_off: u32,
) {
    let d = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;
    if d < cells && j < ny - 1u32 && k < nz - 1u32 {
        let i = if is_hi == 0u32 { d } else { nx - 2u32 - d };
        let g = (k * nx_pad * ny + j * nx_pad + i) as usize;
        let s = ((k * ny + j) * cells + d) as usize;

        let inv_dx = face_params[i as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let hid = (mat_ids[g] >> 24u32) & 255u32;
        let db = face_params[(db_off + hid) as usize];

        let dez_dx = (ez[g + 1usize] - ez[g]) * inv_dx;
        let dey_dx = (ey[g + 1usize] - ey[g]) * inv_dx;
        let p_hy = b * psi_a[s] + c * dez_dx;
        let p_hz = b * psi_b[s] + c * dey_dx;
        psi_a[s] = p_hy;
        psi_b[s] = p_hz;
        hy[g] += db * p_hy;
        hz[g] -= db * p_hz;
    }
}

/// Slab-only CPML H-update for a single Y face. Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_h_y_kernel(
    ex: &Array<f32>,
    ez: &Array<f32>,
    hx: &mut Array<f32>,
    hz: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    db_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let d = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;
    if i < nx - 1u32 && d < cells && k < nz - 1u32 {
        let j = if is_hi == 0u32 { d } else { ny - 2u32 - d };
        let g = (k * nx_pad * ny + j * nx_pad + i) as usize;
        let s = ((k * cells + d) * nx + i) as usize;

        let inv_dy = face_params[j as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let hid = (mat_ids[g] >> 24u32) & 255u32;
        let db = face_params[(db_off + hid) as usize];

        let dez_dy = (ez[g + nx_pad as usize] - ez[g]) * inv_dy;
        let dex_dy = (ex[g + nx_pad as usize] - ex[g]) * inv_dy;
        let p_hx = b * psi_a[s] + c * dez_dy;
        let p_hz = b * psi_b[s] + c * dex_dy;
        psi_a[s] = p_hx;
        psi_b[s] = p_hz;
        hx[g] -= db * p_hx;
        hz[g] += db * p_hz;
    }
}

/// Slab-only CPML H-update for a single Z face. Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_h_z_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    hx: &mut Array<f32>,
    hy: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    db_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let d = ABSOLUTE_POS_Z;
    if i < nx - 1u32 && j < ny - 1u32 && d < cells {
        let k = if is_hi == 0u32 { d } else { nz - 2u32 - d };
        let plane = nx_pad * ny;
        let g = (k * plane + j * nx_pad + i) as usize;
        let s = ((d * ny + j) * nx + i) as usize;

        let inv_dz = face_params[k as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let hid = (mat_ids[g] >> 24u32) & 255u32;
        let db = face_params[(db_off + hid) as usize];

        let dey_dz = (ey[g + plane as usize] - ey[g]) * inv_dz;
        let dex_dz = (ex[g + plane as usize] - ex[g]) * inv_dz;
        let p_hx = b * psi_a[s] + c * dey_dz;
        let p_hy = b * psi_b[s] + c * dex_dz;
        psi_a[s] = p_hx;
        psi_b[s] = p_hy;
        hx[g] += db * p_hx;
        hy[g] -= db * p_hy;
    }
}

/// Slab-only CPML E-update for a single X face. Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_e_x_kernel(
    hy: &Array<f32>,
    hz: &Array<f32>,
    ey: &mut Array<f32>,
    ez: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    cb_off: u32,
) {
    let d = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;
    if d < cells && j < ny - 1u32 && k < nz - 1u32 {
        let i = if is_hi == 0u32 {
            d + 1u32
        } else {
            nx - 2u32 - d
        };
        let g = (k * nx_pad * ny + j * nx_pad + i) as usize;
        let s = ((k * ny + j) * cells + d) as usize;

        let inv_dx = face_params[i as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let packed = mat_ids[g];

        if k >= 1u32 {
            let dhz_dx = (hz[g] - hz[g - 1usize]) * inv_dx;
            let p_ey = b * psi_a[s] + c * dhz_dx;
            psi_a[s] = p_ey;
            let cb_y = face_params[(cb_off + ((packed >> 8u32) & 255u32)) as usize];
            ey[g] -= cb_y * p_ey;
        }
        if j >= 1u32 {
            let dhy_dx = (hy[g] - hy[g - 1usize]) * inv_dx;
            let p_ez = b * psi_b[s] + c * dhy_dx;
            psi_b[s] = p_ez;
            let cb_z = face_params[(cb_off + ((packed >> 16u32) & 255u32)) as usize];
            ez[g] += cb_z * p_ez;
        }
    }
}

/// Slab-only CPML E-update for a single Y face. Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_e_y_kernel(
    hx: &Array<f32>,
    hz: &Array<f32>,
    ex: &mut Array<f32>,
    ez: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    cb_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let d = ABSOLUTE_POS_Y;
    let k = ABSOLUTE_POS_Z;
    if i < nx - 1u32 && d < cells && k < nz - 1u32 {
        let j = if is_hi == 0u32 {
            d + 1u32
        } else {
            ny - 2u32 - d
        };
        let g = (k * nx_pad * ny + j * nx_pad + i) as usize;
        let s = ((k * cells + d) * nx + i) as usize;

        let inv_dy = face_params[j as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let packed = mat_ids[g];

        if k >= 1u32 {
            let dhz_dy = (hz[g] - hz[g - nx_pad as usize]) * inv_dy;
            let p_ex = b * psi_a[s] + c * dhz_dy;
            psi_a[s] = p_ex;
            let cb_x = face_params[(cb_off + (packed & 255u32)) as usize];
            ex[g] += cb_x * p_ex;
        }
        if i >= 1u32 {
            let dhx_dy = (hx[g] - hx[g - nx_pad as usize]) * inv_dy;
            let p_ez = b * psi_b[s] + c * dhx_dy;
            psi_b[s] = p_ez;
            let cb_z = face_params[(cb_off + ((packed >> 16u32) & 255u32)) as usize];
            ez[g] -= cb_z * p_ez;
        }
    }
}

/// Slab-only CPML E-update for a single Z face. Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn cpml_e_z_kernel(
    hx: &Array<f32>,
    hy: &Array<f32>,
    ex: &mut Array<f32>,
    ey: &mut Array<f32>,
    psi_a: &mut Array<f32>,
    psi_b: &mut Array<f32>,
    mat_ids: &Array<u32>,
    face_params: &Array<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    nx_pad: u32,
    cells: u32,
    is_hi: u32,
    b_off: u32,
    c_off: u32,
    cb_off: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let d = ABSOLUTE_POS_Z;
    if i < nx - 1u32 && j < ny - 1u32 && d < cells {
        let k = if is_hi == 0u32 {
            d + 1u32
        } else {
            nz - 2u32 - d
        };
        let plane = nx_pad * ny;
        let g = (k * plane + j * nx_pad + i) as usize;
        let s = ((d * ny + j) * nx + i) as usize;

        let inv_dz = face_params[k as usize];
        let b = face_params[(b_off + d) as usize];
        let c = face_params[(c_off + d) as usize];
        let packed = mat_ids[g];

        if j >= 1u32 {
            let dhy_dz = (hy[g] - hy[g - plane as usize]) * inv_dz;
            let p_ex = b * psi_a[s] + c * dhy_dz;
            psi_a[s] = p_ex;
            let cb_x = face_params[(cb_off + (packed & 255u32)) as usize];
            ex[g] -= cb_x * p_ex;
        }
        if i >= 1u32 {
            let dhx_dz = (hx[g] - hx[g - plane as usize]) * inv_dz;
            let p_ey = b * psi_b[s] + c * dhx_dz;
            psi_b[s] = p_ey;
            let cb_y = face_params[(cb_off + ((packed >> 8u32) & 255u32)) as usize];
            ey[g] += cb_y * p_ey;
        }
    }
}

/// Sparse electric source injection (only launches over active source cells).
/// `meta`: `comp | (hard << 8)` where `comp`: 0=Ex, 1=Ey, 2=Ez.
/// Binds 6 storage buffers.
#[cube(launch_unchecked)]
fn apply_e_sources_kernel(
    ex: &mut Array<f32>,
    ey: &mut Array<f32>,
    ez: &mut Array<f32>,
    cell_indices: &Array<u32>,
    meta: &Array<u32>,
    weights: &Array<f32>,
    count: u32,
    amp: f32,
) {
    let tid = ABSOLUTE_POS;
    if tid < count as usize {
        let g = cell_indices[tid] as usize;
        let m = meta[tid];
        let comp = m & 255u32;
        let hard = (m >> 8u32) & 1u32;
        let v = amp * weights[tid];

        if comp == 0u32 {
            if hard != 0u32 {
                ex[g] = v;
            } else {
                ex[g] += v;
            }
        } else if comp == 1u32 {
            if hard != 0u32 {
                ey[g] = v;
            } else {
                ey[g] += v;
            }
        } else if comp == 2u32 {
            if hard != 0u32 {
                ez[g] = v;
            } else {
                ez[g] += v;
            }
        }
    }
}

/// Record point probes on-GPU into a batch ring buffer so zero sync happens per step.
/// Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn record_probes_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    hx: &Array<f32>,
    hy: &Array<f32>,
    hz: &Array<f32>,
    probe_meta: &Array<u32>,
    out_buf: &mut Array<f32>,
    num_probes: u32,
    batch_step: u32,
) {
    let p = ABSOLUTE_POS;
    if p < num_probes as usize {
        let cell_idx = probe_meta[p * 2usize] as usize;
        let comp = probe_meta[p * 2usize + 1usize];
        let val = if comp == 0u32 {
            ex[cell_idx]
        } else if comp == 1u32 {
            ey[cell_idx]
        } else if comp == 2u32 {
            ez[cell_idx]
        } else if comp == 3u32 {
            hx[cell_idx]
        } else if comp == 4u32 {
            hy[cell_idx]
        } else {
            hz[cell_idx]
        };
        out_buf[(batch_step * num_probes) as usize + p] = val;
    }
}

/// Extract a 2D preview slice directly on GPU (downloads only W*H floats).
/// `plane_code`: 0=XY, 1=XZ, 2=YZ; `qty_code`: 0..7 matching `FieldQuantity`.
/// Binds 7 storage buffers.
#[cube(launch_unchecked)]
fn extract_slice_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    hx: &Array<f32>,
    hy: &Array<f32>,
    hz: &Array<f32>,
    out_slice: &mut Array<f32>,
    width: u32,
    height: u32,
    ny: u32,
    nx_pad: u32,
    slice_index: u32,
    plane_code: u32,
    qty_code: u32,
) {
    let u = ABSOLUTE_POS_X;
    let v = ABSOLUTE_POS_Y;
    if u < width && v < height {
        let i = if plane_code == 2u32 { slice_index } else { u };
        let j = if plane_code == 0u32 {
            v
        } else if plane_code == 1u32 {
            slice_index
        } else {
            u
        };
        let k = if plane_code == 0u32 { slice_index } else { v };

        let g = (k * nx_pad * ny + j * nx_pad + i) as usize;
        let val = if qty_code == 0u32 {
            ex[g]
        } else if qty_code == 1u32 {
            ey[g]
        } else if qty_code == 2u32 {
            ez[g]
        } else if qty_code == 3u32 {
            let a = ex[g];
            let b = ey[g];
            let c = ez[g];
            f32::sqrt(a * a + b * b + c * c)
        } else if qty_code == 4u32 {
            hx[g]
        } else if qty_code == 5u32 {
            hy[g]
        } else if qty_code == 6u32 {
            hz[g]
        } else {
            let a = hx[g];
            let b = hy[g];
            let c = hz[g];
            f32::sqrt(a * a + b * b + c * c)
        };
        out_slice[(v * width + u) as usize] = val;
    }
}

/// On-GPU E-field energy reduction via grid-stride loop (<= 1024 cubes -> 4 KB readback,
/// never exceeds WGPU's 65535 dispatch limit even on 100M+ cell grids).
/// Binds 4 storage buffers.
#[cube(launch_unchecked)]
fn energy_partial_sum_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    partials: &mut Array<f32>,
    total_len: u32,
    grid_stride: u32,
) {
    let tid = UNIT_POS as usize;
    let mut gid = ABSOLUTE_POS;
    let stride = grid_stride as usize;
    let len = total_len as usize;
    let mut shared = SharedMemory::<f32>::new(256usize);

    let mut acc = 0.0f32;
    while gid < len {
        let a = ex[gid];
        let b = ey[gid];
        let c = ez[gid];
        acc += a * a + b * b + c * c;
        gid += stride;
    }
    shared[tid] = acc;
    sync_cube();

    let mut s = 128usize;
    while s > 0usize {
        if tid < s {
            shared[tid] += shared[tid + s];
        }
        sync_cube();
        s /= 2usize;
    }

    if tid == 0usize {
        partials[CUBE_POS] = shared[0usize];
    }
}

/// Accumulate running complex DFT of `(Ex, Ey, Ez, Hx, Hy, Hz)` on Huygens surface patches on GPU.
/// Binds 8 storage buffers.
#[cube(launch_unchecked)]
fn accumulate_nf2ff_kernel(
    ex: &Array<f32>,
    ey: &Array<f32>,
    ez: &Array<f32>,
    hx: &Array<f32>,
    hy: &Array<f32>,
    hz: &Array<f32>,
    patch_cells: &Array<u32>,
    accum: &mut Array<f32>,
    num_patches: u32,
    ce: f32,
    se: f32,
    ch: f32,
    sh: f32,
) {
    let p = ABSOLUTE_POS;
    if p < num_patches as usize {
        let g = patch_cells[p] as usize;
        let b = p * 12usize;
        let vx = ex[g];
        let vy = ey[g];
        let vz = ez[g];
        let ux = hx[g];
        let uy = hy[g];
        let uz = hz[g];
        accum[b] += vx * ce;
        accum[b + 1usize] += vx * se;
        accum[b + 2usize] += vy * ce;
        accum[b + 3usize] += vy * se;
        accum[b + 4usize] += vz * ce;
        accum[b + 5usize] += vz * se;
        accum[b + 6usize] += ux * ch;
        accum[b + 7usize] += ux * sh;
        accum[b + 8usize] += uy * ch;
        accum[b + 9usize] += uy * sh;
        accum[b + 10usize] += uz * ch;
        accum[b + 11usize] += uz * sh;
    }
}

/// Zero a device `f32` buffer in parallel via grid-stride loop (safe for any grid size on WGPU).
#[cube(launch_unchecked)]
fn zero_f32_kernel(buf: &mut Array<f32>, len: u32, grid_stride: u32) {
    let mut idx = ABSOLUTE_POS;
    let total = len as usize;
    let stride = grid_stride as usize;
    while idx < total {
        buf[idx] = 0.0f32;
        idx += stride;
    }
}

// ---------------------------------------------------------------------------
// Generic CubeCL Backend Struct
// ---------------------------------------------------------------------------

struct GpuCpmlFace {
    cells: usize,
    psi_e_a: Handle,
    psi_e_b: Handle,
    psi_h_a: Handle,
    psi_h_b: Handle,
    slab_len: usize,
    h_params: Handle,
    h_params_len: usize,
    h_b_off: u32,
    h_c_off: u32,
    h_db_off: u32,
    e_params: Handle,
    e_params_len: usize,
    e_b_off: u32,
    e_c_off: u32,
    e_cb_off: u32,
}

/// High-throughput portable CubeCL FDTD backend generic over `R: cubecl::Runtime`.
pub struct CubeClBackend<R: Runtime> {
    kind: BackendChoice,
    device_name: String,
    client: ComputeClient<R>,
    scene: CompiledScene,
    padded_len: usize,

    // 6 SoA f32 field buffers
    ex: Handle,
    ey: Handle,
    ez: Handle,
    hx: Handle,
    hy: Handle,
    hz: Handle,

    // Material & 1D grid tables
    mat_ids: Handle,
    h_params: Handle,
    h_params_len: usize,
    h_da_off: u32,
    h_db_off: u32,
    e_params: Handle,
    e_params_len: usize,
    e_ca_off: u32,
    e_cb_off: u32,

    // Slab-only CPML faces (only allocated when cells > 0)
    cpml_xmin: Option<GpuCpmlFace>,
    cpml_xmax: Option<GpuCpmlFace>,
    cpml_ymin: Option<GpuCpmlFace>,
    cpml_ymax: Option<GpuCpmlFace>,
    cpml_zmin: Option<GpuCpmlFace>,
    cpml_zmax: Option<GpuCpmlFace>,

    // Sparse electric source list
    src_count: usize,
    src_cells: Handle,
    src_meta: Handle,
    src_weights: Handle,

    // On-GPU unified probe + port V/I recorder (downloaded once per batch)
    sample_count: usize,
    port_v_ranges: Vec<(usize, usize)>,
    port_i_ranges: Vec<(usize, usize)>,
    probe_meta: Handle,
    probe_scratch: Handle,
    probe_scratch_cap: usize,

    // Partial sums scratch for energy reduction
    energy_partials: Handle,
    energy_groups: usize,

    // On-GPU Huygens surface DFT accumulators for NF2FF
    nf2ff_patch_count: usize,
    nf2ff_cells: Handle,
    nf2ff_accum: Vec<Handle>,

    step: usize,
    peak_energy: f64,
    probes: Vec<ProbeHistory>,
    ports: Vec<PortHistory>,
}

impl<R: Runtime> CubeClBackend<R> {
    pub fn new(
        kind: BackendChoice,
        device: R::Device,
        device_name: impl Into<String>,
        scene: CompiledScene,
    ) -> SolverResult<Self> {
        let client = R::client(&device);
        let padded_len = scene.grid.padded_len();
        let nx = scene.grid.nx();
        let ny = scene.grid.ny();
        let nz = scene.grid.nz();

        let zeros = vec![0.0f32; padded_len];
        let zero_bytes = bytemuck::cast_slice(&zeros);
        let ex = client.create_from_slice(zero_bytes);
        let ey = client.create_from_slice(zero_bytes);
        let ez = client.create_from_slice(zero_bytes);
        let hx = client.create_from_slice(zero_bytes);
        let hy = client.create_from_slice(zero_bytes);
        let hz = client.create_from_slice(zero_bytes);

        let mat_ids = client.create_from_slice(bytemuck::cast_slice(&scene.mat_ids));

        // Pack h_params: [inv_dx_h_k | inv_dy_h_k | inv_dz_h_k | h_da | h_db]
        let mut h_params_vec =
            Vec::with_capacity(nx + ny + nz + scene.lut.h_da.len() + scene.lut.h_db.len());
        h_params_vec.extend_from_slice(&scene.inv_dx_h_k);
        h_params_vec.extend_from_slice(&scene.inv_dy_h_k);
        h_params_vec.extend_from_slice(&scene.inv_dz_h_k);
        let h_da_off = h_params_vec.len() as u32;
        h_params_vec.extend_from_slice(&scene.lut.h_da);
        let h_db_off = h_params_vec.len() as u32;
        h_params_vec.extend_from_slice(&scene.lut.h_db);
        let h_params_len = h_params_vec.len();
        let h_params = client.create_from_slice(bytemuck::cast_slice(&h_params_vec));

        // Pack e_params: [inv_dx_e_k | inv_dy_e_k | inv_dz_e_k | e_ca | e_cb]
        let mut e_params_vec =
            Vec::with_capacity(nx + ny + nz + scene.lut.e_ca.len() + scene.lut.e_cb.len());
        e_params_vec.extend_from_slice(&scene.inv_dx_e_k);
        e_params_vec.extend_from_slice(&scene.inv_dy_e_k);
        e_params_vec.extend_from_slice(&scene.inv_dz_e_k);
        let e_ca_off = e_params_vec.len() as u32;
        e_params_vec.extend_from_slice(&scene.lut.e_ca);
        let e_cb_off = e_params_vec.len() as u32;
        e_params_vec.extend_from_slice(&scene.lut.e_cb);
        let e_params_len = e_params_vec.len();
        let e_params = client.create_from_slice(bytemuck::cast_slice(&e_params_vec));

        // Build slab-only CPML faces
        let cpml_xmin = build_gpu_cpml_face(
            &client,
            &scene.cpml.xmin,
            ny * nz,
            &scene.inv_dx_h,
            &scene.inv_dx_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );
        let cpml_xmax = build_gpu_cpml_face(
            &client,
            &scene.cpml.xmax,
            ny * nz,
            &scene.inv_dx_h,
            &scene.inv_dx_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );
        let cpml_ymin = build_gpu_cpml_face(
            &client,
            &scene.cpml.ymin,
            nx * nz,
            &scene.inv_dy_h,
            &scene.inv_dy_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );
        let cpml_ymax = build_gpu_cpml_face(
            &client,
            &scene.cpml.ymax,
            nx * nz,
            &scene.inv_dy_h,
            &scene.inv_dy_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );
        let cpml_zmin = build_gpu_cpml_face(
            &client,
            &scene.cpml.zmin,
            nx * ny,
            &scene.inv_dz_h,
            &scene.inv_dz_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );
        let cpml_zmax = build_gpu_cpml_face(
            &client,
            &scene.cpml.zmax,
            nx * ny,
            &scene.inv_dz_h,
            &scene.inv_dz_e,
            &scene.lut.h_db,
            &scene.lut.e_cb,
        );

        // Build sparse electric source arrays
        let mut s_cells = Vec::new();
        let mut s_meta = Vec::new();
        let mut s_weights = Vec::new();
        for s in &scene.sources {
            if let Some(c) = match s.component {
                FieldComponent::Ex => Some(0u32),
                FieldComponent::Ey => Some(1u32),
                FieldComponent::Ez => Some(2u32),
                _ => None,
            } {
                s_cells.push(s.cell_idx);
                s_meta.push(c | ((s.hard as u32) << 8));
                s_weights.push(s.weight);
            }
        }
        let src_count = s_cells.len();
        if s_cells.is_empty() {
            s_cells.push(0);
            s_meta.push(0);
            s_weights.push(0.0);
        }
        let src_cells = client.create_from_slice(bytemuck::cast_slice(&s_cells));
        let src_meta = client.create_from_slice(bytemuck::cast_slice(&s_meta));
        let src_weights = client.create_from_slice(bytemuck::cast_slice(&s_weights));

        // Build unified on-GPU sample table: [probes | port voltage cells | port current edges]
        let mut p_meta = Vec::new();
        for p in &scene.probes {
            p_meta.push(p.cell_idx);
            p_meta.push(comp_to_u32(p.component));
        }
        let mut port_v_ranges = Vec::with_capacity(scene.ports.len());
        let mut port_i_ranges = Vec::with_capacity(scene.ports.len());
        for port in &scene.ports {
            let v_start = p_meta.len() / 2;
            let e_comp = match port.axis {
                gpuems_core::Axis::X => 0u32,
                gpuems_core::Axis::Y => 1u32,
                gpuems_core::Axis::Z => 2u32,
            };
            for &(cell_idx, _) in &port.voltage_cells {
                p_meta.push(cell_idx);
                p_meta.push(e_comp);
            }
            let v_end = p_meta.len() / 2;
            port_v_ranges.push((v_start, v_end));

            let i_start = v_end;
            for &(cell_idx, comp, _) in &port.current_edges {
                p_meta.push(cell_idx);
                p_meta.push(comp_to_u32(comp));
            }
            let i_end = p_meta.len() / 2;
            port_i_ranges.push((i_start, i_end));
        }
        let sample_count = p_meta.len() / 2;
        if p_meta.is_empty() {
            p_meta.extend_from_slice(&[0u32, 0u32]);
        }
        let probe_meta = client.create_from_slice(bytemuck::cast_slice(&p_meta));
        let probe_scratch_cap = sample_count.max(1) * 64;
        let probe_scratch = client.empty(probe_scratch_cap * std::mem::size_of::<f32>());

        let energy_groups = padded_len.div_ceil(256).clamp(1, 1024);
        let energy_partials = client.empty(energy_groups * std::mem::size_of::<f32>());

        let (nf2ff_patch_count, nf2ff_cells, nf2ff_accum) = if let Some(nf) = &scene.nf2ff {
            let cells: Vec<u32> = nf.patches.iter().map(|p| p.cell_idx).collect();
            let count = cells.len();
            let cell_buf = client.create_from_slice(bytemuck::cast_slice(&cells));
            let zeros_nf = vec![0.0f32; count * 12];
            let zbytes = bytemuck::cast_slice(&zeros_nf);
            let accums = nf
                .freqs_hz
                .iter()
                .map(|_| client.create_from_slice(zbytes))
                .collect();
            (count, cell_buf, accums)
        } else {
            let dummy = client.create_from_slice(bytemuck::cast_slice(&[0u32]));
            (0, dummy, Vec::new())
        };

        let probes = scene
            .probes
            .iter()
            .map(|p| ProbeHistory {
                name: p.name.clone(),
                samples: Vec::with_capacity(scene.sim.max_steps.min(4096)),
            })
            .collect();

        let ports = scene
            .ports
            .iter()
            .map(|p| PortHistory {
                id: p.id,
                resistance: p.resistance,
                excite: p.excite,
                voltage: Vec::with_capacity(scene.sim.max_steps.min(4096)),
                current: Vec::with_capacity(scene.sim.max_steps.min(4096)),
            })
            .collect();

        Ok(Self {
            kind,
            device_name: device_name.into(),
            client,
            scene,
            padded_len,
            ex,
            ey,
            ez,
            hx,
            hy,
            hz,
            mat_ids,
            h_params,
            h_params_len,
            h_da_off,
            h_db_off,
            e_params,
            e_params_len,
            e_ca_off,
            e_cb_off,
            cpml_xmin,
            cpml_xmax,
            cpml_ymin,
            cpml_ymax,
            cpml_zmin,
            cpml_zmax,
            src_count,
            src_cells,
            src_meta,
            src_weights,
            sample_count,
            port_v_ranges,
            port_i_ranges,
            probe_meta,
            probe_scratch,
            probe_scratch_cap,
            energy_partials,
            energy_groups,
            nf2ff_patch_count,
            nf2ff_cells,
            nf2ff_accum,
            step: 0,
            peak_energy: 0.0,
            probes,
            ports,
        })
    }

    fn dispatch_step(&mut self, amp: f32, batch_step: usize) {
        let nx = self.scene.grid.nx() as u32;
        let ny = self.scene.grid.ny() as u32;
        let nz = self.scene.grid.nz() as u32;
        let nx_pad = self.scene.grid.nx_padded() as u32;
        let len = self.padded_len;

        // 32x4x2 = 256 threads per cube -> full 32-wide X warp coalescing + 4x2 YZ cache reuse.
        let cube_dim = CubeDim::new_3d(32, 4, 2);
        let cube_count = CubeCount::Static(
            nx.saturating_sub(1).div_ceil(32).max(1),
            ny.saturating_sub(1).div_ceil(4).max(1),
            nz.saturating_sub(1).div_ceil(2).max(1),
        );

        unsafe {
            // 1. Update H (uniform-magnetic zero-LUT fast path vs general path)
            if self.scene.lut.uniform_magnetic {
                update_h_uniform_kernel::launch_unchecked::<R>(
                    &self.client,
                    cube_count.clone(),
                    cube_dim,
                    ArrayArg::from_raw_parts(self.ex.clone(), len),
                    ArrayArg::from_raw_parts(self.ey.clone(), len),
                    ArrayArg::from_raw_parts(self.ez.clone(), len),
                    ArrayArg::from_raw_parts(self.hx.clone(), len),
                    ArrayArg::from_raw_parts(self.hy.clone(), len),
                    ArrayArg::from_raw_parts(self.hz.clone(), len),
                    ArrayArg::from_raw_parts(self.h_params.clone(), self.h_params_len),
                    nx,
                    ny,
                    nz,
                    nx_pad,
                    self.scene.lut.h_da[0],
                    self.scene.lut.h_db[0],
                );
            } else {
                update_h_general_kernel::launch_unchecked::<R>(
                    &self.client,
                    cube_count.clone(),
                    cube_dim,
                    ArrayArg::from_raw_parts(self.ex.clone(), len),
                    ArrayArg::from_raw_parts(self.ey.clone(), len),
                    ArrayArg::from_raw_parts(self.ez.clone(), len),
                    ArrayArg::from_raw_parts(self.hx.clone(), len),
                    ArrayArg::from_raw_parts(self.hy.clone(), len),
                    ArrayArg::from_raw_parts(self.hz.clone(), len),
                    ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                    ArrayArg::from_raw_parts(self.h_params.clone(), self.h_params_len),
                    nx,
                    ny,
                    nz,
                    nx_pad,
                    self.h_da_off,
                    self.h_db_off,
                );
            }

            // 2. Slab-only CPML H updates
            self.dispatch_cpml_h(nx, ny, nz, nx_pad, len);

            // 3. Update E (packed material IDs + L1 LUT)
            update_e_kernel::launch_unchecked::<R>(
                &self.client,
                cube_count,
                cube_dim,
                ArrayArg::from_raw_parts(self.hx.clone(), len),
                ArrayArg::from_raw_parts(self.hy.clone(), len),
                ArrayArg::from_raw_parts(self.hz.clone(), len),
                ArrayArg::from_raw_parts(self.ex.clone(), len),
                ArrayArg::from_raw_parts(self.ey.clone(), len),
                ArrayArg::from_raw_parts(self.ez.clone(), len),
                ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                ArrayArg::from_raw_parts(self.e_params.clone(), self.e_params_len),
                nx,
                ny,
                nz,
                nx_pad,
                self.e_ca_off,
                self.e_cb_off,
            );

            // 4. Slab-only CPML E updates
            self.dispatch_cpml_e(nx, ny, nz, nx_pad, len);

            // 5. Sparse electric sources
            if self.src_count > 0 && amp != 0.0 {
                let s_cnt = self.src_count as u32;
                apply_e_sources_kernel::launch_unchecked::<R>(
                    &self.client,
                    CubeCount::Static(s_cnt.div_ceil(64), 1, 1),
                    CubeDim::new_1d(64),
                    ArrayArg::from_raw_parts(self.ex.clone(), len),
                    ArrayArg::from_raw_parts(self.ey.clone(), len),
                    ArrayArg::from_raw_parts(self.ez.clone(), len),
                    ArrayArg::from_raw_parts(self.src_cells.clone(), self.src_count),
                    ArrayArg::from_raw_parts(self.src_meta.clone(), self.src_count),
                    ArrayArg::from_raw_parts(self.src_weights.clone(), self.src_count),
                    s_cnt,
                    amp,
                );
            }

            // 6. On-GPU unified probe + port V/I recording (zero host sync!)
            let num_samples = self.sample_count;
            if num_samples > 0 {
                record_probes_kernel::launch_unchecked::<R>(
                    &self.client,
                    CubeCount::Static((num_samples as u32).div_ceil(64), 1, 1),
                    CubeDim::new_1d(64),
                    ArrayArg::from_raw_parts(self.ex.clone(), len),
                    ArrayArg::from_raw_parts(self.ey.clone(), len),
                    ArrayArg::from_raw_parts(self.ez.clone(), len),
                    ArrayArg::from_raw_parts(self.hx.clone(), len),
                    ArrayArg::from_raw_parts(self.hy.clone(), len),
                    ArrayArg::from_raw_parts(self.hz.clone(), len),
                    ArrayArg::from_raw_parts(self.probe_meta.clone(), num_samples * 2),
                    ArrayArg::from_raw_parts(self.probe_scratch.clone(), self.probe_scratch_cap),
                    num_samples as u32,
                    batch_step as u32,
                );
            }

            // 7. On-GPU Huygens surface running DFT for NF2FF (if enabled)
            if self.nf2ff_patch_count > 0
                && let Some(nf) = &self.scene.nf2ff
            {
                let dt = self.scene.dt;
                let t_e = self.step as f64 * dt;
                let t_h = (self.step as f64 - 0.5) * dt;
                let np = self.nf2ff_patch_count as u32;
                let groups = np.div_ceil(256).max(1);
                for (fi, &freq) in nf.freqs_hz.iter().enumerate() {
                    let w = 2.0 * std::f64::consts::PI * freq;
                    let ce = (w * t_e).cos() as f32;
                    let se = -(w * t_e).sin() as f32;
                    let ch = (w * t_h).cos() as f32;
                    let sh = -(w * t_h).sin() as f32;
                    accumulate_nf2ff_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(groups, 1, 1),
                        CubeDim::new_1d(256),
                        ArrayArg::from_raw_parts(self.ex.clone(), len),
                        ArrayArg::from_raw_parts(self.ey.clone(), len),
                        ArrayArg::from_raw_parts(self.ez.clone(), len),
                        ArrayArg::from_raw_parts(self.hx.clone(), len),
                        ArrayArg::from_raw_parts(self.hy.clone(), len),
                        ArrayArg::from_raw_parts(self.hz.clone(), len),
                        ArrayArg::from_raw_parts(self.nf2ff_cells.clone(), self.nf2ff_patch_count),
                        ArrayArg::from_raw_parts(
                            self.nf2ff_accum[fi].clone(),
                            self.nf2ff_patch_count * 12,
                        ),
                        np,
                        ce,
                        se,
                        ch,
                        sh,
                    );
                }
            }
        }
    }

    unsafe fn dispatch_cpml_h(&self, nx: u32, ny: u32, nz: u32, nx_pad: u32, len: usize) {
        for (face_opt, is_hi) in [(&self.cpml_xmin, 0u32), (&self.cpml_xmax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_h_x_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            c.div_ceil(8),
                            (ny - 1).div_ceil(8),
                            (nz - 1).div_ceil(4),
                        ),
                        CubeDim::new_3d(8, 8, 4),
                        ArrayArg::from_raw_parts(self.ey.clone(), len),
                        ArrayArg::from_raw_parts(self.ez.clone(), len),
                        ArrayArg::from_raw_parts(self.hy.clone(), len),
                        ArrayArg::from_raw_parts(self.hz.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_h_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_h_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.h_params.clone(), f.h_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.h_b_off,
                        f.h_c_off,
                        f.h_db_off,
                    )
                };
            }
        }
        for (face_opt, is_hi) in [(&self.cpml_ymin, 0u32), (&self.cpml_ymax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_h_y_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            (nx - 1).div_ceil(32),
                            c.div_ceil(4),
                            (nz - 1).div_ceil(2),
                        ),
                        CubeDim::new_3d(32, 4, 2),
                        ArrayArg::from_raw_parts(self.ex.clone(), len),
                        ArrayArg::from_raw_parts(self.ez.clone(), len),
                        ArrayArg::from_raw_parts(self.hx.clone(), len),
                        ArrayArg::from_raw_parts(self.hz.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_h_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_h_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.h_params.clone(), f.h_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.h_b_off,
                        f.h_c_off,
                        f.h_db_off,
                    )
                };
            }
        }
        for (face_opt, is_hi) in [(&self.cpml_zmin, 0u32), (&self.cpml_zmax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_h_z_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            (nx - 1).div_ceil(32),
                            (ny - 1).div_ceil(4),
                            c.div_ceil(2),
                        ),
                        CubeDim::new_3d(32, 4, 2),
                        ArrayArg::from_raw_parts(self.ex.clone(), len),
                        ArrayArg::from_raw_parts(self.ey.clone(), len),
                        ArrayArg::from_raw_parts(self.hx.clone(), len),
                        ArrayArg::from_raw_parts(self.hy.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_h_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_h_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.h_params.clone(), f.h_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.h_b_off,
                        f.h_c_off,
                        f.h_db_off,
                    )
                };
            }
        }
    }

    unsafe fn dispatch_cpml_e(&self, nx: u32, ny: u32, nz: u32, nx_pad: u32, len: usize) {
        for (face_opt, is_hi) in [(&self.cpml_xmin, 0u32), (&self.cpml_xmax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_e_x_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            c.div_ceil(8),
                            (ny - 1).div_ceil(8),
                            (nz - 1).div_ceil(4),
                        ),
                        CubeDim::new_3d(8, 8, 4),
                        ArrayArg::from_raw_parts(self.hy.clone(), len),
                        ArrayArg::from_raw_parts(self.hz.clone(), len),
                        ArrayArg::from_raw_parts(self.ey.clone(), len),
                        ArrayArg::from_raw_parts(self.ez.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_e_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_e_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.e_params.clone(), f.e_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.e_b_off,
                        f.e_c_off,
                        f.e_cb_off,
                    )
                };
            }
        }
        for (face_opt, is_hi) in [(&self.cpml_ymin, 0u32), (&self.cpml_ymax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_e_y_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            (nx - 1).div_ceil(32),
                            c.div_ceil(4),
                            (nz - 1).div_ceil(2),
                        ),
                        CubeDim::new_3d(32, 4, 2),
                        ArrayArg::from_raw_parts(self.hx.clone(), len),
                        ArrayArg::from_raw_parts(self.hz.clone(), len),
                        ArrayArg::from_raw_parts(self.ex.clone(), len),
                        ArrayArg::from_raw_parts(self.ez.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_e_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_e_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.e_params.clone(), f.e_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.e_b_off,
                        f.e_c_off,
                        f.e_cb_off,
                    )
                };
            }
        }
        for (face_opt, is_hi) in [(&self.cpml_zmin, 0u32), (&self.cpml_zmax, 1u32)] {
            if let Some(f) = face_opt {
                let c = f.cells as u32;
                unsafe {
                    cpml_e_z_kernel::launch_unchecked::<R>(
                        &self.client,
                        CubeCount::Static(
                            (nx - 1).div_ceil(32),
                            (ny - 1).div_ceil(4),
                            c.div_ceil(2),
                        ),
                        CubeDim::new_3d(32, 4, 2),
                        ArrayArg::from_raw_parts(self.hx.clone(), len),
                        ArrayArg::from_raw_parts(self.hy.clone(), len),
                        ArrayArg::from_raw_parts(self.ex.clone(), len),
                        ArrayArg::from_raw_parts(self.ey.clone(), len),
                        ArrayArg::from_raw_parts(f.psi_e_a.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(f.psi_e_b.clone(), f.slab_len),
                        ArrayArg::from_raw_parts(self.mat_ids.clone(), len),
                        ArrayArg::from_raw_parts(f.e_params.clone(), f.e_params_len),
                        nx,
                        ny,
                        nz,
                        nx_pad,
                        c,
                        is_hi,
                        f.e_b_off,
                        f.e_c_off,
                        f.e_cb_off,
                    )
                };
            }
        }
    }

    fn compute_energy_gpu(&self) -> SolverResult<f64> {
        let grid_stride = (self.energy_groups * 256) as u32;
        unsafe {
            energy_partial_sum_kernel::launch_unchecked::<R>(
                &self.client,
                CubeCount::Static(self.energy_groups as u32, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(self.ex.clone(), self.padded_len),
                ArrayArg::from_raw_parts(self.ey.clone(), self.padded_len),
                ArrayArg::from_raw_parts(self.ez.clone(), self.padded_len),
                ArrayArg::from_raw_parts(self.energy_partials.clone(), self.energy_groups),
                self.padded_len as u32,
                grid_stride,
            );
        }
        let bytes = self
            .client
            .read_one(self.energy_partials.clone())
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
        let partials: &[f32] = bytemuck::cast_slice(&bytes);
        let sum: f64 = partials.iter().map(|&v| v as f64).sum();
        Ok(0.5 * sum)
    }

    fn zero_buffer(&self, handle: &Handle, len: usize) {
        if len == 0 {
            return;
        }
        let groups = len.div_ceil(256).clamp(1, 4096) as u32;
        let grid_stride = groups * 256;
        unsafe {
            zero_f32_kernel::launch_unchecked::<R>(
                &self.client,
                CubeCount::Static(groups, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(handle.clone(), len),
                len as u32,
                grid_stride,
            );
        }
    }
}

impl<R: Runtime> SolverBackend for CubeClBackend<R> {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            kind: self.kind,
            device_name: self.device_name.clone(),
        }
    }

    fn step_batch(&mut self, steps: usize) -> SolverResult<StepStats> {
        let num_samples = self.sample_count;
        if num_samples > 0 && steps * num_samples > self.probe_scratch_cap {
            self.probe_scratch_cap = steps * num_samples;
            self.probe_scratch = self
                .client
                .empty(self.probe_scratch_cap * std::mem::size_of::<f32>());
        }

        let t0 = Instant::now();
        let dt = self.scene.dt;
        for b_step in 0..steps {
            let t = self.step as f64 * dt;
            let amp = self.scene.excitation.evaluate(t, self.step);
            self.dispatch_step(amp, b_step);
            self.step += 1;
        }

        // Single GPU->CPU sync at the end of the entire batch via energy reduction!
        let energy = self.compute_energy_gpu()?;
        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        let mcells_per_sec =
            (self.scene.grid.cell_count() as f64 * steps as f64) / (elapsed * 1.0e6);

        // Drain unified probe + port V/I ring buffer from GPU once per batch.
        if num_samples > 0 && steps > 0 {
            let bytes = self
                .client
                .read_one(self.probe_scratch.clone())
                .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
            let all: &[f32] = bytemuck::cast_slice(&bytes);
            for b_step in 0..steps {
                let base = b_step * num_samples;
                for (p, hist) in self.probes.iter_mut().enumerate() {
                    hist.samples.push(all[base + p]);
                }
                for (pi, (port_spec, port_hist)) in self
                    .scene
                    .ports
                    .iter()
                    .zip(self.ports.iter_mut())
                    .enumerate()
                {
                    let (vs, ve) = self.port_v_ranges[pi];
                    let mut v_sum = 0.0f32;
                    for (local_idx, &(_, dl)) in port_spec.voltage_cells.iter().enumerate() {
                        if vs + local_idx < ve {
                            v_sum -= all[base + vs + local_idx] * dl;
                        }
                    }
                    let (is, ie) = self.port_i_ranges[pi];
                    let mut i_sum = 0.0f32;
                    for (local_idx, &(_, _, dl)) in port_spec.current_edges.iter().enumerate() {
                        if is + local_idx < ie {
                            i_sum += all[base + is + local_idx] * dl;
                        }
                    }
                    port_hist.voltage.push(v_sum);
                    port_hist.current.push(i_sum);
                }
            }
        }

        if energy > self.peak_energy {
            self.peak_energy = energy;
        }
        let energy_db = if self.peak_energy > 1e-30 && energy > 1e-30 {
            (10.0 * (energy / self.peak_energy).log10()) as f32
        } else {
            -120.0
        };
        let converged = self.step >= self.scene.sim.max_steps
            || (self.step > 150
                && self.peak_energy > 0.0
                && energy_db <= self.scene.sim.end_energy_db);

        Ok(StepStats {
            step: self.step,
            sim_time_s: self.step as f64 * dt,
            energy,
            energy_db,
            mcells_per_sec,
            converged,
        })
    }

    fn read_slice(
        &self,
        plane: SlicePlane,
        index: usize,
        quantity: FieldQuantity,
    ) -> SolverResult<FieldSlice2D> {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let (width, height, max_idx, plane_code) = match plane {
            SlicePlane::Xy => (nx, ny, nz - 1, 0u32),
            SlicePlane::Xz => (nx, nz, ny - 1, 1u32),
            SlicePlane::Yz => (ny, nz, nx - 1, 2u32),
        };
        if index > max_idx {
            return Err(SolverError::InvalidSliceIndex {
                plane,
                index,
                max: max_idx,
            });
        }

        let out_len = width * height;
        let out_handle = self.client.empty(out_len * std::mem::size_of::<f32>());
        let qty_code = qty_to_u32(quantity);
        let len = self.padded_len;

        unsafe {
            extract_slice_kernel::launch_unchecked::<R>(
                &self.client,
                CubeCount::Static((width as u32).div_ceil(16), (height as u32).div_ceil(16), 1),
                CubeDim::new_2d(16, 16),
                ArrayArg::from_raw_parts(self.ex.clone(), len),
                ArrayArg::from_raw_parts(self.ey.clone(), len),
                ArrayArg::from_raw_parts(self.ez.clone(), len),
                ArrayArg::from_raw_parts(self.hx.clone(), len),
                ArrayArg::from_raw_parts(self.hy.clone(), len),
                ArrayArg::from_raw_parts(self.hz.clone(), len),
                ArrayArg::from_raw_parts(out_handle.clone(), out_len),
                width as u32,
                height as u32,
                ny as u32,
                self.scene.grid.nx_padded() as u32,
                index as u32,
                plane_code,
                qty_code,
            );
        }

        let bytes = self
            .client
            .read_one(out_handle)
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
        let values: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &v in &values {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }

        Ok(FieldSlice2D {
            plane,
            index,
            quantity,
            width,
            height,
            values,
            min_val,
            max_val,
        })
    }

    fn read_full_e_field(&self) -> SolverResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let nx_pad = self.scene.grid.nx_padded();

        let ex_b = self
            .client
            .read_one(self.ex.clone())
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
        let ey_b = self
            .client
            .read_one(self.ey.clone())
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
        let ez_b = self
            .client
            .read_one(self.ez.clone())
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;

        let ex_p: &[f32] = bytemuck::cast_slice(&ex_b);
        let ey_p: &[f32] = bytemuck::cast_slice(&ey_b);
        let ez_p: &[f32] = bytemuck::cast_slice(&ez_b);

        let n = nx * ny * nz;
        let mut ex = Vec::with_capacity(n);
        let mut ey = Vec::with_capacity(n);
        let mut ez = Vec::with_capacity(n);
        for k in 0..nz {
            for j in 0..ny {
                let base = (k * ny + j) * nx_pad;
                ex.extend_from_slice(&ex_p[base..base + nx]);
                ey.extend_from_slice(&ey_p[base..base + nx]);
                ez.extend_from_slice(&ez_p[base..base + nx]);
            }
        }
        Ok((ex, ey, ez))
    }

    fn compute_farfield(
        &self,
        freq_idx: usize,
    ) -> SolverResult<Option<crate::nf2ff::FarFieldPattern>> {
        let Some(nf) = &self.scene.nf2ff else {
            return Ok(None);
        };
        let Some(handle) = self.nf2ff_accum.get(freq_idx) else {
            return Ok(None);
        };
        let bytes = self
            .client
            .read_one(handle.clone())
            .map_err(|e| SolverError::Gpu(format!("{e:?}")))?;
        let dft: &[f32] = bytemuck::cast_slice(&bytes);
        Ok(crate::nf2ff::compute_farfield(nf, freq_idx, dft, 37, 72))
    }

    fn probe_histories(&self) -> &[ProbeHistory] {
        &self.probes
    }

    fn port_histories(&self) -> &[PortHistory] {
        &self.ports
    }

    fn current_step(&self) -> usize {
        self.step
    }

    fn dt(&self) -> f64 {
        self.scene.dt
    }

    fn reset(&mut self) -> SolverResult<()> {
        let len = self.padded_len;
        self.zero_buffer(&self.ex, len);
        self.zero_buffer(&self.ey, len);
        self.zero_buffer(&self.ez, len);
        self.zero_buffer(&self.hx, len);
        self.zero_buffer(&self.hy, len);
        self.zero_buffer(&self.hz, len);

        for face in [
            &self.cpml_xmin,
            &self.cpml_xmax,
            &self.cpml_ymin,
            &self.cpml_ymax,
            &self.cpml_zmin,
            &self.cpml_zmax,
        ]
        .into_iter()
        .flatten()
        {
            self.zero_buffer(&face.psi_e_a, face.slab_len);
            self.zero_buffer(&face.psi_e_b, face.slab_len);
            self.zero_buffer(&face.psi_h_a, face.slab_len);
            self.zero_buffer(&face.psi_h_b, face.slab_len);
        }

        self.step = 0;
        self.peak_energy = 0.0;
        for p in &mut self.probes {
            p.samples.clear();
        }
        for p in &mut self.ports {
            p.voltage.clear();
            p.current.clear();
        }
        for acc in &self.nf2ff_accum {
            self.zero_buffer(acc, self.nf2ff_patch_count * 12);
        }
        Ok(())
    }
}

fn build_gpu_cpml_face<R: Runtime>(
    client: &ComputeClient<R>,
    face: &gpuems_core::CpmlFace,
    cross_area: usize,
    inv_d_h: &[f32],
    inv_d_e: &[f32],
    h_db: &[f32],
    e_cb: &[f32],
) -> Option<GpuCpmlFace> {
    if face.cells == 0 {
        return None;
    }
    let slab_len = face.cells * cross_area;
    let zeros = vec![0.0f32; slab_len];
    let zbytes = bytemuck::cast_slice(&zeros);

    let mut hp = Vec::with_capacity(inv_d_h.len() + face.cells * 2 + h_db.len());
    hp.extend_from_slice(inv_d_h);
    let h_b_off = hp.len() as u32;
    hp.extend_from_slice(&face.b_h);
    let h_c_off = hp.len() as u32;
    hp.extend_from_slice(&face.c_h);
    let h_db_off = hp.len() as u32;
    hp.extend_from_slice(h_db);

    let mut ep = Vec::with_capacity(inv_d_e.len() + face.cells * 2 + e_cb.len());
    ep.extend_from_slice(inv_d_e);
    let e_b_off = ep.len() as u32;
    ep.extend_from_slice(&face.b_e);
    let e_c_off = ep.len() as u32;
    ep.extend_from_slice(&face.c_e);
    let e_cb_off = ep.len() as u32;
    ep.extend_from_slice(e_cb);

    Some(GpuCpmlFace {
        cells: face.cells,
        psi_e_a: client.create_from_slice(zbytes),
        psi_e_b: client.create_from_slice(zbytes),
        psi_h_a: client.create_from_slice(zbytes),
        psi_h_b: client.create_from_slice(zbytes),
        slab_len,
        h_params_len: hp.len(),
        h_params: client.create_from_slice(bytemuck::cast_slice(&hp)),
        h_b_off,
        h_c_off,
        h_db_off,
        e_params_len: ep.len(),
        e_params: client.create_from_slice(bytemuck::cast_slice(&ep)),
        e_b_off,
        e_c_off,
        e_cb_off,
    })
}

fn comp_to_u32(c: FieldComponent) -> u32 {
    match c {
        FieldComponent::Ex => 0,
        FieldComponent::Ey => 1,
        FieldComponent::Ez => 2,
        FieldComponent::Hx => 3,
        FieldComponent::Hy => 4,
        FieldComponent::Hz => 5,
    }
}

fn qty_to_u32(q: FieldQuantity) -> u32 {
    match q {
        FieldQuantity::Ex => 0,
        FieldQuantity::Ey => 1,
        FieldQuantity::Ez => 2,
        FieldQuantity::EMag => 3,
        FieldQuantity::Hx => 4,
        FieldQuantity::Hy => 5,
        FieldQuantity::Hz => 6,
        FieldQuantity::HMag => 7,
    }
}
