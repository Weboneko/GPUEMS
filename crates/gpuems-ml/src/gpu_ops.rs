//! Portable CubeCL GPU compute kernels for `gpuems-ml` (CUDA primary, WGPU & ROCm/HIP portable).
//!
//! Accelerates the heavy tensor primitives (`Linear` forward/backward + `Conv2d` im2col/GEMM/col2im)
//! directly on GPU using 16x16 shared-memory tiled SGEMM and race-free gather `im2col`/`col2im`,
//! keeping intermediate `col`/`dcol` matrices resident in VRAM.

use std::sync::atomic::{AtomicU8, Ordering};

use gpuems_core::BackendChoice;

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
use std::sync::{Mutex, OnceLock};

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
use cubecl::prelude::*;

/// Return type for GPU backward passes: `(dx, optional (dw, db))`.
pub type BackwardResult = (Vec<f32>, Option<(Vec<f32>, Vec<f32>)>);

/// Active compute backend code: 0 = CPU, 1 = CUDA, 2 = WGPU, 3 = ROCm/HIP.
static ACTIVE_BACKEND: AtomicU8 = AtomicU8::new(0);

/// Set the process-wide neural compute backend (`Cpu`, `Cuda`, `Wgpu`, `Rocm`).
/// Returns the resolved active backend (falling back to `Cpu` if the requested feature/GPU is unavailable).
pub fn set_ml_backend(choice: BackendChoice) -> BackendChoice {
    match choice {
        BackendChoice::Cpu => {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            BackendChoice::Cpu
        }
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => {
            if ensure_cuda_client().is_some() {
                ACTIVE_BACKEND.store(1, Ordering::Relaxed);
                BackendChoice::Cuda
            } else {
                ACTIVE_BACKEND.store(0, Ordering::Relaxed);
                BackendChoice::Cpu
            }
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda => {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            BackendChoice::Cpu
        }
        #[cfg(feature = "wgpu")]
        BackendChoice::Wgpu => {
            if ensure_wgpu_client().is_some() {
                ACTIVE_BACKEND.store(2, Ordering::Relaxed);
                BackendChoice::Wgpu
            } else {
                ACTIVE_BACKEND.store(0, Ordering::Relaxed);
                BackendChoice::Cpu
            }
        }
        #[cfg(not(feature = "wgpu"))]
        BackendChoice::Wgpu => {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            BackendChoice::Cpu
        }
        #[cfg(feature = "hip")]
        BackendChoice::Rocm => {
            if ensure_hip_client().is_some() {
                ACTIVE_BACKEND.store(3, Ordering::Relaxed);
                BackendChoice::Rocm
            } else {
                ACTIVE_BACKEND.store(0, Ordering::Relaxed);
                BackendChoice::Cpu
            }
        }
        #[cfg(not(feature = "hip"))]
        BackendChoice::Rocm => {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            BackendChoice::Cpu
        }
    }
}

pub fn active_ml_backend() -> BackendChoice {
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        1 => BackendChoice::Cuda,
        2 => BackendChoice::Wgpu,
        3 => BackendChoice::Rocm,
        _ => BackendChoice::Cpu,
    }
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
pub fn gpu_enabled() -> bool {
    ACTIVE_BACKEND.load(Ordering::Relaxed) != 0
}

#[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "hip")))]
pub fn gpu_enabled() -> bool {
    false
}

// ================================================================================================
// Portable CubeCL Kernels (CUDA / WGPU / HIP)
// ================================================================================================

/// 16x16 shared-memory tiled SGEMM: `C[M, N] = op(A) @ op(B) + optional_bias`
/// - `trans_a == 0`: `A` is `[M, K]`, `op(A)[r, k] = A[r * K + k]`
/// - `trans_a == 1`: `A` is `[K, M]`, `op(A)[r, k] = A[k * M + r]`
/// - `trans_b == 0`: `B` is `[K, N]`, `op(B)[k, c] = B[k * N + c]`
/// - `trans_b == 1`: `B` is `[N, K]`, `op(B)[k, c] = B[c * K + k]`
/// - `bias_mode`: `0` = none, `1` = add `bias[row]` (`bias[M]`), `2` = add `bias[col]` (`bias[N]`).
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
fn gemm_tiled_kernel(
    a: &Array<f32>,
    b: &Array<f32>,
    bias: &Array<f32>,
    c: &mut Array<f32>,
    m: u32,
    n: u32,
    k: u32,
    trans_a: u32,
    trans_b: u32,
    bias_mode: u32,
) {
    let mut tile_a = SharedMemory::<f32>::new(256usize);
    let mut tile_b = SharedMemory::<f32>::new(256usize);

    let tx = UNIT_POS_X as usize; // col within 16x16 tile
    let ty = UNIT_POS_Y as usize; // row within 16x16 tile
    let col = (CUBE_POS_X * 16u32 + UNIT_POS_X) as usize;
    let row = (CUBE_POS_Y * 16u32 + UNIT_POS_Y) as usize;

    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let mut acc = 0.0f32;
    let num_tiles = (k + 15u32) / 16u32;

    for t in 0u32..num_tiles {
        let tk = (t * 16u32) as usize;

        // Load A tile [ty, tx] = op(A)[row, tk + tx]
        let a_col = tk + tx;
        let mut a_val = 0.0f32;
        if row < m_u && a_col < k_u {
            if trans_a == 0u32 {
                a_val = a[row * k_u + a_col];
            } else {
                a_val = a[a_col * m_u + row];
            }
        }
        tile_a[ty * 16usize + tx] = a_val;

        // Load B tile [ty, tx] = op(B)[tk + ty, col]
        let b_row = tk + ty;
        let mut b_val = 0.0f32;
        if b_row < k_u && col < n_u {
            if trans_b == 0u32 {
                b_val = b[b_row * n_u + col];
            } else {
                b_val = b[col * k_u + b_row];
            }
        }
        tile_b[ty * 16usize + tx] = b_val;

        sync_cube();

        #[unroll]
        for kk in 0usize..16usize {
            acc += tile_a[ty * 16usize + kk] * tile_b[kk * 16usize + tx];
        }

        sync_cube();
    }

    if row < m_u && col < n_u {
        let mut b_add = 0.0f32;
        if bias_mode == 1u32 {
            b_add = bias[row];
        } else if bias_mode == 2u32 {
            b_add = bias[col];
        }
        c[row * n_u + col] = acc + b_add;
    }
}

/// On-GPU batched `im2col`: transforms `x: [B, C_in, H, W]` -> `col: [C_in*K*K, B*H_out*W_out]`.
/// (Column-oriented spatial matrix so `W[C_out, C_in*K*K] @ col[C_in*K*K, B*HW_out] = Y_flat[C_out, B*HW_out]`!)
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[cube(launch_unchecked)]
fn im2col_nchw_kernel(
    x: &Array<f32>,
    col: &mut Array<f32>,
    batch: u32,
    c_in: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kernel: u32,
    stride: u32,
    pad: u32,
) {
    let total_cols = batch * h_out * w_out;
    let col_rows = c_in * kernel * kernel;
    let pos = ABSOLUTE_POS_X; // in [0, total_cols)
    let r = ABSOLUTE_POS_Y; // in [0, col_rows)

    if pos < total_cols && r < col_rows {
        let hw_out = h_out * w_out;
        let bi = pos / hw_out;
        let rem_pos = pos - bi * hw_out;
        let oy = rem_pos / w_out;
        let ox = rem_pos - oy * w_out;

        let kk = kernel * kernel;
        let ci = r / kk;
        let rem_k = r - ci * kk;
        let ky = rem_k / kernel;
        let kx = rem_k - ky * kernel;

        let iy = (oy * stride + ky) as i32 - pad as i32;
        let ix = (ox * stride + kx) as i32 - pad as i32;

        let mut val = 0.0f32;
        if iy >= 0i32 && iy < h as i32 && ix >= 0i32 && ix < w as i32 {
            let x_idx = ((bi * c_in + ci) * h + iy as u32) * w + ix as u32;
            val = x[x_idx as usize];
        }

        let out_idx = (r as usize) * (total_cols as usize) + (pos as usize);
        col[out_idx] = val;
    }
}

/// Race-free gather-based on-GPU `col2im`: converts `dcol: [C_in*K*K, B*H_out*W_out]` -> `dx: [B, C_in, H, W]`.
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::manual_is_multiple_of)]
#[cube(launch_unchecked)]
fn col2im_nchw_kernel(
    dcol: &Array<f32>,
    dx: &mut Array<f32>,
    batch: u32,
    c_in: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kernel: u32,
    stride: u32,
    pad: u32,
) {
    let total_in = batch * c_in * h * w;
    let idx = ABSOLUTE_POS;
    if idx < total_in as usize {
        let u = idx as u32;
        let hw = h * w;
        let bc = u / hw;
        let rem_hw = u - bc * hw;
        let iy = rem_hw / w;
        let ix = rem_hw - iy * w;
        let bi = bc / c_in;
        let ci = bc - bi * c_in;

        let total_cols = batch * h_out * w_out;
        let hw_out = h_out * w_out;
        let kk = kernel * kernel;
        let mut sum = 0.0f32;

        for ky in 0u32..kernel {
            let num_y = iy + pad;
            if num_y >= ky {
                let diff_y = num_y - ky;
                if diff_y % stride == 0u32 {
                    let oy = diff_y / stride;
                    if oy < h_out {
                        for kx in 0u32..kernel {
                            let num_x = ix + pad;
                            if num_x >= kx {
                                let diff_x = num_x - kx;
                                if diff_x % stride == 0u32 {
                                    let ox = diff_x / stride;
                                    if ox < w_out {
                                        let r = ci * kk + ky * kernel + kx;
                                        let pos = bi * hw_out + oy * w_out + ox;
                                        sum += dcol
                                            [(r as usize) * (total_cols as usize) + (pos as usize)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        dx[idx] = sum;
    }
}

/// Pack/unpack `[C_out, B * HW_out]` <-> `[B, C_out, HW_out]` directly on GPU (`dir=0`: flat->nchw, `dir=1`: nchw->flat).
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[cube(launch_unchecked)]
fn transpose_conv_layout_kernel(
    src: &Array<f32>,
    dst: &mut Array<f32>,
    batch: u32,
    c_out: u32,
    hw_out: u32,
    dir: u32,
) {
    let total = batch * c_out * hw_out;
    let idx = ABSOLUTE_POS;
    if idx < total as usize {
        let u = idx as u32;
        let c_hw = c_out * hw_out;
        let bi = u / c_hw;
        let rem = u - bi * c_hw;
        let co = rem / hw_out;
        let pos = rem - co * hw_out;

        let flat_idx = (co * (batch * hw_out) + bi * hw_out + pos) as usize;
        if dir == 0u32 {
            // flat [C_out, B*HW] -> NCHW [B, C_out, HW]
            dst[idx] = src[flat_idx];
        } else {
            // NCHW [B, C_out, HW] -> flat [C_out, B*HW]
            dst[flat_idx] = src[idx];
        }
    }
}

/// Reduce `dy_flat: [C_out, B * HW_out]` across columns -> `db: [C_out]`.
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[cube(launch_unchecked)]
fn sum_rows_kernel(src: &Array<f32>, dst: &mut Array<f32>, rows: u32, cols: u32) {
    let r = ABSOLUTE_POS;
    if r < rows as usize {
        let off = r * (cols as usize);
        let mut acc = 0.0f32;
        for c in 0u32..cols {
            acc += src[off + c as usize];
        }
        dst[r] = acc;
    }
}

// ================================================================================================
// Persistent CubeCL Runtime Clients (Zero Re-Init Overhead)
// ================================================================================================

#[cfg(feature = "cuda")]
fn ensure_cuda_client() -> Option<&'static Mutex<ComputeClient<cubecl::cuda::CudaRuntime>>> {
    static CLIENT: OnceLock<Option<Mutex<ComputeClient<cubecl::cuda::CudaRuntime>>>> =
        OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let device = cubecl::cuda::CudaDevice::default();
            let client = cubecl::cuda::CudaRuntime::client(&device);
            Some(Mutex::new(client))
        })
        .as_ref()
}

#[cfg(feature = "wgpu")]
fn ensure_wgpu_client() -> Option<&'static Mutex<ComputeClient<cubecl::wgpu::WgpuRuntime>>> {
    static CLIENT: OnceLock<Option<Mutex<ComputeClient<cubecl::wgpu::WgpuRuntime>>>> =
        OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let device = cubecl::wgpu::WgpuDevice::default();
            let client = cubecl::wgpu::WgpuRuntime::client(&device);
            Some(Mutex::new(client))
        })
        .as_ref()
}

#[cfg(feature = "hip")]
fn ensure_hip_client() -> Option<&'static Mutex<ComputeClient<cubecl::hip::HipRuntime>>> {
    static CLIENT: OnceLock<Option<Mutex<ComputeClient<cubecl::hip::HipRuntime>>>> =
        OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let device = cubecl::hip::HipDevice::default();
            let client = cubecl::hip::HipRuntime::client(&device);
            Some(Mutex::new(client))
        })
        .as_ref()
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn launch_gemm<R: Runtime>(
    client: &ComputeClient<R>,
    a: cubecl::server::Handle,
    a_len: usize,
    b: cubecl::server::Handle,
    b_len: usize,
    bias: cubecl::server::Handle,
    bias_len: usize,
    c: cubecl::server::Handle,
    m: usize,
    n: usize,
    k: usize,
    trans_a: u32,
    trans_b: u32,
    bias_mode: u32,
) {
    let gx = (n as u32).div_ceil(16);
    let gy = (m as u32).div_ceil(16);
    unsafe {
        gemm_tiled_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_2d(16, 16),
            ArrayArg::from_raw_parts(a, a_len),
            ArrayArg::from_raw_parts(b, b_len),
            ArrayArg::from_raw_parts(bias, bias_len),
            ArrayArg::from_raw_parts(c, m * n),
            m as u32,
            n as u32,
            k as u32,
            trans_a,
            trans_b,
            bias_mode,
        );
    }
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
fn run_linear_fwd<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    batch: usize,
    in_d: usize,
    out_d: usize,
) -> Vec<f32> {
    let hx = client.create_from_slice(bytemuck::cast_slice(x));
    let hw = client.create_from_slice(bytemuck::cast_slice(w));
    let hb = client.create_from_slice(bytemuck::cast_slice(b));
    let hy = client.empty(batch * out_d * 4);
    // y[B, out] = x[B, in] @ W[out, in]^T + b[col]
    launch_gemm(
        client,
        hx,
        x.len(),
        hw,
        w.len(),
        hb,
        b.len(),
        hy.clone(),
        batch,
        out_d,
        in_d,
        0,
        1,
        2,
    );
    let bytes = client.read_one(hy).expect("gpu read");
    bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn run_linear_bwd<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    batch: usize,
    in_d: usize,
    out_d: usize,
    accum_params: bool,
) -> BackwardResult {
    let hdy = client.create_from_slice(bytemuck::cast_slice(dy));
    let hw = client.create_from_slice(bytemuck::cast_slice(w));
    let hzero = client.create_from_slice(bytemuck::cast_slice(&[0.0f32]));
    let hdx = client.empty(batch * in_d * 4);

    // dx[B, in] = dy[B, out] @ W[out, in]
    launch_gemm(
        client,
        hdy.clone(),
        dy.len(),
        hw,
        w.len(),
        hzero.clone(),
        1,
        hdx.clone(),
        batch,
        in_d,
        out_d,
        0,
        0,
        0,
    );

    let param_grads = if accum_params {
        let hx = client.create_from_slice(bytemuck::cast_slice(x));
        let hdw = client.empty(out_d * in_d * 4);
        // dw[out, in] = dy[B, out]^T @ x[B, in]
        launch_gemm(
            client,
            hdy,
            dy.len(),
            hx,
            x.len(),
            hzero,
            1,
            hdw.clone(),
            out_d,
            in_d,
            batch,
            1,
            0,
            0,
        );
        let dw_bytes = client.read_one(hdw).expect("gpu read");
        let dw = bytemuck::cast_slice::<u8, f32>(&dw_bytes).to_vec();
        // db[out] = sum_b dy[b, out] (tiny vector — fast on host without extra kernel)
        let mut db = vec![0.0f32; out_d];
        for bi in 0..batch {
            let row = &dy[bi * out_d..(bi + 1) * out_d];
            for o in 0..out_d {
                db[o] += row[o];
            }
        }
        Some((dw, db))
    } else {
        None
    };

    let dx_bytes = client.read_one(hdx).expect("gpu read");
    let dx = bytemuck::cast_slice::<u8, f32>(&dx_bytes).to_vec();
    (dx, param_grads)
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn run_conv2d_fwd<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    w_data: &[f32],
    b_data: &[f32],
    batch: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
) -> Vec<f32> {
    let total_cols = batch * h_out * w_out;
    let col_rows = c_in * kernel * kernel;

    let hx = client.create_from_slice(bytemuck::cast_slice(x));
    let hw = client.create_from_slice(bytemuck::cast_slice(w_data));
    let hb = client.create_from_slice(bytemuck::cast_slice(b_data));
    let hcol = client.empty(col_rows * total_cols * 4);
    let hy_flat = client.empty(c_out * total_cols * 4);
    let hy_nchw = client.empty(batch * c_out * h_out * w_out * 4);

    // 1. im2col directly into VRAM: [col_rows, B * HW_out]
    unsafe {
        im2col_nchw_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static(
                (total_cols as u32).div_ceil(16),
                (col_rows as u32).div_ceil(16),
                1,
            ),
            CubeDim::new_2d(16, 16),
            ArrayArg::from_raw_parts(hx, x.len()),
            ArrayArg::from_raw_parts(hcol.clone(), col_rows * total_cols),
            batch as u32,
            c_in as u32,
            h as u32,
            w as u32,
            h_out as u32,
            w_out as u32,
            kernel as u32,
            stride as u32,
            pad as u32,
        );
    }

    // 2. Tiled GEMM: y_flat[C_out, B*HW_out] = W[C_out, col_rows] @ col[col_rows, B*HW_out] + bias[row]
    launch_gemm(
        client,
        hw,
        w_data.len(),
        hcol,
        col_rows * total_cols,
        hb,
        b_data.len(),
        hy_flat.clone(),
        c_out,
        total_cols,
        col_rows,
        0,
        0,
        1,
    );

    // 3. Unpack flat [C_out, B*HW_out] -> NCHW [B, C_out, HW_out] in VRAM
    let total_out = batch * c_out * h_out * w_out;
    unsafe {
        transpose_conv_layout_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static((total_out as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(hy_flat, total_out),
            ArrayArg::from_raw_parts(hy_nchw.clone(), total_out),
            batch as u32,
            c_out as u32,
            (h_out * w_out) as u32,
            0u32,
        );
    }

    let bytes = client.read_one(hy_nchw).expect("gpu read");
    bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
}

#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn run_conv2d_bwd<R: Runtime>(
    client: &ComputeClient<R>,
    x: &[f32],
    w_data: &[f32],
    dy: &[f32],
    batch: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    accum_params: bool,
) -> BackwardResult {
    let total_cols = batch * h_out * w_out;
    let col_rows = c_in * kernel * kernel;
    let total_out = batch * c_out * h_out * w_out;
    let total_in = batch * c_in * h * w;

    let hdy_nchw = client.create_from_slice(bytemuck::cast_slice(dy));
    let hw = client.create_from_slice(bytemuck::cast_slice(w_data));
    let hzero = client.create_from_slice(bytemuck::cast_slice(&[0.0f32]));
    let hdy_flat = client.empty(total_out * 4);
    let hdcol = client.empty(col_rows * total_cols * 4);
    let hdx = client.empty(total_in * 4);

    // 1. Pack dy: NCHW [B, C_out, HW_out] -> flat [C_out, B*HW_out]
    unsafe {
        transpose_conv_layout_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static((total_out as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(hdy_nchw, total_out),
            ArrayArg::from_raw_parts(hdy_flat.clone(), total_out),
            batch as u32,
            c_out as u32,
            (h_out * w_out) as u32,
            1u32,
        );
    }

    // 2. dcol[col_rows, B*HW_out] = W[C_out, col_rows]^T @ dy_flat[C_out, B*HW_out]
    launch_gemm(
        client,
        hw,
        w_data.len(),
        hdy_flat.clone(),
        total_out,
        hzero.clone(),
        1,
        hdcol.clone(),
        col_rows,
        total_cols,
        c_out,
        1,
        0,
        0,
    );

    // 3. Race-free gather col2im -> dx[B, C_in, H, W]
    unsafe {
        col2im_nchw_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static((total_in as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(hdcol, col_rows * total_cols),
            ArrayArg::from_raw_parts(hdx.clone(), total_in),
            batch as u32,
            c_in as u32,
            h as u32,
            w as u32,
            h_out as u32,
            w_out as u32,
            kernel as u32,
            stride as u32,
            pad as u32,
        );
    }

    let param_grads = if accum_params {
        let hx = client.create_from_slice(bytemuck::cast_slice(x));
        let hcol = client.empty(col_rows * total_cols * 4);
        let hdw = client.empty(c_out * col_rows * 4);
        let hdb = client.empty(c_out * 4);

        // im2col(x)
        unsafe {
            im2col_nchw_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(
                    (total_cols as u32).div_ceil(16),
                    (col_rows as u32).div_ceil(16),
                    1,
                ),
                CubeDim::new_2d(16, 16),
                ArrayArg::from_raw_parts(hx, x.len()),
                ArrayArg::from_raw_parts(hcol.clone(), col_rows * total_cols),
                batch as u32,
                c_in as u32,
                h as u32,
                w as u32,
                h_out as u32,
                w_out as u32,
                kernel as u32,
                stride as u32,
                pad as u32,
            );
        }

        // dw[C_out, col_rows] = dy_flat[C_out, B*HW_out] @ col[col_rows, B*HW_out]^T
        launch_gemm(
            client,
            hdy_flat.clone(),
            total_out,
            hcol,
            col_rows * total_cols,
            hzero,
            1,
            hdw.clone(),
            c_out,
            col_rows,
            total_cols,
            0,
            1,
            0,
        );

        // db[C_out] = sum_col dy_flat[C_out, B*HW_out]
        unsafe {
            sum_rows_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static((c_out as u32).div_ceil(64), 1, 1),
                CubeDim::new_1d(64),
                ArrayArg::from_raw_parts(hdy_flat, total_out),
                ArrayArg::from_raw_parts(hdb.clone(), c_out),
                c_out as u32,
                total_cols as u32,
            );
        }

        let dw_bytes = client.read_one(hdw).expect("gpu read");
        let db_bytes = client.read_one(hdb).expect("gpu read");
        Some((
            bytemuck::cast_slice::<u8, f32>(&dw_bytes).to_vec(),
            bytemuck::cast_slice::<u8, f32>(&db_bytes).to_vec(),
        ))
    } else {
        None
    };

    let dx_bytes = client.read_one(hdx).expect("gpu read");
    let dx = bytemuck::cast_slice::<u8, f32>(&dx_bytes).to_vec();
    (dx, param_grads)
}

// ================================================================================================
// Public Dispatch Entrypoints Called by `nn.rs`
// ================================================================================================

pub fn try_linear_forward(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    batch: usize,
    in_d: usize,
    out_d: usize,
) -> Option<Vec<f32>> {
    // Only dispatch to GPU when compute outweighs PCIe transfer overhead
    if !gpu_enabled() || batch * in_d * out_d < 131_072 {
        return None;
    }
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        #[cfg(feature = "cuda")]
        1 => {
            let guard = ensure_cuda_client()?.lock().ok()?;
            Some(run_linear_fwd(&guard, x, w, b, batch, in_d, out_d))
        }
        #[cfg(feature = "wgpu")]
        2 => {
            let guard = ensure_wgpu_client()?.lock().ok()?;
            Some(run_linear_fwd(&guard, x, w, b, batch, in_d, out_d))
        }
        #[cfg(feature = "hip")]
        3 => {
            let guard = ensure_hip_client()?.lock().ok()?;
            Some(run_linear_fwd(&guard, x, w, b, batch, in_d, out_d))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_linear_backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    batch: usize,
    in_d: usize,
    out_d: usize,
    accum_params: bool,
) -> Option<BackwardResult> {
    if !gpu_enabled() || batch * in_d * out_d < 131_072 {
        return None;
    }
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        #[cfg(feature = "cuda")]
        1 => {
            let guard = ensure_cuda_client()?.lock().ok()?;
            Some(run_linear_bwd(
                &guard,
                x,
                w,
                dy,
                batch,
                in_d,
                out_d,
                accum_params,
            ))
        }
        #[cfg(feature = "wgpu")]
        2 => {
            let guard = ensure_wgpu_client()?.lock().ok()?;
            Some(run_linear_bwd(
                &guard,
                x,
                w,
                dy,
                batch,
                in_d,
                out_d,
                accum_params,
            ))
        }
        #[cfg(feature = "hip")]
        3 => {
            let guard = ensure_hip_client()?.lock().ok()?;
            Some(run_linear_bwd(
                &guard,
                x,
                w,
                dy,
                batch,
                in_d,
                out_d,
                accum_params,
            ))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_conv2d_forward(
    x: &[f32],
    w_data: &[f32],
    b_data: &[f32],
    batch: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
) -> Option<Vec<f32>> {
    let flops = batch * h_out * w_out * c_out * c_in * kernel * kernel;
    if !gpu_enabled() || flops < 262_144 {
        return None;
    }
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        #[cfg(feature = "cuda")]
        1 => {
            let guard = ensure_cuda_client()?.lock().ok()?;
            Some(run_conv2d_fwd(
                &guard, x, w_data, b_data, batch, c_in, c_out, h, w, h_out, w_out, kernel, stride,
                pad,
            ))
        }
        #[cfg(feature = "wgpu")]
        2 => {
            let guard = ensure_wgpu_client()?.lock().ok()?;
            Some(run_conv2d_fwd(
                &guard, x, w_data, b_data, batch, c_in, c_out, h, w, h_out, w_out, kernel, stride,
                pad,
            ))
        }
        #[cfg(feature = "hip")]
        3 => {
            let guard = ensure_hip_client()?.lock().ok()?;
            Some(run_conv2d_fwd(
                &guard, x, w_data, b_data, batch, c_in, c_out, h, w, h_out, w_out, kernel, stride,
                pad,
            ))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_conv2d_backward(
    x: &[f32],
    w_data: &[f32],
    dy: &[f32],
    batch: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    accum_params: bool,
) -> Option<BackwardResult> {
    let flops = batch * h_out * w_out * c_out * c_in * kernel * kernel;
    if !gpu_enabled() || flops < 262_144 {
        return None;
    }
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        #[cfg(feature = "cuda")]
        1 => {
            let guard = ensure_cuda_client()?.lock().ok()?;
            Some(run_conv2d_bwd(
                &guard,
                x,
                w_data,
                dy,
                batch,
                c_in,
                c_out,
                h,
                w,
                h_out,
                w_out,
                kernel,
                stride,
                pad,
                accum_params,
            ))
        }
        #[cfg(feature = "wgpu")]
        2 => {
            let guard = ensure_wgpu_client()?.lock().ok()?;
            Some(run_conv2d_bwd(
                &guard,
                x,
                w_data,
                dy,
                batch,
                c_in,
                c_out,
                h,
                w,
                h_out,
                w_out,
                kernel,
                stride,
                pad,
                accum_params,
            ))
        }
        #[cfg(feature = "hip")]
        3 => {
            let guard = ensure_hip_client()?.lock().ok()?;
            Some(run_conv2d_bwd(
                &guard,
                x,
                w_data,
                dy,
                batch,
                c_in,
                c_out,
                h,
                w,
                h_out,
                w_out,
                kernel,
                stride,
                pad,
                accum_params,
            ))
        }
        _ => None,
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::nn::{Conv2d, Linear, MlRng};

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn cubecl_cuda_linear_and_conv2d_match_cpu_reference() {
        let mut rng = MlRng::from_seed(2026);

        // 1. Linear parity (forward + dx + dw + db)
        let mut lin_cpu = Linear::new(64, 96, &mut rng);
        let mut lin_gpu = lin_cpu.clone();
        let batch = 32;
        let x: Vec<f32> = (0..batch * 64).map(|_| rng.normal_f32() * 0.5).collect();
        let dy: Vec<f32> = (0..batch * 96).map(|_| rng.normal_f32() * 0.5).collect();

        set_ml_backend(BackendChoice::Cpu);
        let y_cpu = lin_cpu.forward(&x, batch);
        let dx_cpu = lin_cpu.backward(&x, &dy, batch, true);

        assert_eq!(set_ml_backend(BackendChoice::Cuda), BackendChoice::Cuda);
        let y_gpu = lin_gpu.forward(&x, batch);
        let dx_gpu = lin_gpu.backward(&x, &dy, batch, true);
        set_ml_backend(BackendChoice::Cpu);

        assert!(
            max_abs_diff(&y_cpu, &y_gpu) < 1e-4,
            "Linear fwd diff={}",
            max_abs_diff(&y_cpu, &y_gpu)
        );
        assert!(
            max_abs_diff(&dx_cpu, &dx_gpu) < 1e-4,
            "Linear dx diff={}",
            max_abs_diff(&dx_cpu, &dx_gpu)
        );
        assert!(
            max_abs_diff(&lin_cpu.w.grad, &lin_gpu.w.grad) < 2e-4,
            "Linear dw diff={}",
            max_abs_diff(&lin_cpu.w.grad, &lin_gpu.w.grad)
        );

        // 2. Conv2d parity (stride=2 + pad=1, forward + dx + dw + db)
        let mut c_cpu = Conv2d::new(16, 24, 3, 2, 1, &mut rng);
        let mut c_gpu = c_cpu.clone();
        let b_c = 16;
        let xc: Vec<f32> = (0..b_c * 16 * 16 * 16)
            .map(|_| rng.normal_f32() * 0.4)
            .collect();
        let dyc: Vec<f32> = (0..b_c * 24 * 8 * 8)
            .map(|_| rng.normal_f32() * 0.4)
            .collect();

        set_ml_backend(BackendChoice::Cpu);
        let yc_cpu = c_cpu.forward(&xc, b_c, 16, 16);
        let dxc_cpu = c_cpu.backward(&xc, &dyc, b_c, 16, 16, true);

        set_ml_backend(BackendChoice::Cuda);
        let yc_gpu = c_gpu.forward(&xc, b_c, 16, 16);
        let dxc_gpu = c_gpu.backward(&xc, &dyc, b_c, 16, 16, true);
        set_ml_backend(BackendChoice::Cpu);

        assert!(
            max_abs_diff(&yc_cpu, &yc_gpu) < 1e-4,
            "Conv2d fwd diff={}",
            max_abs_diff(&yc_cpu, &yc_gpu)
        );
        assert!(
            max_abs_diff(&dxc_cpu, &dxc_gpu) < 2e-4,
            "Conv2d dx diff={}",
            max_abs_diff(&dxc_cpu, &dxc_gpu)
        );
        assert!(
            max_abs_diff(&c_cpu.w.grad, &c_gpu.w.grad) < 5e-4,
            "Conv2d dw diff={}",
            max_abs_diff(&c_cpu.w.grad, &c_gpu.w.grad)
        );
        assert!(
            max_abs_diff(&c_cpu.b.grad, &c_gpu.b.grad) < 5e-4,
            "Conv2d db diff={}",
            max_abs_diff(&c_cpu.b.grad, &c_gpu.b.grad)
        );
    }
}
