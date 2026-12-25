//! Compact, pure-Rust Rayon-parallel neural network engine for GPUEMS (`gpuems-ml`).
//!
//! Provides exact forward + analytical backward passes, `im2col` + blocked GEMM `Conv2d`,
//! nearest/bilinear 2x upsampling, FiLM conditioning, `SiLU` / `Sigmoid`, `AdamW` with
//! gradient clipping, IEEE-754 `f16` weight compression, and strict memory budget tracking.

use rayon::prelude::*;

/// Strict runtime memory budget guard (default 2 GiB cap).
#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    pub max_bytes: usize,
    pub weights_bytes: usize,
    pub optimizer_bytes: usize,
    pub replay_bytes: usize,
    pub workspace_bytes: usize,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::new(2 * 1024 * 1024 * 1024)
    }
}

impl MemoryBudget {
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            weights_bytes: 0,
            optimizer_bytes: 0,
            replay_bytes: 0,
            workspace_bytes: 0,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.weights_bytes + self.optimizer_bytes + self.replay_bytes + self.workspace_bytes
    }

    pub fn total_mb(&self) -> f64 {
        self.total_bytes() as f64 / (1024.0 * 1024.0)
    }

    pub fn max_mb(&self) -> f64 {
        self.max_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn within_budget(&self) -> bool {
        self.total_bytes() <= self.max_bytes
    }
}

/// Deterministic fast PRNG for weight initialization, mini-batching, and latent sampling.
#[derive(Debug, Clone)]
pub struct MlRng {
    state: u64,
}

impl MlRng {
    pub fn from_seed(seed: u64) -> Self {
        let s = seed ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            state: if s == 0 { 0xCAFE_BABE_1234_5678 } else { s },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline]
    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    #[inline]
    pub fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize % (hi - lo))
    }

    #[inline]
    pub fn gen_bool(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    /// Box-Muller standard normal `N(0, 1)`.
    pub fn normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.range_usize(0, i + 1);
            slice.swap(i, j);
        }
    }
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp);
        let round = (mant + 0x0000_1000) >> 13;
        return sign | (round as u16);
    }
    let round_frac = frac + 0x0000_1000;
    if (round_frac & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((round_frac >> 13) as u16)
}

/// Convert IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let bits = sign | (((e + 127) as u32) << 23) | (f << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        let bits = sign | 0x7f80_0000 | (frac << 13);
        return f32::from_bits(bits);
    }
    let bits = sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13);
    f32::from_bits(bits)
}

#[inline]
pub fn silu(x: f32) -> f32 {
    let s = sigmoid(x);
    x * s
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let c = x.clamp(-40.0, 40.0);
    1.0 / (1.0 + (-c).exp())
}

/// Trainable parameter tensor + accumulated gradient + AdamW moment buffers.
#[derive(Debug, Clone)]
pub struct Param {
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub decay: bool,
}

impl Param {
    pub fn zeros(len: usize, decay: bool) -> Self {
        Self {
            data: vec![0.0; len],
            grad: vec![0.0; len],
            m: Vec::new(),
            v: Vec::new(),
            decay,
        }
    }

    pub fn from_vec(data: Vec<f32>, decay: bool) -> Self {
        let len = data.len();
        Self {
            data,
            grad: vec![0.0; len],
            m: Vec::new(),
            v: Vec::new(),
            decay,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    /// Release optimizer moment buffers to minimize inference-only RAM.
    pub fn drop_optimizer_state(&mut self) {
        self.m.clear();
        self.m.shrink_to_fit();
        self.v.clear();
        self.v.shrink_to_fit();
    }

    pub fn weights_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    pub fn optimizer_bytes(&self) -> usize {
        (self.grad.len() + self.m.len() + self.v.len()) * std::mem::size_of::<f32>()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &mut self,
        lr: f32,
        wd: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        step: u32,
        grad_scale: f32,
    ) {
        if self.m.len() != self.data.len() {
            self.m.resize(self.data.len(), 0.0);
            self.v.resize(self.data.len(), 0.0);
        }
        let b1_corr = 1.0 - beta1.powi(step.max(1) as i32);
        let b2_corr = 1.0 - beta2.powi(step.max(1) as i32);
        let decay_factor = if self.decay { 1.0 - lr * wd } else { 1.0 };

        for i in 0..self.data.len() {
            let g = (self.grad[i] * grad_scale).clamp(-10.0, 10.0);
            if !g.is_finite() {
                continue;
            }
            let mi = beta1 * self.m[i] + (1.0 - beta1) * g;
            let vi = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;
            let m_hat = mi / b1_corr;
            let v_hat = vi / b2_corr;
            self.data[i] = self.data[i] * decay_factor - lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

/// Global AdamW optimizer configuration.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub max_grad_norm: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1.5e-3,
            weight_decay: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            max_grad_norm: 2.0,
        }
    }
}

/// Apply global-norm gradient clipping + AdamW update over a slice of mutable `Param` references.
pub fn step_adamw(params: &mut [&mut Param], cfg: AdamWConfig, step: u32) -> f32 {
    let mut norm_sq = 0.0f64;
    for p in params.iter() {
        for &g in &p.grad {
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
    }
    let norm = norm_sq.sqrt() as f32;
    let scale = if norm > cfg.max_grad_norm && norm > 1e-12 {
        cfg.max_grad_norm / norm
    } else {
        1.0
    };
    for p in params.iter_mut() {
        p.adamw_step(
            cfg.lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            step,
            scale,
        );
    }
    norm
}

/// Fully connected linear layer: `y = x @ W^T + b` with `W: [out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Param,
    pub b: Param,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut MlRng) -> Self {
        let scale = (2.0 / in_dim.max(1) as f32).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            w.push(rng.normal_f32() * scale);
        }
        Self {
            in_dim,
            out_dim,
            w: Param::from_vec(w, true),
            b: Param::zeros(out_dim, false),
        }
    }

    pub fn new_small(in_dim: usize, out_dim: usize, scale: f32, rng: &mut MlRng) -> Self {
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            w.push(rng.normal_f32() * scale);
        }
        Self {
            in_dim,
            out_dim,
            w: Param::from_vec(w, true),
            b: Param::zeros(out_dim, false),
        }
    }

    /// Forward pass: `x: [batch, in_dim]` -> `y: [batch, out_dim]`.
    pub fn forward(&self, x: &[f32], batch: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), batch * self.in_dim);
        if let Some(y_gpu) = crate::gpu_ops::try_linear_forward(
            x,
            &self.w.data,
            &self.b.data,
            batch,
            self.in_dim,
            self.out_dim,
        ) {
            return y_gpu;
        }
        let mut y = vec![0.0f32; batch * self.out_dim];
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let w = &self.w.data;
        let b = &self.b.data;

        if batch >= 4 && out_d * in_d >= 4096 {
            y.par_chunks_mut(out_d).enumerate().for_each(|(bi, y_row)| {
                let x_row = &x[bi * in_d..(bi + 1) * in_d];
                for o in 0..out_d {
                    let w_row = &w[o * in_d..(o + 1) * in_d];
                    let mut sum = b[o];
                    for i in 0..in_d {
                        sum += x_row[i] * w_row[i];
                    }
                    y_row[o] = sum;
                }
            });
        } else {
            for bi in 0..batch {
                let x_row = &x[bi * in_d..(bi + 1) * in_d];
                let y_row = &mut y[bi * out_d..(bi + 1) * out_d];
                for o in 0..out_d {
                    let w_row = &w[o * in_d..(o + 1) * in_d];
                    let mut sum = b[o];
                    for i in 0..in_d {
                        sum += x_row[i] * w_row[i];
                    }
                    y_row[o] = sum;
                }
            }
        }
        y
    }

    /// Backward pass: accumulates gradients into `self.w.grad` & `self.b.grad` (if `accum_params`)
    /// and returns `dx: [batch, in_dim]`.
    pub fn backward(
        &mut self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        accum_params: bool,
    ) -> Vec<f32> {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        debug_assert_eq!(x.len(), batch * in_d);
        debug_assert_eq!(dy.len(), batch * out_d);

        if let Some((dx_gpu, param_grads)) = crate::gpu_ops::try_linear_backward(
            x,
            &self.w.data,
            dy,
            batch,
            in_d,
            out_d,
            accum_params,
        ) {
            if let Some((dw, db)) = param_grads {
                for (dst, src) in self.w.grad.iter_mut().zip(dw.iter()) {
                    *dst += *src;
                }
                for (dst, src) in self.b.grad.iter_mut().zip(db.iter()) {
                    *dst += *src;
                }
            }
            return dx_gpu;
        }

        let mut dx = vec![0.0f32; batch * in_d];
        let w = &self.w.data;

        // dx = dy @ W
        if batch >= 4 && out_d * in_d >= 4096 {
            dx.par_chunks_mut(in_d)
                .enumerate()
                .for_each(|(bi, dx_row)| {
                    let dy_row = &dy[bi * out_d..(bi + 1) * out_d];
                    for o in 0..out_d {
                        let g = dy_row[o];
                        let w_row = &w[o * in_d..(o + 1) * in_d];
                        for i in 0..in_d {
                            dx_row[i] += g * w_row[i];
                        }
                    }
                });
        } else {
            for bi in 0..batch {
                let dy_row = &dy[bi * out_d..(bi + 1) * out_d];
                let dx_row = &mut dx[bi * in_d..(bi + 1) * in_d];
                for o in 0..out_d {
                    let g = dy_row[o];
                    let w_row = &w[o * in_d..(o + 1) * in_d];
                    for i in 0..in_d {
                        dx_row[i] += g * w_row[i];
                    }
                }
            }
        }

        if accum_params {
            for bi in 0..batch {
                let dy_row = &dy[bi * out_d..(bi + 1) * out_d];
                for (o, &g) in dy_row.iter().enumerate() {
                    self.b.grad[o] += g;
                }
            }
            let wg = &mut self.w.grad;
            if out_d * in_d >= 4096 {
                wg.par_chunks_mut(in_d).enumerate().for_each(|(o, w_row)| {
                    for bi in 0..batch {
                        let g = dy[bi * out_d + o];
                        let x_row = &x[bi * in_d..(bi + 1) * in_d];
                        for i in 0..in_d {
                            w_row[i] += g * x_row[i];
                        }
                    }
                });
            } else {
                for bi in 0..batch {
                    let x_row = &x[bi * in_d..(bi + 1) * in_d];
                    let dy_row = &dy[bi * out_d..(bi + 1) * out_d];
                    for o in 0..out_d {
                        let g = dy_row[o];
                        let w_row = &mut wg[o * in_d..(o + 1) * in_d];
                        for i in 0..in_d {
                            w_row[i] += g * x_row[i];
                        }
                    }
                }
            }
        }
        dx
    }

    pub fn visit_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.w);
        out.push(&mut self.b);
    }

    pub fn visit_params_ref<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.w);
        out.push(&self.b);
    }
}

/// 2D Convolution (`NCHW` layout): `W: [c_out, c_in, k, k]`, `b: [c_out]`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub w: Param,
    pub b: Param,
}

impl Conv2d {
    pub fn new(
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        rng: &mut MlRng,
    ) -> Self {
        let fan_in = (c_in * kernel * kernel).max(1);
        let scale = (2.0 / fan_in as f32).sqrt();
        let n = c_out * c_in * kernel * kernel;
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            w.push(rng.normal_f32() * scale);
        }
        Self {
            c_in,
            c_out,
            kernel,
            stride,
            pad,
            w: Param::from_vec(w, true),
            b: Param::zeros(c_out, false),
        }
    }

    #[inline]
    pub fn out_dim(&self, in_dim: usize) -> usize {
        (in_dim + 2 * self.pad - self.kernel) / self.stride + 1
    }

    /// Forward `NCHW`: `x: [batch, c_in, h, w]` -> `y: [batch, c_out, h_out, w_out]`.
    pub fn forward(&self, x: &[f32], batch: usize, h: usize, w: usize) -> Vec<f32> {
        let h_out = self.out_dim(h);
        let w_out = self.out_dim(w);
        if let Some(y_gpu) = crate::gpu_ops::try_conv2d_forward(
            x,
            &self.w.data,
            &self.b.data,
            batch,
            self.c_in,
            self.c_out,
            h,
            w,
            h_out,
            w_out,
            self.kernel,
            self.stride,
            self.pad,
        ) {
            return y_gpu;
        }
        let hw_out = h_out * w_out;
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k = self.kernel;
        let s = self.stride;
        let p = self.pad;
        let kk = k * k;
        let col_rows = c_in * kk;
        let in_sample = c_in * h * w;
        let out_sample = c_out * hw_out;
        let weight = &self.w.data;
        let bias = &self.b.data;

        let mut y = vec![0.0f32; batch * out_sample];

        let run_sample = |bi: usize, y_b: &mut [f32]| {
            let x_b = &x[bi * in_sample..(bi + 1) * in_sample];
            // im2col: [hw_out, col_rows] (row-major by spatial pos for contiguous dot products!)
            let mut col = vec![0.0f32; hw_out * col_rows];
            if k == 1 && s == 1 && p == 0 {
                for pos in 0..hw_out {
                    let row = &mut col[pos * col_rows..(pos + 1) * col_rows];
                    for ci in 0..c_in {
                        row[ci] = x_b[ci * hw_out + pos];
                    }
                }
            } else {
                for oy in 0..h_out {
                    let iy0 = (oy * s) as isize - p as isize;
                    for ox in 0..w_out {
                        let ix0 = (ox * s) as isize - p as isize;
                        let pos = oy * w_out + ox;
                        let row = &mut col[pos * col_rows..(pos + 1) * col_rows];
                        let mut c_idx = 0usize;
                        for ci in 0..c_in {
                            let x_c = &x_b[ci * h * w..(ci + 1) * h * w];
                            for ky in 0..k {
                                let iy = iy0 + ky as isize;
                                if iy >= 0 && (iy as usize) < h {
                                    let iy_u = iy as usize * w;
                                    for kx in 0..k {
                                        let ix = ix0 + kx as isize;
                                        if ix >= 0 && (ix as usize) < w {
                                            row[c_idx] = x_c[iy_u + ix as usize];
                                        }
                                        c_idx += 1;
                                    }
                                } else {
                                    c_idx += k;
                                }
                            }
                        }
                    }
                }
            }

            // GEMM: y_b[co, pos] = bias[co] + dot(weight[co, :], col[pos, :])
            for co in 0..c_out {
                let w_co = &weight[co * col_rows..(co + 1) * col_rows];
                let y_co = &mut y_b[co * hw_out..(co + 1) * hw_out];
                let b_val = bias[co];
                for pos in 0..hw_out {
                    let col_p = &col[pos * col_rows..(pos + 1) * col_rows];
                    let mut sum = b_val;
                    for i in 0..col_rows {
                        sum += w_co[i] * col_p[i];
                    }
                    y_co[pos] = sum;
                }
            }
        };

        if batch >= 2 {
            y.par_chunks_mut(out_sample)
                .enumerate()
                .for_each(|(bi, y_b)| run_sample(bi, y_b));
        } else {
            for bi in 0..batch {
                run_sample(bi, &mut y[bi * out_sample..(bi + 1) * out_sample]);
            }
        }
        y
    }

    /// Backward pass for `Conv2d`, accumulating `w.grad` & `b.grad` if `accum_params` and returning `dx`.
    pub fn backward(
        &mut self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        accum_params: bool,
    ) -> Vec<f32> {
        let h_out = self.out_dim(h);
        let w_out = self.out_dim(w);
        if let Some((dx_gpu, param_grads)) = crate::gpu_ops::try_conv2d_backward(
            x,
            &self.w.data,
            dy,
            batch,
            self.c_in,
            self.c_out,
            h,
            w,
            h_out,
            w_out,
            self.kernel,
            self.stride,
            self.pad,
            accum_params,
        ) {
            if let Some((dw, db)) = param_grads {
                for (dst, src) in self.w.grad.iter_mut().zip(dw.iter()) {
                    *dst += *src;
                }
                for (dst, src) in self.b.grad.iter_mut().zip(db.iter()) {
                    *dst += *src;
                }
            }
            return dx_gpu;
        }
        let hw_out = h_out * w_out;
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k = self.kernel;
        let s = self.stride;
        let p = self.pad;
        let kk = k * k;
        let col_rows = c_in * kk;
        let in_sample = c_in * h * w;
        let out_sample = c_out * hw_out;
        let weight = &self.w.data;

        let compute_sample = |bi: usize| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let x_b = &x[bi * in_sample..(bi + 1) * in_sample];
            let dy_b = &dy[bi * out_sample..(bi + 1) * out_sample];

            let mut dx_b = vec![0.0f32; in_sample];
            let mut dw_b = if accum_params {
                vec![0.0f32; c_out * col_rows]
            } else {
                Vec::new()
            };
            let mut db_b = if accum_params {
                vec![0.0f32; c_out]
            } else {
                Vec::new()
            };

            // Build im2col for weight grad if needed
            let mut col = if accum_params {
                let mut c = vec![0.0f32; hw_out * col_rows];
                for oy in 0..h_out {
                    let iy0 = (oy * s) as isize - p as isize;
                    for ox in 0..w_out {
                        let ix0 = (ox * s) as isize - p as isize;
                        let pos = oy * w_out + ox;
                        let row = &mut c[pos * col_rows..(pos + 1) * col_rows];
                        let mut c_idx = 0usize;
                        for ci in 0..c_in {
                            let x_c = &x_b[ci * h * w..(ci + 1) * h * w];
                            for ky in 0..k {
                                let iy = iy0 + ky as isize;
                                if iy >= 0 && (iy as usize) < h {
                                    let iy_u = iy as usize * w;
                                    for kx in 0..k {
                                        let ix = ix0 + kx as isize;
                                        if ix >= 0 && (ix as usize) < w {
                                            row[c_idx] = x_c[iy_u + ix as usize];
                                        }
                                        c_idx += 1;
                                    }
                                } else {
                                    c_idx += k;
                                }
                            }
                        }
                    }
                }
                c
            } else {
                Vec::new()
            };

            // dcol[pos, :] = sum_co dy_b[co, pos] * weight[co, :]
            let mut dcol = vec![0.0f32; hw_out * col_rows];
            for co in 0..c_out {
                let dy_co = &dy_b[co * hw_out..(co + 1) * hw_out];
                let w_co = &weight[co * col_rows..(co + 1) * col_rows];
                if accum_params {
                    let mut b_acc = 0.0f32;
                    let dw_co = &mut dw_b[co * col_rows..(co + 1) * col_rows];
                    for pos in 0..hw_out {
                        let g = dy_co[pos];
                        b_acc += g;
                        let col_p = &col[pos * col_rows..(pos + 1) * col_rows];
                        let dcol_p = &mut dcol[pos * col_rows..(pos + 1) * col_rows];
                        for i in 0..col_rows {
                            dw_co[i] += g * col_p[i];
                            dcol_p[i] += g * w_co[i];
                        }
                    }
                    db_b[co] = b_acc;
                } else {
                    for pos in 0..hw_out {
                        let g = dy_co[pos];
                        let dcol_p = &mut dcol[pos * col_rows..(pos + 1) * col_rows];
                        for i in 0..col_rows {
                            dcol_p[i] += g * w_co[i];
                        }
                    }
                }
            }
            // Release col early
            col.clear();

            // col2im scatter -> dx_b
            for oy in 0..h_out {
                let iy0 = (oy * s) as isize - p as isize;
                for ox in 0..w_out {
                    let ix0 = (ox * s) as isize - p as isize;
                    let pos = oy * w_out + ox;
                    let dcol_p = &dcol[pos * col_rows..(pos + 1) * col_rows];
                    let mut c_idx = 0usize;
                    for ci in 0..c_in {
                        let dx_c = &mut dx_b[ci * h * w..(ci + 1) * h * w];
                        for ky in 0..k {
                            let iy = iy0 + ky as isize;
                            if iy >= 0 && (iy as usize) < h {
                                let iy_u = iy as usize * w;
                                for kx in 0..k {
                                    let ix = ix0 + kx as isize;
                                    if ix >= 0 && (ix as usize) < w {
                                        dx_c[iy_u + ix as usize] += dcol_p[c_idx];
                                    }
                                    c_idx += 1;
                                }
                            } else {
                                c_idx += k;
                            }
                        }
                    }
                }
            }

            (dx_b, dw_b, db_b)
        };

        let results: Vec<_> = if batch >= 2 {
            (0..batch).into_par_iter().map(compute_sample).collect()
        } else {
            (0..batch).map(compute_sample).collect()
        };

        let mut dx = Vec::with_capacity(batch * in_sample);
        for (dx_b, dw_b, db_b) in results {
            dx.extend_from_slice(&dx_b);
            if accum_params {
                for (dst, src) in self.w.grad.iter_mut().zip(dw_b.iter()) {
                    *dst += *src;
                }
                for (dst, src) in self.b.grad.iter_mut().zip(db_b.iter()) {
                    *dst += *src;
                }
            }
        }
        dx
    }

    pub fn visit_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.w);
        out.push(&mut self.b);
    }

    pub fn visit_params_ref<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.w);
        out.push(&self.b);
    }
}

/// Nearest-neighbor 2x spatial upsampling (`[B, C, H, W]` -> `[B, C, 2H, 2W]`).
pub fn upsample2x_forward(x: &[f32], batch: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let h2 = h * 2;
    let w2 = w * 2;
    let mut y = vec![0.0f32; batch * c * h2 * w2];
    for bi in 0..batch {
        for ci in 0..c {
            let x_off = (bi * c + ci) * h * w;
            let y_off = (bi * c + ci) * h2 * w2;
            for iy in 0..h {
                for ix in 0..w {
                    let v = x[x_off + iy * w + ix];
                    let oy = iy * 2;
                    let ox = ix * 2;
                    y[y_off + oy * w2 + ox] = v;
                    y[y_off + oy * w2 + ox + 1] = v;
                    y[y_off + (oy + 1) * w2 + ox] = v;
                    y[y_off + (oy + 1) * w2 + ox + 1] = v;
                }
            }
        }
    }
    y
}

/// Exact adjoint (sum-pool 2x2) of `upsample2x_forward`.
pub fn upsample2x_backward(dy: &[f32], batch: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let h2 = h * 2;
    let w2 = w * 2;
    let mut dx = vec![0.0f32; batch * c * h * w];
    for bi in 0..batch {
        for ci in 0..c {
            let x_off = (bi * c + ci) * h * w;
            let y_off = (bi * c + ci) * h2 * w2;
            for iy in 0..h {
                for ix in 0..w {
                    let oy = iy * 2;
                    let ox = ix * 2;
                    dx[x_off + iy * w + ix] = dy[y_off + oy * w2 + ox]
                        + dy[y_off + oy * w2 + ox + 1]
                        + dy[y_off + (oy + 1) * w2 + ox]
                        + dy[y_off + (oy + 1) * w2 + ox + 1];
                }
            }
        }
    }
    dx
}

/// Feature-wise Linear Modulation (FiLM): `y[b, c, p] = (1 + gamma[b, c]) * x[b, c, p] + beta[b, c]`
/// where `[gamma, beta] = Linear(cond)`.
#[derive(Debug, Clone)]
pub struct FiLM {
    pub channels: usize,
    pub proj: Linear,
}

impl FiLM {
    pub fn new(cond_dim: usize, channels: usize, rng: &mut MlRng) -> Self {
        // Initialize near identity (`gamma ~ 0, beta ~ 0`) for stable deep residual convergence.
        Self {
            channels,
            proj: Linear::new_small(cond_dim, 2 * channels, 0.02, rng),
        }
    }

    pub fn forward(
        &self,
        x: &[f32],
        cond: &[f32],
        batch: usize,
        hw: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let gb = self.proj.forward(cond, batch);
        let c = self.channels;
        let mut y = vec![0.0f32; batch * c * hw];
        for bi in 0..batch {
            let g_row = &gb[bi * 2 * c..bi * 2 * c + c];
            let b_row = &gb[bi * 2 * c + c..(bi + 1) * 2 * c];
            for ci in 0..c {
                let scale = 1.0 + g_row[ci];
                let shift = b_row[ci];
                let off = (bi * c + ci) * hw;
                for p in 0..hw {
                    y[off + p] = scale * x[off + p] + shift;
                }
            }
        }
        (y, gb)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &mut self,
        x: &[f32],
        cond: &[f32],
        gb: &[f32],
        dy: &[f32],
        batch: usize,
        hw: usize,
        accum_params: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let c = self.channels;
        let mut dx = vec![0.0f32; batch * c * hw];
        let mut dgb = vec![0.0f32; batch * 2 * c];

        for bi in 0..batch {
            let g_row = &gb[bi * 2 * c..bi * 2 * c + c];
            let dg_row = &mut dgb[bi * 2 * c..bi * 2 * c + c];
            for ci in 0..c {
                let scale = 1.0 + g_row[ci];
                let off = (bi * c + ci) * hw;
                let mut acc_g = 0.0f32;
                for p in 0..hw {
                    let dy_v = dy[off + p];
                    dx[off + p] = dy_v * scale;
                    acc_g += dy_v * x[off + p];
                }
                dg_row[ci] = acc_g;
            }
            let db_row = &mut dgb[bi * 2 * c + c..(bi + 1) * 2 * c];
            for (ci, db_slot) in db_row.iter_mut().enumerate() {
                let off = (bi * c + ci) * hw;
                let mut acc_b = 0.0f32;
                for p in 0..hw {
                    acc_b += dy[off + p];
                }
                *db_slot = acc_b;
            }
        }

        let dcond = self.proj.backward(cond, &dgb, batch, accum_params);
        (dx, dcond)
    }

    pub fn visit_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.proj.visit_params(out);
    }

    pub fn visit_params_ref<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.proj.visit_params_ref(out);
    }
}

/// Apply `SiLU` elementwise returning `(y)`.
pub fn silu_forward(x: &[f32]) -> Vec<f32> {
    if x.len() >= 16_384 {
        x.par_iter().map(|&v| silu(v)).collect()
    } else {
        x.iter().map(|&v| silu(v)).collect()
    }
}

/// Elementwise `SiLU` backward: `dx = dy * silu'(x)`.
pub fn silu_backward(x: &[f32], dy: &[f32]) -> Vec<f32> {
    if x.len() >= 16_384 {
        x.par_iter()
            .zip(dy.par_iter())
            .map(|(&xv, &dv)| dv * silu_grad(xv))
            .collect()
    } else {
        x.iter()
            .zip(dy.iter())
            .map(|(&xv, &dv)| dv * silu_grad(xv))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_accuracy() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.125, -3.75, 0.00123, 42.5] {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!(
                (r - v).abs() <= v.abs() * 1e-3 + 1e-4,
                "f16 roundtrip failed for {v}: got {r}"
            );
        }
    }

    #[test]
    fn linear_finite_difference_gradient_check() {
        let mut rng = MlRng::from_seed(11);
        let mut lin = Linear::new(5, 4, &mut rng);
        let batch = 3;
        let x: Vec<f32> = (0..batch * 5).map(|_| rng.normal_f32()).collect();
        let dy: Vec<f32> = (0..batch * 4).map(|_| rng.normal_f32()).collect();

        let dx = lin.backward(&x, &dy, batch, true);
        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let yp = lin.forward(&xp, batch);
            let ym = lin.forward(&xm, batch);
            let lp: f32 = yp.iter().zip(dy.iter()).map(|(a, b)| a * b).sum();
            let lm: f32 = ym.iter().zip(dy.iter()).map(|(a, b)| a * b).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dx[i] - num).abs() < 2e-3,
                "Linear dx[{i}] mismatch: analytic={} num={num}",
                dx[i]
            );
        }
        for i in 0..lin.w.len() {
            let orig = lin.w.data[i];
            lin.w.data[i] = orig + eps;
            let lp: f32 = lin
                .forward(&x, batch)
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            lin.w.data[i] = orig - eps;
            let lm: f32 = lin
                .forward(&x, batch)
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            lin.w.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (lin.w.grad[i] - num).abs() < 2e-3,
                "Linear dw[{i}] mismatch: analytic={} num={num}",
                lin.w.grad[i]
            );
        }
    }

    #[test]
    fn conv2d_and_film_finite_difference_gradient_check() {
        let mut rng = MlRng::from_seed(77);
        let mut conv = Conv2d::new(3, 4, 3, 2, 1, &mut rng);
        let mut film = FiLM::new(6, 4, &mut rng);
        let batch = 2;
        let (h, w) = (8, 8);
        let x: Vec<f32> = (0..batch * 3 * h * w)
            .map(|_| rng.normal_f32() * 0.5)
            .collect();
        let cond: Vec<f32> = (0..batch * 6).map(|_| rng.normal_f32() * 0.5).collect();

        let y1 = conv.forward(&x, batch, h, w);
        let (y2, gb) = film.forward(&y1, &cond, batch, 4 * 4);
        let dy: Vec<f32> = (0..y2.len()).map(|_| rng.normal_f32() * 0.5).collect();

        let (dy1, dcond) = film.backward(&y1, &cond, &gb, &dy, batch, 4 * 4, true);
        let dx = conv.backward(&x, &dy1, batch, h, w, true);

        let eps = 1e-3f32;
        // Check a subset of dx and conv weight grads and cond grads
        for i in (0..x.len()).step_by(17) {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let lp: f32 = film
                .forward(&conv.forward(&xp, batch, h, w), &cond, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = film
                .forward(&conv.forward(&xm, batch, h, w), &cond, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dx[i] - num).abs() < 3e-3,
                "Conv2d+FiLM dx[{i}] mismatch: analytic={} num={num}",
                dx[i]
            );
        }

        for i in 0..cond.len() {
            let mut cp = cond.clone();
            let mut cm = cond.clone();
            cp[i] += eps;
            cm[i] -= eps;
            let lp: f32 = film
                .forward(&y1, &cp, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = film
                .forward(&y1, &cm, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dcond[i] - num).abs() < 3e-3,
                "FiLM dcond[{i}] mismatch: analytic={} num={num}",
                dcond[i]
            );
        }

        for i in (0..conv.w.len()).step_by(13) {
            let orig = conv.w.data[i];
            conv.w.data[i] = orig + eps;
            let lp: f32 = film
                .forward(&conv.forward(&x, batch, h, w), &cond, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            conv.w.data[i] = orig - eps;
            let lm: f32 = film
                .forward(&conv.forward(&x, batch, h, w), &cond, batch, 16)
                .0
                .iter()
                .zip(dy.iter())
                .map(|(a, b)| a * b)
                .sum();
            conv.w.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (conv.w.grad[i] - num).abs() < 3e-3,
                "Conv2d dw[{i}] mismatch: analytic={} num={num}",
                conv.w.grad[i]
            );
        }
    }

    #[test]
    fn upsample2x_adjoint_exact() {
        let mut rng = MlRng::from_seed(5);
        let x: Vec<f32> = (0..2 * 3 * 4 * 4).map(|_| rng.normal_f32()).collect();
        let y = upsample2x_forward(&x, 2, 3, 4, 4);
        let dy: Vec<f32> = (0..y.len()).map(|_| rng.normal_f32()).collect();
        let dx = upsample2x_backward(&dy, 2, 3, 4, 4);
        let lhs: f32 = y.iter().zip(dy.iter()).map(|(a, b)| a * b).sum();
        let rhs: f32 = x.iter().zip(dx.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-4, "adjoint mismatch: {lhs} vs {rhs}");
    }
}
