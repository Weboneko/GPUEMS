//! Deep Ensemble CoordConv + FiLM Forward Physics Surrogate (`gpuems-ml`).
//!
//! Maps `(copper_grid [res x res], dimensionless physics_cond [24])` ->
//! `64-point broadband S11(f) + 6 far-field / resonance EM scalars [70]`,
//! providing both fast `<5 ms` predictions AND epistemic uncertainty `sigma` across ensemble
//! members, plus exact input gradients `dLoss / dCopper` for Tandem Generator training and
//! differentiable UCB input refinement.

use rayon::prelude::*;

use crate::blob::{FLAG_HAS_FARFIELD, FLAG_HAS_S11};
use crate::nn::{
    AdamWConfig, Conv2d, FiLM, Linear, MlRng, Param, silu_backward, silu_forward, step_adamw,
};
use crate::physics::{COND_DIM, CopperGrid, S11_BINS, SURR_OUT_DIM};

/// Cached intermediate tensors for exact analytical backprop through one `ForwardSurrogate`.
pub struct SurrogateCache {
    pub batch: usize,
    pub res: usize,
    pub x0: Vec<f32>, // [B, 4, res, res]
    pub c1: Vec<f32>,
    pub f1: Vec<f32>,
    pub gb1: Vec<f32>,
    pub a1: Vec<f32>,
    pub c2: Vec<f32>,
    pub f2: Vec<f32>,
    pub gb2: Vec<f32>,
    pub a2: Vec<f32>,
    pub c3: Vec<f32>,
    pub f3: Vec<f32>,
    pub gb3: Vec<f32>,
    pub a3: Vec<f32>,
    pub c4: Vec<f32>,
    pub f4: Vec<f32>,
    pub gb4: Vec<f32>,
    pub a4: Vec<f32>,
    pub max_idx: Vec<usize>, // [B * c4_ch] argmax spatial index for GlobalMaxPool backward
    pub pooled: Vec<f32>,    // [B, 2*c4_ch + COND_DIM]
    pub h1: Vec<f32>,
    pub ha1: Vec<f32>,
    pub h2: Vec<f32>,
    pub ha2: Vec<f32>,
}

/// One compact CoordConv + FiLM forward physics surrogate model.
#[derive(Debug, Clone)]
pub struct ForwardSurrogate {
    pub res: usize,
    pub width_mult: f32,
    pub ch: [usize; 4],
    pub conv1: Conv2d,
    pub film1: FiLM,
    pub conv2: Conv2d,
    pub film2: FiLM,
    pub conv3: Conv2d,
    pub film3: FiLM,
    pub conv4: Conv2d,
    pub film4: FiLM,
    pub fc1: Linear,
    pub fc2: Linear,
    pub fc3: Linear,
    pub step_count: u32,
}

impl ForwardSurrogate {
    pub fn new(res: usize, width_mult: f32, seed: u64) -> Self {
        let mut rng = MlRng::from_seed(seed);
        let w = width_mult.clamp(0.5, 4.0);
        let c1 = ((24.0 * w).round() as usize).max(12);
        let c2 = ((48.0 * w).round() as usize).max(20);
        let c3 = ((80.0 * w).round() as usize).max(32);
        let c4 = ((96.0 * w).round() as usize).max(40);
        let mlp1 = ((192.0 * w).round() as usize).max(96);
        let mlp2 = ((128.0 * w).round() as usize).max(64);

        Self {
            res,
            width_mult: w,
            ch: [c1, c2, c3, c4],
            conv1: Conv2d::new(4, c1, 3, 2, 1, &mut rng),
            film1: FiLM::new(COND_DIM, c1, &mut rng),
            conv2: Conv2d::new(c1, c2, 3, 2, 1, &mut rng),
            film2: FiLM::new(COND_DIM, c2, &mut rng),
            conv3: Conv2d::new(c2, c3, 3, 2, 1, &mut rng),
            film3: FiLM::new(COND_DIM, c3, &mut rng),
            conv4: Conv2d::new(c3, c4, 3, 1, 1, &mut rng),
            film4: FiLM::new(COND_DIM, c4, &mut rng),
            fc1: Linear::new(2 * c4 + COND_DIM, mlp1, &mut rng),
            fc2: Linear::new(mlp1, mlp2, &mut rng),
            fc3: Linear::new_small(mlp2, SURR_OUT_DIM, 0.05, &mut rng),
            step_count: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut v = Vec::new();
        self.visit_params_ref(&mut v);
        v.iter().map(|p| p.len()).sum()
    }

    pub fn weights_bytes(&self) -> usize {
        let mut v = Vec::new();
        self.visit_params_ref(&mut v);
        v.iter().map(|p| p.weights_bytes()).sum()
    }

    pub fn optimizer_bytes(&self) -> usize {
        let mut v = Vec::new();
        self.visit_params_ref(&mut v);
        v.iter().map(|p| p.optimizer_bytes()).sum()
    }

    pub fn visit_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.conv1.visit_params(out);
        self.film1.visit_params(out);
        self.conv2.visit_params(out);
        self.film2.visit_params(out);
        self.conv3.visit_params(out);
        self.film3.visit_params(out);
        self.conv4.visit_params(out);
        self.film4.visit_params(out);
        self.fc1.visit_params(out);
        self.fc2.visit_params(out);
        self.fc3.visit_params(out);
    }

    pub fn visit_params_ref<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.conv1.visit_params_ref(out);
        self.film1.visit_params_ref(out);
        self.conv2.visit_params_ref(out);
        self.film2.visit_params_ref(out);
        self.conv3.visit_params_ref(out);
        self.film3.visit_params_ref(out);
        self.conv4.visit_params_ref(out);
        self.film4.visit_params_ref(out);
        self.fc1.visit_params_ref(out);
        self.fc2.visit_params_ref(out);
        self.fc3.visit_params_ref(out);
    }

    pub fn zero_grad(&mut self) {
        let mut ps = Vec::new();
        self.visit_params(&mut ps);
        for p in ps {
            p.zero_grad();
        }
    }

    pub fn drop_optimizer_state(&mut self) {
        let mut ps = Vec::new();
        self.visit_params(&mut ps);
        for p in ps {
            p.drop_optimizer_state();
        }
    }

    /// Forward pass returning `(pred [B * SURR_OUT_DIM], cache)`.
    /// `copper_batch`: `[B, res * res]` continuous `[0, 1]` copper mask values.
    /// `cond_batch`: `[B, COND_DIM]`.
    pub fn forward_with_cache(
        &self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        batch: usize,
    ) -> (Vec<f32>, SurrogateCache) {
        let res = self.res;
        let hw0 = res * res;
        let mut x0 = Vec::with_capacity(batch * 4 * hw0);
        for bi in 0..batch {
            let c_slice = &copper_batch[bi * hw0..(bi + 1) * hw0];
            x0.extend_from_slice(&CopperGrid::build_coordconv_input(c_slice, res));
        }

        let r1 = self.conv1.out_dim(res);
        let c1 = self.conv1.forward(&x0, batch, res, res);
        let (f1, gb1) = self.film1.forward(&c1, cond_batch, batch, r1 * r1);
        let a1 = silu_forward(&f1);

        let r2 = self.conv2.out_dim(r1);
        let c2 = self.conv2.forward(&a1, batch, r1, r1);
        let (f2, gb2) = self.film2.forward(&c2, cond_batch, batch, r2 * r2);
        let a2 = silu_forward(&f2);

        let r3 = self.conv3.out_dim(r2);
        let c3 = self.conv3.forward(&a2, batch, r2, r2);
        let (f3, gb3) = self.film3.forward(&c3, cond_batch, batch, r3 * r3);
        let a3 = silu_forward(&f3);

        let r4 = self.conv4.out_dim(r3);
        let hw4 = r4 * r4;
        let c4 = self.conv4.forward(&a3, batch, r3, r3);
        let (f4, gb4) = self.film4.forward(&c4, cond_batch, batch, hw4);
        let a4 = silu_forward(&f4);

        // GlobalAvgPool + GlobalMaxPool + PhysicsCond concat
        let ch4 = self.ch[3];
        let pool_dim = 2 * ch4 + COND_DIM;
        let mut pooled = vec![0.0f32; batch * pool_dim];
        let mut max_idx = vec![0usize; batch * ch4];
        let inv_hw4 = 1.0 / hw4.max(1) as f32;

        for bi in 0..batch {
            let p_row = &mut pooled[bi * pool_dim..(bi + 1) * pool_dim];
            for ci in 0..ch4 {
                let off = (bi * ch4 + ci) * hw4;
                let mut sum = 0.0f32;
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0usize;
                for p in 0..hw4 {
                    let v = a4[off + p];
                    sum += v;
                    if v > best_v {
                        best_v = v;
                        best_i = p;
                    }
                }
                p_row[ci] = sum * inv_hw4;
                p_row[ch4 + ci] = best_v;
                max_idx[bi * ch4 + ci] = best_i;
            }
            p_row[2 * ch4..pool_dim]
                .copy_from_slice(&cond_batch[bi * COND_DIM..(bi + 1) * COND_DIM]);
        }

        let h1 = self.fc1.forward(&pooled, batch);
        let ha1 = silu_forward(&h1);
        let h2 = self.fc2.forward(&ha1, batch);
        let ha2 = silu_forward(&h2);
        let pred = self.fc3.forward(&ha2, batch);

        let cache = SurrogateCache {
            batch,
            res,
            x0,
            c1,
            f1,
            gb1,
            a1,
            c2,
            f2,
            gb2,
            a2,
            c3,
            f3,
            gb3,
            a3,
            c4,
            f4,
            gb4,
            a4,
            max_idx,
            pooled,
            h1,
            ha1,
            h2,
            ha2,
        };
        (pred, cache)
    }

    pub fn forward(&self, copper_batch: &[f32], cond_batch: &[f32], batch: usize) -> Vec<f32> {
        self.forward_with_cache(copper_batch, cond_batch, batch).0
    }

    /// Exact backward pass returning `d_copper: [batch, res * res]`.
    /// When `accum_params == true`, accumulates gradients into all network weights.
    pub fn backward(
        &mut self,
        cache: &SurrogateCache,
        cond_batch: &[f32],
        d_pred: &[f32],
        accum_params: bool,
    ) -> Vec<f32> {
        let batch = cache.batch;
        let res = cache.res;
        let r1 = self.conv1.out_dim(res);
        let r2 = self.conv2.out_dim(r1);
        let r3 = self.conv3.out_dim(r2);
        let r4 = self.conv4.out_dim(r3);
        let hw4 = r4 * r4;
        let ch4 = self.ch[3];
        let pool_dim = 2 * ch4 + COND_DIM;

        let d_ha2 = self.fc3.backward(&cache.ha2, d_pred, batch, accum_params);
        let d_h2 = silu_backward(&cache.h2, &d_ha2);
        let d_ha1 = self.fc2.backward(&cache.ha1, &d_h2, batch, accum_params);
        let d_h1 = silu_backward(&cache.h1, &d_ha1);
        let d_pooled = self.fc1.backward(&cache.pooled, &d_h1, batch, accum_params);

        // Unpool GlobalAvgPool + GlobalMaxPool -> d_a4
        let mut d_a4 = vec![0.0f32; batch * ch4 * hw4];
        let inv_hw4 = 1.0 / hw4.max(1) as f32;
        for bi in 0..batch {
            let p_row = &d_pooled[bi * pool_dim..(bi + 1) * pool_dim];
            for ci in 0..ch4 {
                let g_avg = p_row[ci] * inv_hw4;
                let g_max = p_row[ch4 + ci];
                let off = (bi * ch4 + ci) * hw4;
                for p in 0..hw4 {
                    d_a4[off + p] = g_avg;
                }
                let mi = cache.max_idx[bi * ch4 + ci];
                d_a4[off + mi] += g_max;
            }
        }

        let d_f4 = silu_backward(&cache.f4, &d_a4);
        let (d_c4, _) = self.film4.backward(
            &cache.c4,
            cond_batch,
            &cache.gb4,
            &d_f4,
            batch,
            hw4,
            accum_params,
        );
        let d_a3 = self
            .conv4
            .backward(&cache.a3, &d_c4, batch, r3, r3, accum_params);

        let d_f3 = silu_backward(&cache.f3, &d_a3);
        let (d_c3, _) = self.film3.backward(
            &cache.c3,
            cond_batch,
            &cache.gb3,
            &d_f3,
            batch,
            r3 * r3,
            accum_params,
        );
        let d_a2 = self
            .conv3
            .backward(&cache.a2, &d_c3, batch, r2, r2, accum_params);

        let d_f2 = silu_backward(&cache.f2, &d_a2);
        let (d_c2, _) = self.film2.backward(
            &cache.c2,
            cond_batch,
            &cache.gb2,
            &d_f2,
            batch,
            r2 * r2,
            accum_params,
        );
        let d_a1 = self
            .conv2
            .backward(&cache.a1, &d_c2, batch, r1, r1, accum_params);

        let d_f1 = silu_backward(&cache.f1, &d_a1);
        let (d_c1, _) = self.film1.backward(
            &cache.c1,
            cond_batch,
            &cache.gb1,
            &d_f1,
            batch,
            r1 * r1,
            accum_params,
        );
        let d_x0 = self
            .conv1
            .backward(&cache.x0, &d_c1, batch, res, res, accum_params);

        // Extract channel 0 (copper mask gradient) out of the 4 CoordConv channels
        let hw0 = res * res;
        let mut d_copper = vec![0.0f32; batch * hw0];
        for bi in 0..batch {
            let src = &d_x0[bi * 4 * hw0..bi * 4 * hw0 + hw0];
            d_copper[bi * hw0..(bi + 1) * hw0].copy_from_slice(src);
        }
        d_copper
    }

    /// Perform one mini-batch training step using masked physics-weighted Smooth-L1 (Huber) loss
    /// (upweighting deep S11 resonance dips `< -8 dB` and masking missing far-field labels cleanly).
    /// Returns `(loss, s11_mae_db)`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_batch_masked(
        &mut self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        target_batch: &[f32],
        flags_batch: &[u32],
        weights_batch: &[f32],
        batch: usize,
        opt_cfg: AdamWConfig,
    ) -> (f32, f32) {
        self.zero_grad();
        let (pred, cache) = self.forward_with_cache(copper_batch, cond_batch, batch);
        let (loss, s11_mae_db, d_pred) =
            surrogate_loss_and_grad_masked(&pred, target_batch, flags_batch, weights_batch, batch);
        let _ = self.backward(&cache, cond_batch, &d_pred, true);
        self.step_count = self.step_count.saturating_add(1);
        let step = self.step_count;
        let mut ps = Vec::new();
        self.visit_params(&mut ps);
        step_adamw(&mut ps, opt_cfg, step);
        (loss, s11_mae_db)
    }

    pub fn train_batch(
        &mut self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        target_batch: &[f32],
        batch: usize,
        opt_cfg: AdamWConfig,
    ) -> (f32, f32) {
        let flags = vec![FLAG_HAS_S11 | FLAG_HAS_FARFIELD; batch];
        let weights = vec![1.0f32; batch];
        self.train_batch_masked(
            copper_batch,
            cond_batch,
            target_batch,
            &flags,
            &weights,
            batch,
            opt_cfg,
        )
    }
}

/// Physics-weighted Smooth-L1 loss emphasizing S11 resonance dips and EM scalar accuracy.
pub fn surrogate_loss_and_grad(pred: &[f32], target: &[f32], batch: usize) -> (f32, f32, Vec<f32>) {
    let flags = vec![FLAG_HAS_S11 | FLAG_HAS_FARFIELD; batch];
    let weights = vec![1.0f32; batch];
    surrogate_loss_and_grad_masked(pred, target, &flags, &weights, batch)
}

/// Masked multi-task Smooth-L1 loss: external S11-only datasets train the 64-bin S11 spectrum
/// and `f_res_norm` (index `S11_BINS + 5`), while missing 3D far-field directivity/SLL/F-B
/// channels (`S11_BINS..S11_BINS+5`) are masked out so the far-field head is never corrupted.
pub fn surrogate_loss_and_grad_masked(
    pred: &[f32],
    target: &[f32],
    flags_batch: &[u32],
    weights_batch: &[f32],
    batch: usize,
) -> (f32, f32, Vec<f32>) {
    let n = batch * SURR_OUT_DIM;
    debug_assert_eq!(pred.len(), n);
    debug_assert_eq!(target.len(), n);

    let mut d_pred = vec![0.0f32; n];
    let mut total_loss = 0.0f64;
    let mut total_active = 0usize;
    let mut s11_abs_err = 0.0f64;
    let mut s11_active = 0usize;
    let delta = 0.08f32; // Smooth-L1 transition (~3.2 dB for S11)
    let inv_norm = 1.0 / (batch.max(1) * SURR_OUT_DIM) as f32;

    for bi in 0..batch {
        let off = bi * SURR_OUT_DIM;
        let flags = flags_batch
            .get(bi)
            .copied()
            .unwrap_or(FLAG_HAS_S11 | FLAG_HAS_FARFIELD);
        let has_s11 = (flags & FLAG_HAS_S11) != 0;
        let has_ff = (flags & FLAG_HAS_FARFIELD) != 0;
        let sw = weights_batch.get(bi).copied().unwrap_or(1.0).max(0.05);

        for i in 0..SURR_OUT_DIM {
            let active = if i < S11_BINS || i == S11_BINS + 5 {
                has_s11
            } else {
                has_ff
            };
            if !active {
                continue;
            }
            let p = pred[off + i];
            let t = target[off + i];
            let diff = p - t;

            let weight = sw
                * if i < S11_BINS {
                    s11_abs_err += (diff.abs() * 40.0) as f64;
                    s11_active += 1;
                    if t < -0.20 { 2.4f32 } else { 1.0f32 }
                } else {
                    2.0f32
                };

            let ad = diff.abs();
            let (l, g) = if ad <= delta {
                (0.5 * diff * diff / delta, diff / delta)
            } else {
                (ad - 0.5 * delta, diff.signum())
            };
            total_loss += (weight * l) as f64;
            total_active += 1;
            d_pred[off + i] = weight * g * inv_norm;
        }
    }

    let mean_loss = (total_loss / total_active.max(1) as f64) as f32;
    let s11_mae_db = (s11_abs_err / s11_active.max(1) as f64) as f32;
    (mean_loss, s11_mae_db, d_pred)
}

/// Prediction summary returned by `SurrogateEnsemble`.
#[derive(Debug, Clone)]
pub struct EnsemblePrediction {
    /// Mean prediction `[batch, SURR_OUT_DIM]`.
    pub mean: Vec<f32>,
    /// Per-output standard deviation across ensemble members `[batch, SURR_OUT_DIM]`.
    pub std: Vec<f32>,
    /// Scalar aggregate epistemic uncertainty per sample `[batch]`.
    pub uncertainty: Vec<f32>,
}

/// Deep Ensemble of `M` independent `ForwardSurrogate` members for uncertainty-aware active learning.
#[derive(Debug, Clone)]
pub struct SurrogateEnsemble {
    pub members: Vec<ForwardSurrogate>,
}

impl SurrogateEnsemble {
    pub fn new(num_members: usize, res: usize, width_mult: f32, seed: u64) -> Self {
        let m = num_members.clamp(1, 8);
        let members = (0..m)
            .map(|i| {
                ForwardSurrogate::new(
                    res,
                    width_mult,
                    seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
            })
            .collect();
        Self { members }
    }

    pub fn res(&self) -> usize {
        self.members.first().map_or(32, |m| m.res)
    }

    pub fn width_mult(&self) -> f32 {
        self.members.first().map_or(1.0, |m| m.width_mult)
    }

    pub fn param_count(&self) -> usize {
        self.members.iter().map(ForwardSurrogate::param_count).sum()
    }

    pub fn weights_bytes(&self) -> usize {
        self.members
            .iter()
            .map(ForwardSurrogate::weights_bytes)
            .sum()
    }

    pub fn optimizer_bytes(&self) -> usize {
        self.members
            .iter()
            .map(ForwardSurrogate::optimizer_bytes)
            .sum()
    }

    pub fn drop_optimizer_state(&mut self) {
        for m in &mut self.members {
            m.drop_optimizer_state();
        }
    }

    /// Parallel ensemble inference returning mean, per-bin std, and aggregate scalar uncertainty.
    pub fn predict(
        &self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        batch: usize,
    ) -> EnsemblePrediction {
        let preds: Vec<Vec<f32>> = self
            .members
            .par_iter()
            .map(|m| m.forward(copper_batch, cond_batch, batch))
            .collect();

        let n_m = preds.len().max(1) as f32;
        let total = batch * SURR_OUT_DIM;
        let mut mean = vec![0.0f32; total];
        let mut std = vec![0.0f32; total];

        for p in &preds {
            for i in 0..total {
                mean[i] += p[i];
            }
        }
        for v in &mut mean {
            *v /= n_m;
        }
        for p in &preds {
            for i in 0..total {
                let d = p[i] - mean[i];
                std[i] += d * d;
            }
        }
        for v in &mut std {
            *v = (*v / n_m).sqrt();
        }

        let mut uncertainty = vec![0.0f32; batch];
        for bi in 0..batch {
            let s_row = &std[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
            let avg_s: f32 = s_row.iter().sum::<f32>() / SURR_OUT_DIM as f32;
            uncertainty[bi] = avg_s * 40.0; // scaled to dB-equivalent epistemic spread
        }

        EnsemblePrediction {
            mean,
            std,
            uncertainty,
        }
    }

    /// Forward + backward through ALL ensemble members (frozen weights) to compute exact
    /// input gradients `d_copper` given upstream `d_pred` applied to the ensemble mean,
    /// plus optional exploration bonus gradient (`ucb_beta * d_uncertainty / d_copper`).
    pub fn input_gradients(
        &mut self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        batch: usize,
        d_mean_pred: &[f32],
        ucb_beta: f32,
    ) -> (EnsemblePrediction, Vec<f32>) {
        let m_count = self.members.len().max(1);
        let inv_m = 1.0 / m_count as f32;
        let total = batch * SURR_OUT_DIM;

        // Forward with caches across members
        let fwds: Vec<(Vec<f32>, SurrogateCache)> = self
            .members
            .par_iter()
            .map(|m| m.forward_with_cache(copper_batch, cond_batch, batch))
            .collect();

        let mut mean = vec![0.0f32; total];
        let mut std = vec![0.0f32; total];
        for (p, _) in &fwds {
            for i in 0..total {
                mean[i] += p[i] * inv_m;
            }
        }
        for (p, _) in &fwds {
            for i in 0..total {
                let d = p[i] - mean[i];
                std[i] += d * d * inv_m;
            }
        }
        for v in &mut std {
            *v = v.sqrt();
        }

        let mut uncertainty = vec![0.0f32; batch];
        for bi in 0..batch {
            let s_row = &std[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
            uncertainty[bi] = (s_row.iter().sum::<f32>() / SURR_OUT_DIM as f32) * 40.0;
        }

        // Compute per-member backward gradients (with frozen surrogate weights!)
        let d_coppers: Vec<Vec<f32>> = self
            .members
            .par_iter_mut()
            .zip(fwds.par_iter())
            .map(|(member, (p, cache))| {
                let mut d_p = vec![0.0f32; total];
                let ucb_scale = ucb_beta * 40.0 / SURR_OUT_DIM as f32;
                for i in 0..total {
                    // Mean gradient
                    let mut g = d_mean_pred[i] * inv_m;
                    // Optional UCB exploration gradient: d(std_i)/d(p_mi) = (p_mi - mean_i) / (M * (std_i + eps))
                    if ucb_beta.abs() > 1e-6 {
                        g += ucb_scale * (p[i] - mean[i]) * inv_m / (std[i] + 1e-4);
                    }
                    d_p[i] = g;
                }
                member.backward(cache, cond_batch, &d_p, false)
            })
            .collect();

        let hw = self.res() * self.res();
        let mut d_copper_sum = vec![0.0f32; batch * hw];
        for dc in &d_coppers {
            for i in 0..d_copper_sum.len() {
                d_copper_sum[i] += dc[i];
            }
        }

        (
            EnsemblePrediction {
                mean,
                std,
                uncertainty,
            },
            d_copper_sum,
        )
    }

    /// Train all ensemble members in parallel with per-sample label masks & weights.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_masked(
        &mut self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        target_batch: &[f32],
        flags_batch: &[u32],
        weights_batch: &[f32],
        batch: usize,
        opt_cfg: AdamWConfig,
    ) -> (f32, f32) {
        let stats: Vec<(f32, f32)> = if crate::gpu_ops::gpu_enabled() {
            self.members
                .iter_mut()
                .map(|m| {
                    m.train_batch_masked(
                        copper_batch,
                        cond_batch,
                        target_batch,
                        flags_batch,
                        weights_batch,
                        batch,
                        opt_cfg,
                    )
                })
                .collect()
        } else {
            self.members
                .par_iter_mut()
                .map(|m| {
                    m.train_batch_masked(
                        copper_batch,
                        cond_batch,
                        target_batch,
                        flags_batch,
                        weights_batch,
                        batch,
                        opt_cfg,
                    )
                })
                .collect()
        };
        let n = stats.len().max(1) as f32;
        let loss = stats.iter().map(|s| s.0).sum::<f32>() / n;
        let mae = stats.iter().map(|s| s.1).sum::<f32>() / n;
        (loss, mae)
    }

    /// Train all ensemble members in parallel (all labels active, unit weight).
    pub fn train_step(
        &mut self,
        copper_batch: &[f32],
        cond_batch: &[f32],
        target_batch: &[f32],
        batch: usize,
        opt_cfg: AdamWConfig,
    ) -> (f32, f32) {
        let flags = vec![FLAG_HAS_S11 | FLAG_HAS_FARFIELD; batch];
        let weights = vec![1.0f32; batch];
        self.train_step_masked(
            copper_batch,
            cond_batch,
            target_batch,
            &flags,
            &weights,
            batch,
            opt_cfg,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surrogate_input_gradient_matches_finite_differences() {
        let mut s = ForwardSurrogate::new(16, 0.5, 123);
        let mut rng = MlRng::from_seed(99);
        let hw = 16 * 16;
        let copper: Vec<f32> = (0..hw).map(|_| rng.range_f32(0.1, 0.9)).collect();
        let cond: Vec<f32> = (0..COND_DIM).map(|_| rng.range_f32(-0.5, 0.5)).collect();
        let d_pred: Vec<f32> = (0..SURR_OUT_DIM).map(|_| rng.normal_f32() * 0.2).collect();

        let (_, cache) = s.forward_with_cache(&copper, &cond, 1);
        let d_copper = s.backward(&cache, &cond, &d_pred, false);

        let eps = 2e-3f32;
        for idx in (0..hw).step_by(29) {
            let mut cp = copper.clone();
            let mut cm = copper.clone();
            cp[idx] += eps;
            cm[idx] -= eps;
            let yp = s.forward(&cp, &cond, 1);
            let ym = s.forward(&cm, &cond, 1);
            let lp: f32 = yp.iter().zip(d_pred.iter()).map(|(a, b)| a * b).sum();
            let lm: f32 = ym.iter().zip(d_pred.iter()).map(|(a, b)| a * b).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (d_copper[idx] - num).abs() < 4e-3,
                "surrogate d_copper[{idx}] mismatch: analytic={} num={num}",
                d_copper[idx]
            );
        }
    }

    #[test]
    fn surrogate_ensemble_overfits_tiny_batch() {
        let mut ens = SurrogateEnsemble::new(2, 16, 0.5, 7);
        let mut rng = MlRng::from_seed(8);
        let batch = 4;
        let hw = 16 * 16;
        let copper: Vec<f32> = (0..batch * hw)
            .map(|_| if rng.gen_bool(0.5) { 1.0 } else { 0.0 })
            .collect();
        let cond: Vec<f32> = (0..batch * COND_DIM)
            .map(|_| rng.range_f32(-0.5, 0.5))
            .collect();
        let target: Vec<f32> = (0..batch * SURR_OUT_DIM)
            .map(|_| rng.range_f32(-0.5, 0.2))
            .collect();

        let cfg = AdamWConfig {
            lr: 5e-3,
            ..AdamWConfig::default()
        };
        let (l0, _) = ens.train_step(&copper, &cond, &target, batch, cfg);
        let mut l_last = l0;
        for _ in 0..35 {
            l_last = ens.train_step(&copper, &cond, &target, batch, cfg).0;
        }
        assert!(
            l_last < l0 * 0.4,
            "ensemble did not learn: {l0} -> {l_last}"
        );
    }
}
