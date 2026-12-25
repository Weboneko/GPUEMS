//! Conditional Tandem Inverse Generator + Differentiable Surrogate-Guided Refinement.
//!
//! Architecture:
//! `(physics_cond [24], latent_z [16])` -> Seed MLP -> `4x4` spatial map ->
//! N FiLM-conditioned `UpSample2x + Conv2d(3x3)` stages (`4 -> 8 -> 16 -> 32 [-> 64 -> 128]`) ->
//! `Conv2d(3x3) + Conv2d(1x1)` -> `res x res` raw copper logits + differentiable symmetry folding.
//!
//! Solves the 1-to-many inverse antenna problem in two complementary ways:
//! 1. **Tandem Training**: Gradients from the frozen `SurrogateEnsemble` RF objective flow directly
//!    through the generator via annealed Sigmoid / Straight-Through Estimator, combined with
//!    supervised BCE distillation on top-fitness FDTD ground-truth elites and TV smoothness reg.
//! 2. **Differentiable Inference Refinement**: Given any generated candidate logits, runs 15-30
//!    steps of Adam ascent directly on the differentiable `SurrogateEnsemble` UCB objective
//!    (`predicted_fitness + beta * uncertainty - smoothness_penalty`) in milliseconds before DRC!

use gpuems_evo::FitnessGoal;

use crate::nn::{
    AdamWConfig, Conv2d, FiLM, Linear, MlRng, Param, sigmoid, silu_backward, silu_forward,
    step_adamw, upsample2x_backward, upsample2x_forward,
};
use crate::physics::{
    COND_DIM, CopperGrid, LATENT_DIM, PlanarAntennaSpec, SURR_OUT_DIM, SymmetryMode,
    differentiable_rf_fitness,
};
use crate::surrogate::SurrogateEnsemble;

/// Cached activations for exact backprop through `TandemGenerator`.
pub struct GeneratorCache {
    pub batch: usize,
    pub inp: Vec<f32>,
    pub h1: Vec<f32>,
    pub ha1: Vec<f32>,
    pub h2: Vec<f32>,
    pub ha2: Vec<f32>,
    pub up_in: Vec<Vec<f32>>,
    pub conv_out: Vec<Vec<f32>>,
    pub film_out: Vec<Vec<f32>>,
    pub film_gb: Vec<Vec<f32>>,
    pub act_out: Vec<Vec<f32>>,
    pub ref_c: Vec<f32>,
    pub ref_a: Vec<f32>,
    pub raw_logits: Vec<f32>,
    pub sym: SymmetryMode,
}

/// Resolution-agnostic Conditional FiLM UpConv Inverse Antenna Generator.
#[derive(Debug, Clone)]
pub struct TandemGenerator {
    pub res: usize,
    pub width_mult: f32,
    pub seed_ch: usize,
    pub fc1: Linear,
    pub fc2: Linear,
    pub up_convs: Vec<Conv2d>,
    pub up_films: Vec<FiLM>,
    pub refine_conv: Conv2d,
    pub out_conv: Conv2d,
    pub step_count: u32,
}

impl TandemGenerator {
    /// Construct a generator for any power-of-two `res >= 8` (32 -> 3 upsample stages; 64 -> 4; 128 -> 5).
    pub fn new(res: usize, width_mult: f32, seed: u64) -> Self {
        assert!(
            res >= 8 && res.is_power_of_two(),
            "res must be power of two >= 8"
        );
        let mut rng = MlRng::from_seed(seed);
        let w = width_mult.clamp(0.5, 4.0);
        let stages = (res / 4).trailing_zeros() as usize; // 32 -> 3 stages (4->8->16->32)

        let seed_ch = ((64.0 * w).round() as usize).max(24);
        let hidden = ((160.0 * w).round() as usize).max(64);
        let fc1 = Linear::new(COND_DIM + LATENT_DIM, hidden, &mut rng);
        let fc2 = Linear::new(hidden, seed_ch * 4 * 4, &mut rng);

        let mut up_convs = Vec::with_capacity(stages);
        let mut up_films = Vec::with_capacity(stages);
        let mut c_in = seed_ch;
        for si in 0..stages {
            let frac = (si + 1) as f32 / stages as f32;
            let c_out = (((64.0 - 40.0 * frac) * w).round() as usize).max(16);
            up_convs.push(Conv2d::new(c_in, c_out, 3, 1, 1, &mut rng));
            up_films.push(FiLM::new(COND_DIM, c_out, &mut rng));
            c_in = c_out;
        }
        let ref_ch = ((16.0 * w).round() as usize).max(12);
        let refine_conv = Conv2d::new(c_in, ref_ch, 3, 1, 1, &mut rng);
        let out_conv = Conv2d::new(ref_ch, 1, 1, 1, 0, &mut rng);

        Self {
            res,
            width_mult: w,
            seed_ch,
            fc1,
            fc2,
            up_convs,
            up_films,
            refine_conv,
            out_conv,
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
        self.fc1.visit_params(out);
        self.fc2.visit_params(out);
        for (c, f) in self.up_convs.iter_mut().zip(self.up_films.iter_mut()) {
            c.visit_params(out);
            f.visit_params(out);
        }
        self.refine_conv.visit_params(out);
        self.out_conv.visit_params(out);
    }

    pub fn visit_params_ref<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.fc1.visit_params_ref(out);
        self.fc2.visit_params_ref(out);
        for (c, f) in self.up_convs.iter().zip(self.up_films.iter()) {
            c.visit_params_ref(out);
            f.visit_params_ref(out);
        }
        self.refine_conv.visit_params_ref(out);
        self.out_conv.visit_params_ref(out);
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

    /// Forward pass returning `(symmetrized_logits [B, res*res], cache)`.
    pub fn forward_with_cache(
        &self,
        cond_batch: &[f32],
        z_batch: &[f32],
        batch: usize,
        sym: SymmetryMode,
    ) -> (Vec<f32>, GeneratorCache) {
        let mut inp = Vec::with_capacity(batch * (COND_DIM + LATENT_DIM));
        for bi in 0..batch {
            inp.extend_from_slice(&cond_batch[bi * COND_DIM..(bi + 1) * COND_DIM]);
            inp.extend_from_slice(&z_batch[bi * LATENT_DIM..(bi + 1) * LATENT_DIM]);
        }

        let h1 = self.fc1.forward(&inp, batch);
        let ha1 = silu_forward(&h1);
        let h2 = self.fc2.forward(&ha1, batch);
        let ha2 = silu_forward(&h2);

        let mut cur = ha2.clone();
        let mut cur_r = 4usize;
        let mut cur_c = self.seed_ch;

        let mut up_in = Vec::with_capacity(self.up_convs.len());
        let mut conv_out = Vec::with_capacity(self.up_convs.len());
        let mut film_out = Vec::with_capacity(self.up_convs.len());
        let mut film_gb = Vec::with_capacity(self.up_convs.len());
        let mut act_out = Vec::with_capacity(self.up_convs.len());

        for (conv, film) in self.up_convs.iter().zip(self.up_films.iter()) {
            let up = upsample2x_forward(&cur, batch, cur_c, cur_r, cur_r);
            cur_r *= 2;
            let c_y = conv.forward(&up, batch, cur_r, cur_r);
            cur_c = conv.c_out;
            let (f_y, gb) = film.forward(&c_y, cond_batch, batch, cur_r * cur_r);
            let a_y = silu_forward(&f_y);
            up_in.push(up);
            conv_out.push(c_y);
            film_out.push(f_y);
            film_gb.push(gb);
            cur = a_y.clone();
            act_out.push(a_y);
        }

        let ref_c = self.refine_conv.forward(&cur, batch, cur_r, cur_r);
        let ref_a = silu_forward(&ref_c);
        let raw_logits = self.out_conv.forward(&ref_a, batch, cur_r, cur_r);
        let logits = apply_symmetry_logits(&raw_logits, batch, self.res, sym);

        let cache = GeneratorCache {
            batch,
            inp,
            h1,
            ha1,
            h2,
            ha2,
            up_in,
            conv_out,
            film_out,
            film_gb,
            act_out,
            ref_c,
            ref_a,
            raw_logits,
            sym,
        };
        (logits, cache)
    }

    pub fn forward(
        &self,
        cond_batch: &[f32],
        z_batch: &[f32],
        batch: usize,
        sym: SymmetryMode,
    ) -> Vec<f32> {
        self.forward_with_cache(cond_batch, z_batch, batch, sym).0
    }

    /// Exact backward pass accumulating gradients into generator weights given `d_logits [B, res*res]`.
    pub fn backward(&mut self, cache: &GeneratorCache, cond_batch: &[f32], d_logits: &[f32]) {
        let batch = cache.batch;
        let res = self.res;
        let d_raw = apply_symmetry_logits(d_logits, batch, res, cache.sym);

        let d_ref_a = self
            .out_conv
            .backward(&cache.ref_a, &d_raw, batch, res, res, true);
        let d_ref_c = silu_backward(&cache.ref_c, &d_ref_a);
        let last_act = cache.act_out.last().expect("at least one up stage");
        let mut d_cur = self
            .refine_conv
            .backward(last_act, &d_ref_c, batch, res, res, true);

        let mut cur_r = res;
        for si in (0..self.up_convs.len()).rev() {
            let d_f = silu_backward(&cache.film_out[si], &d_cur);
            let (d_c, _) = self.up_films[si].backward(
                &cache.conv_out[si],
                cond_batch,
                &cache.film_gb[si],
                &d_f,
                batch,
                cur_r * cur_r,
                true,
            );
            let d_up =
                self.up_convs[si].backward(&cache.up_in[si], &d_c, batch, cur_r, cur_r, true);
            cur_r /= 2;
            let c_in = self.up_convs[si].c_in;
            d_cur = upsample2x_backward(&d_up, batch, c_in, cur_r, cur_r);
        }

        let d_h2 = silu_backward(&cache.h2, &d_cur);
        let d_ha1 = self.fc2.backward(&cache.ha1, &d_h2, batch, true);
        let d_h1 = silu_backward(&cache.h1, &d_ha1);
        let _ = self.fc1.backward(&cache.inp, &d_h1, batch, true);
    }

    /// Supervised BCE distillation step against high-performing FDTD elite copper masks.
    /// Anchors the generator onto realistic manufacturable RF topologies quickly.
    pub fn train_supervised_batch(
        &mut self,
        cond_batch: &[f32],
        target_copper_batch: &[f32],
        batch: usize,
        sym: SymmetryMode,
        rng: &mut MlRng,
        opt_cfg: AdamWConfig,
    ) -> f32 {
        let z: Vec<f32> = (0..batch * LATENT_DIM)
            .map(|_| rng.normal_f32() * 0.5)
            .collect();
        self.zero_grad();
        let (logits, cache) = self.forward_with_cache(cond_batch, &z, batch, sym);
        let n = logits.len();
        let inv_n = 1.0 / n.max(1) as f32;
        let mut loss = 0.0f64;
        let mut d_logits = vec![0.0f32; n];
        for i in 0..n {
            let p = sigmoid(logits[i]).clamp(1e-6, 1.0 - 1e-6);
            let t = target_copper_batch[i];
            loss += -(t * p.ln() + (1.0 - t) * (1.0 - p).ln()) as f64;
            d_logits[i] = (p - t) * inv_n;
        }
        self.backward(&cache, cond_batch, &d_logits);
        self.step_count = self.step_count.saturating_add(1);
        let step = self.step_count;
        let mut ps = Vec::new();
        self.visit_params(&mut ps);
        step_adamw(&mut ps, opt_cfg, step);
        (loss / n.max(1) as f64) as f32
    }

    /// **Tandem End-to-End Training Step**: Generates copper logits from `(cond, z)`, passes
    /// soft/annealed copper probabilities through the frozen `SurrogateEnsemble`, differentiates
    /// the target RF fitness + TV smoothness + binary sharpness regularization back into generator weights!
    /// Returns mean surrogate-predicted RF fitness for the generated batch.
    #[allow(clippy::too_many_arguments)]
    pub fn train_tandem_step(
        &mut self,
        surrogate: &mut SurrogateEnsemble,
        cond_batch: &[f32],
        goals: &[FitnessGoal],
        sym: SymmetryMode,
        temp: f32,
        tv_weight: f32,
        rng: &mut MlRng,
        opt_cfg: AdamWConfig,
    ) -> f32 {
        let batch = goals.len();
        let hw = self.res * self.res;
        let z: Vec<f32> = (0..batch * LATENT_DIM).map(|_| rng.normal_f32()).collect();

        self.zero_grad();
        let (logits, cache) = self.forward_with_cache(cond_batch, &z, batch, sym);
        let inv_t = 1.0 / temp.max(0.15);
        let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l * inv_t)).collect();

        // Forward through surrogate ensemble & evaluate differentiable RF fitness per sample
        let pred = surrogate.predict(&probs, cond_batch, batch);
        let mut d_pred = vec![0.0f32; batch * SURR_OUT_DIM];
        let mut mean_fit = 0.0f32;
        let inv_b = 1.0 / batch.max(1) as f32;
        for bi in 0..batch {
            let p_slice = &pred.mean[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
            let (fit, grad_fit) = differentiable_rf_fitness(p_slice, &goals[bi]);
            mean_fit += fit * inv_b;
            // Minimize (-fitness) -> d_loss/d_pred = -grad_fit / batch
            for j in 0..SURR_OUT_DIM {
                d_pred[bi * SURR_OUT_DIM + j] = -grad_fit[j] * inv_b;
            }
        }

        // Backprop through frozen surrogate ensemble to get d_loss / d_probs
        let (_, mut d_probs) = surrogate.input_gradients(&probs, cond_batch, batch, &d_pred, 0.0);

        // Add Total-Variation smoothness & mild binarization pressure on probabilities
        for bi in 0..batch {
            let p_b = &probs[bi * hw..(bi + 1) * hw];
            let dp_b = &mut d_probs[bi * hw..(bi + 1) * hw];
            add_tv_and_binarization_grad(p_b, dp_b, self.res, tv_weight * inv_b, 0.015 * inv_b);
        }

        // Chain through annealed sigmoid: dp/dlogit = p * (1 - p) / temp
        let mut d_logits = vec![0.0f32; batch * hw];
        for i in 0..d_logits.len() {
            let p = probs[i];
            d_logits[i] = d_probs[i] * p * (1.0 - p) * inv_t;
        }

        self.backward(&cache, cond_batch, &d_logits);
        self.step_count = self.step_count.saturating_add(1);
        let step = self.step_count;
        let mut ps = Vec::new();
        self.visit_params(&mut ps);
        step_adamw(&mut ps, opt_cfg, step);
        mean_fit
    }
}

/// Differentiable inference-time refinement: takes an initial batch of copper logits `[B, res*res]`
/// and performs `steps` iterations of Adam ascent directly on the differentiable `SurrogateEnsemble`
/// UCB acquisition (`predicted_fitness + ucb_beta * uncertainty - tv_penalty`), returning refined
/// probabilities `[B, res*res]` and their final ensemble predictions.
#[allow(clippy::too_many_arguments)]
pub fn refine_logits_with_surrogate(
    surrogate: &mut SurrogateEnsemble,
    init_logits: &[f32],
    spec: &PlanarAntennaSpec,
    goal: &FitnessGoal,
    batch: usize,
    steps: usize,
    lr: f32,
    ucb_beta: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let res = spec.grid_res;
    let hw = res * res;
    let cond = spec.encode_condition(goal);
    let mut cond_batch = Vec::with_capacity(batch * COND_DIM);
    for _ in 0..batch {
        cond_batch.extend_from_slice(&cond);
    }

    let mut logits = apply_symmetry_logits(init_logits, batch, res, spec.symmetry);
    let mut m = vec![0.0f32; logits.len()];
    let mut v = vec![0.0f32; logits.len()];
    let tv_w = (goal.w_smooth as f32).max(0.02) * 0.35;

    for st in 1..=steps {
        let temp = 1.0 - 0.55 * (st as f32 / steps.max(1) as f32);
        let inv_t = 1.0 / temp.max(0.35);
        let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l * inv_t)).collect();

        // Compute d(RF_fitness)/d(mean_pred) to MAXIMIZE fitness + ucb_beta * uncertainty
        let pred = surrogate.predict(&probs, &cond_batch, batch);
        let mut d_mean = vec![0.0f32; batch * SURR_OUT_DIM];
        for bi in 0..batch {
            let p_slice = &pred.mean[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
            let (_, grad_fit) = differentiable_rf_fitness(p_slice, goal);
            d_mean[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM].copy_from_slice(&grad_fit);
        }

        // Gradient ascent direction on `probs`: `d(fitness + ucb_beta * uncertainty)/d(probs)`
        let (_, mut g_probs) =
            surrogate.input_gradients(&probs, &cond_batch, batch, &d_mean, ucb_beta);

        // Subtract smoothness penalty gradient (since we are ASCENDING)
        for bi in 0..batch {
            let p_b = &probs[bi * hw..(bi + 1) * hw];
            let mut pen_g = vec![0.0f32; hw];
            add_tv_and_binarization_grad(p_b, &mut pen_g, res, tv_w, 0.01);
            let dst = &mut g_probs[bi * hw..(bi + 1) * hw];
            for i in 0..hw {
                dst[i] -= pen_g[i];
            }
        }

        // Convert to logit gradients and fold symmetry
        let mut g_logits = vec![0.0f32; batch * hw];
        for i in 0..g_logits.len() {
            let p = probs[i];
            g_logits[i] = g_probs[i] * p * (1.0 - p) * inv_t;
        }
        let g_sym = apply_symmetry_logits(&g_logits, batch, res, spec.symmetry);

        // Adam ascent step on logits
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let b1c = 1.0 - b1.powi(st as i32);
        let b2c = 1.0 - b2.powi(st as i32);
        for i in 0..logits.len() {
            let g = g_sym[i].clamp(-5.0, 5.0);
            m[i] = b1 * m[i] + (1.0 - b1) * g;
            v[i] = b2 * v[i] + (1.0 - b2) * g * g;
            let mh = m[i] / b1c;
            let vh = v[i] / b2c;
            logits[i] = (logits[i] + lr * mh / (vh.sqrt() + 1e-8)).clamp(-6.0, 6.0);
        }
    }

    let final_probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l * 2.0)).collect();
    // Score discrete DRC-repaired copper grids through surrogate so ranking matches actual PCB layout
    let mut drc_copper = Vec::with_capacity(batch * hw);
    for bi in 0..batch {
        let grid = CopperGrid::from_probs(res, &final_probs[bi * hw..(bi + 1) * hw], 0.5, spec);
        drc_copper.extend_from_slice(&grid.to_f32());
    }
    let final_pred = surrogate.predict(&drc_copper, &cond_batch, batch);
    let mut scores = Vec::with_capacity(batch);
    for bi in 0..batch {
        let p_slice = &final_pred.mean[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
        let (fit, _) = differentiable_rf_fitness(p_slice, goal);
        scores.push(fit + ucb_beta * final_pred.uncertainty[bi]);
    }
    (final_probs, final_pred.mean, scores)
}

/// Differentiable symmetry projection (self-adjoint operator: `S^T = S`).
pub fn apply_symmetry_logits(
    logits: &[f32],
    batch: usize,
    res: usize,
    sym: SymmetryMode,
) -> Vec<f32> {
    if sym == SymmetryMode::None {
        return logits.to_vec();
    }
    let hw = res * res;
    let mut out = vec![0.0f32; batch * hw];
    for bi in 0..batch {
        let src = &logits[bi * hw..(bi + 1) * hw];
        let dst = &mut out[bi * hw..(bi + 1) * hw];
        match sym {
            SymmetryMode::None => dst.copy_from_slice(src),
            SymmetryMode::MirrorX => {
                for iy in 0..res {
                    for ix in 0..res {
                        let mx = res - 1 - ix;
                        dst[iy * res + ix] = 0.5 * (src[iy * res + ix] + src[iy * res + mx]);
                    }
                }
            }
            SymmetryMode::FourWay => {
                for iy in 0..res {
                    let my = res - 1 - iy;
                    for ix in 0..res {
                        let mx = res - 1 - ix;
                        dst[iy * res + ix] = 0.25
                            * (src[iy * res + ix]
                                + src[iy * res + mx]
                                + src[my * res + ix]
                                + src[my * res + mx]);
                    }
                }
            }
        }
    }
    out
}

/// Add gradient of Total-Variation smoothness (`tv_w * sum |p_i - p_j|^2`) and mild binarization
/// (`bin_w * sum p*(1-p)`) to `d_probs` (for minimization).
fn add_tv_and_binarization_grad(p: &[f32], dp: &mut [f32], res: usize, tv_w: f32, bin_w: f32) {
    let inv_hw = 1.0 / (res * res).max(1) as f32;
    let s_tv = 2.0 * tv_w * inv_hw;
    let s_bin = bin_w * inv_hw;
    for iy in 0..res {
        for ix in 0..res {
            let idx = iy * res + ix;
            let v = p[idx];
            // Binarization penalty p*(1-p) pushes probabilities cleanly toward 0 or 1
            dp[idx] += s_bin * (1.0 - 2.0 * v);
            if ix + 1 < res {
                let d = v - p[idx + 1];
                dp[idx] += s_tv * d;
                dp[idx + 1] -= s_tv * d;
            }
            if iy + 1 < res {
                let d = v - p[idx + res];
                dp[idx] += s_tv * d;
                dp[idx + res] -= s_tv * d;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_gradient_check_and_tandem_step() {
        let mut generator = TandemGenerator::new(16, 0.5, 42);
        let mut rng = MlRng::from_seed(55);
        let cond: Vec<f32> = (0..COND_DIM).map(|_| rng.range_f32(-0.5, 0.5)).collect();
        let z: Vec<f32> = (0..LATENT_DIM).map(|_| rng.normal_f32()).collect();
        let d_out: Vec<f32> = (0..16 * 16).map(|_| rng.normal_f32() * 0.2).collect();

        generator.zero_grad();
        let (_, cache) = generator.forward_with_cache(&cond, &z, 1, SymmetryMode::MirrorX);
        generator.backward(&cache, &cond, &d_out);

        let eps = 2e-3f32;
        for i in (0..generator.fc1.w.len()).step_by(97) {
            let orig = generator.fc1.w.data[i];
            generator.fc1.w.data[i] = orig + eps;
            let yp = generator.forward(&cond, &z, 1, SymmetryMode::MirrorX);
            generator.fc1.w.data[i] = orig - eps;
            let ym = generator.forward(&cond, &z, 1, SymmetryMode::MirrorX);
            generator.fc1.w.data[i] = orig;
            let lp: f32 = yp.iter().zip(d_out.iter()).map(|(a, b)| a * b).sum();
            let lm: f32 = ym.iter().zip(d_out.iter()).map(|(a, b)| a * b).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (generator.fc1.w.grad[i] - num).abs() < 4e-3,
                "Generator fc1 dw[{i}] mismatch: analytic={} num={num}",
                generator.fc1.w.grad[i]
            );
        }

        // Verify tandem end-to-end step runs cleanly with finite fitness
        let mut ens = SurrogateEnsemble::new(2, 16, 0.5, 9);
        let goals = vec![FitnessGoal::for_center_ghz(5.8)];
        let fit = generator.train_tandem_step(
            &mut ens,
            &cond,
            &goals,
            SymmetryMode::MirrorX,
            0.8,
            0.05,
            &mut rng,
            AdamWConfig::default(),
        );
        assert!(fit.is_finite());
    }
}
