//! Closed-Loop Active-Learning ML Antenna Synthesis & Test-Time Adaptation ("ML Loopback").
//!
//! Workflow:
//! 1. **Instant 1-Shot Synthesis (`propose_instant`)**: Runs the loaded `.gpuml` Tandem Generator +
//!    differentiable `SurrogateEnsemble` refinement to produce DRC-clean 32x32 copper layouts,
//!    predicted broadband S11 curves, and epistemic uncertainty in milliseconds (zero FDTD).
//! 2. **FDTD Loopback (`propose_next_candidate` -> FDTD -> `ingest_and_adapt`)**:
//!    - Selects highest-value novel candidate via UCB acquisition (`pred_fit + beta * sigma`).
//!    - Verifies with real GPUEMS CUDA/WGPU/CPU FDTD.
//!    - Appends true Maxwell result to the bounded replay buffer (enforcing <= 2 GB RAM cap).
//!    - Runs fast Test-Time Online Adaptation on the in-RAM working model (Surrogate Ensemble +
//!      Tandem Generator) so every FDTD run makes the next proposal sharper!

use std::collections::HashSet;
use std::path::PathBuf;

use gpuems_core::BackendChoice;
use gpuems_evo::{CandidateMetrics, FidelityConfig, FitnessGoal};
use serde::{Deserialize, Serialize};

use crate::blob::{AntennaMlModel, FdtdSample};
use crate::generator::refine_logits_with_surrogate;
use crate::nn::{AdamWConfig, MemoryBudget, MlRng, sigmoid};
use crate::physics::{
    COND_DIM, CopperGrid, DEFAULT_GRID_RES, LATENT_DIM, PlanarAntennaSpec, S11_BINS, SURR_OUT_DIM,
    decode_surrogate_s11, differentiable_rf_fitness,
};

/// Complete user configuration for an ML Synthesis / FDTD Loopback run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlSynthConfig {
    pub backend: BackendChoice,
    pub spec: PlanarAntennaSpec,
    pub goal: FitnessGoal,
    pub fidelity: FidelityConfig,
    /// Optional path to a pre-trained generalized `.gpuml` model blob.
    pub model_blob_path: Option<PathBuf>,
    /// Total FDTD loopback iterations (each evaluates 1 highest-acquisition candidate).
    pub max_iterations: usize,
    /// Number of diverse candidates generated & screened by the surrogate per loopback iteration.
    pub proposal_pool: usize,
    /// Gradient refinement steps on copper logits through the differentiable surrogate per step.
    pub refine_steps: usize,
    /// Exploration weight `beta` in UCB acquisition (`pred_fit + beta * uncertainty`), annealed down.
    pub ucb_beta_start: f32,
    pub ucb_beta_end: f32,
    /// Online adaptation gradient steps run on the in-RAM model after each FDTD evaluation.
    pub online_surrogate_steps: usize,
    pub online_generator_steps: usize,
    /// Online learning rate for live test-time adaptation.
    pub online_lr: f32,
    /// Hard RAM limit in megabytes for ML weights + optimizer + replay buffer (default 2048 MB).
    pub max_ram_mb: usize,
    pub seed: u64,
}

impl Default for MlSynthConfig {
    fn default() -> Self {
        let default_blob = AntennaMlModel::discover_default_blob_path(DEFAULT_GRID_RES);
        Self {
            backend: BackendChoice::Cuda,
            spec: PlanarAntennaSpec::default(),
            goal: FitnessGoal::default(),
            fidelity: FidelityConfig {
                use_coarse_search: true,
                coarse_mesh_scale: 1.35,
                coarse_end_db: -25.0,
                coarse_max_steps: 10_000,
                fine_end_db: -35.0,
            },
            model_blob_path: default_blob,
            max_iterations: 24,
            proposal_pool: 12,
            refine_steps: 14,
            ucb_beta_start: 0.45,
            ucb_beta_end: 0.05,
            online_surrogate_steps: 4,
            online_generator_steps: 2,
            online_lr: 1.2e-3,
            max_ram_mb: 2048,
            seed: 2026,
        }
    }
}

/// Instant 1-shot ML proposal (before FDTD verification) with surrogate predictions and probability map.
#[derive(Debug, Clone)]
pub struct MlProposal {
    pub copper_grid: CopperGrid,
    /// Continuous probability heatmap `[res * res]` in `[0, 1]` before binary DRC thresholding.
    pub prob_map: Vec<f32>,
    pub predicted_fitness: f32,
    pub uncertainty_db: f32,
    pub acquisition_score: f32,
    pub pred_s11_freqs_ghz: Vec<f64>,
    pub pred_s11_db: Vec<f64>,
    pub pred_gain_dbi: f64,
    pub luau_source: String,
    pub copper_rects: Vec<[f64; 4]>,
    pub board_bounds: [f64; 4],
}

/// Evaluated (or 1-shot previewed) candidate record displayed in Hall of Fame & history table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlCandidateRecord {
    pub id: usize,
    pub iteration: usize,
    pub metrics: CandidateMetrics,
    /// Whether this record has been simulated by full-wave FDTD (`false` = instant 1-shot preview).
    pub fdtd_verified: bool,
    pub fine_verified: bool,
    /// Surrogate-predicted fitness & S11 MAE [dB] vs real FDTD (for loopback accuracy tracking).
    pub surrogate_pred_fitness: f32,
    pub surrogate_s11_mae_db: f32,
    pub surrogate_uncertainty_db: f32,
    /// Surrogate predicted S11 curve `[freqs_ghz, s11_db]` for overlay plotting.
    pub pred_s11_freqs_ghz: Vec<f64>,
    pub pred_s11_db: Vec<f64>,
    pub copper_grid: CopperGrid,
    pub prob_map: Vec<f32>,
    pub luau_source: String,
    pub copper_rects: Vec<[f64; 4]>,
    pub board_bounds: [f64; 4],
}

/// Telemetry emitted after each completed ML loopback iteration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlIterationStats {
    pub iteration: usize,
    pub best_fitness: f64,
    pub current_fitness: f64,
    pub best_s11_db: f64,
    pub best_gain_dbi: f64,
    pub surrogate_s11_mae_db: f32,
    pub surrogate_uncertainty_db: f32,
    pub ram_mb: f64,
}

/// Stateful in-RAM ML Loopback Engine owning the working model copy, replay buffer, and memory budget.
pub struct MlLoopbackEngine {
    pub model: AntennaMlModel,
    pub rng: MlRng,
    pub replay: Vec<FdtdSample>,
    pub seen_hashes: HashSet<u64>,
    pub budget: MemoryBudget,
    pub iteration: usize,
    pub total_online_steps: usize,
}

impl MlLoopbackEngine {
    /// Load a `.gpuml` blob if `cfg.model_blob_path` exists; otherwise initialize a clean fresh model.
    pub fn from_config(cfg: &MlSynthConfig) -> (Self, String) {
        let max_bytes = cfg.max_ram_mb.max(64) * 1024 * 1024;
        let (model, note) = if let Some(p) = &cfg.model_blob_path
            && p.is_file()
        {
            match AntennaMlModel::load_blob(p) {
                Ok(m) => {
                    let msg = format!(
                        "Loaded .gpuml blob '{}' ({}x{}, {:.2}M params, {} pre-trained samples, val S11 MAE {:.2} dB)",
                        m.header.name,
                        m.header.grid_res,
                        m.header.grid_res,
                        m.total_params() as f64 / 1e6,
                        m.header.trained_samples,
                        m.header.val_s11_mae_db,
                    );
                    (m, msg)
                }
                Err(e) => {
                    let m = AntennaMlModel::new_fresh(
                        "fresh_32x32_fallback",
                        cfg.spec.grid_res,
                        4,
                        1.0,
                        cfg.seed,
                    );
                    (
                        m,
                        format!("Blob load failed ({e}); using fresh in-RAM model"),
                    )
                }
            }
        } else {
            let m = AntennaMlModel::new_fresh(
                "fresh_32x32_online",
                cfg.spec.grid_res,
                4,
                1.0,
                cfg.seed,
            );
            let msg = format!(
                "No pre-trained .gpuml blob found — starting live online ML loopback ({}x{}, {:.2}M params). Run `gpuems-train` for a generalized pre-trained blob.",
                m.header.grid_res,
                m.header.grid_res,
                m.total_params() as f64 / 1e6
            );
            (m, msg)
        };

        let mut eng = Self {
            model,
            rng: MlRng::from_seed(cfg.seed),
            replay: Vec::new(),
            seen_hashes: HashSet::new(),
            budget: MemoryBudget::new(max_bytes),
            iteration: 0,
            total_online_steps: 0,
        };
        eng.refresh_memory_budget();
        (eng, note)
    }

    pub fn refresh_memory_budget(&mut self) {
        self.budget.weights_bytes = self.model.weights_bytes();
        self.budget.optimizer_bytes = self.model.optimizer_bytes();
        self.budget.replay_bytes = self.replay.iter().map(FdtdSample::approx_bytes).sum();
        // Estimate transient activation workspace for current grid resolution & proposal pool
        let res = self.model.header.grid_res;
        self.budget.workspace_bytes = 16 * 64 * res * res * std::mem::size_of::<f32>();
    }

    /// Generate `count` ranked 1-shot antenna proposals in milliseconds using the Tandem Generator
    /// (+ differentiable surrogate refinement). Never runs FDTD.
    pub fn propose_instant(
        &mut self,
        spec: &PlanarAntennaSpec,
        goal: &FitnessGoal,
        count: usize,
        refine_steps: usize,
        ucb_beta: f32,
    ) -> Vec<MlProposal> {
        let mut aligned_spec = spec.clone();
        aligned_spec.grid_res = self.model.header.grid_res;
        let res = aligned_spec.grid_res;
        let hw = res * res;
        let pool = count.max(4);
        let cond = aligned_spec.encode_condition(goal);

        let mut cond_batch = Vec::with_capacity(pool * COND_DIM);
        for _ in 0..pool {
            cond_batch.extend_from_slice(&cond);
        }

        // Half from Tandem Generator latent draws, half seeded from diverse physics priors (when cold-start
        // or early in loopback) so proposals always span valid high-Q & wideband RF topologies!
        let n_gen = if self.model.is_pretrained() || self.replay.len() >= 12 {
            (pool * 3) / 4
        } else {
            pool / 2
        };
        let n_prior = pool.saturating_sub(n_gen);

        let mut init_logits = Vec::with_capacity(pool * hw);
        if n_gen > 0 {
            let z: Vec<f32> = (0..n_gen * LATENT_DIM)
                .map(|_| self.rng.normal_f32())
                .collect();
            let gen_logits = self.model.generator.forward(
                &cond_batch[..n_gen * COND_DIM],
                &z,
                n_gen,
                aligned_spec.symmetry,
            );
            init_logits.extend_from_slice(&gen_logits);
        }
        for pi in 0..n_prior {
            // Mix best replay elites + diverse physics priors as warm logit seeds
            let grid = if !self.replay.is_empty() && pi < n_prior / 2 {
                let elite_idx = self.pick_elite_replay_idx();
                let mut g = CopperGrid::unpack_bits(res, &self.replay[elite_idx].copper_bits);
                // Small coherent perturbation in logit space
                let bx = self.rng.range_usize(1, (res / 6).max(2));
                let by = self.rng.range_usize(1, (res / 6).max(2));
                let x0 = self.rng.range_usize(0, res - bx + 1);
                let y0 = self.rng.range_usize(0, res - by + 1);
                let val = self.rng.gen_bool(0.5);
                g.fill_rect(x0, y0, x0 + bx, y0 + by, val);
                g.repair_drc(&aligned_spec);
                g
            } else {
                CopperGrid::sample_physics_prior(&aligned_spec, &mut self.rng, self.iteration + pi)
            };
            for &cell in &grid.cells {
                init_logits.push(if cell { 1.6 } else { -1.6 });
            }
        }

        // Run differentiable gradient refinement through the Surrogate Ensemble when surrogate has signal
        let (final_probs, mean_preds, acq_scores) = if refine_steps > 0
            && (self.model.is_pretrained() || self.replay.len() >= 4)
        {
            refine_logits_with_surrogate(
                &mut self.model.surrogate,
                &init_logits,
                &aligned_spec,
                goal,
                pool,
                refine_steps,
                0.18,
                ucb_beta,
            )
        } else {
            let probs: Vec<f32> = init_logits.iter().map(|&l| sigmoid(l * 1.5)).collect();
            let mut drc_copper = Vec::with_capacity(pool * hw);
            for bi in 0..pool {
                let g =
                    CopperGrid::from_probs(res, &probs[bi * hw..(bi + 1) * hw], 0.5, &aligned_spec);
                drc_copper.extend_from_slice(&g.to_f32());
            }
            let pred = self.model.surrogate.predict(&drc_copper, &cond_batch, pool);
            let mut scores = Vec::with_capacity(pool);
            for bi in 0..pool {
                let p_slice = &pred.mean[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
                let (fit, _) = differentiable_rf_fitness(p_slice, goal);
                scores.push(fit + ucb_beta * pred.uncertainty[bi]);
            }
            (probs, pred.mean, scores)
        };

        // Re-evaluate uncertainty cleanly on the final discrete DRC grids
        let mut grids = Vec::with_capacity(pool);
        let mut drc_flat = Vec::with_capacity(pool * hw);
        for bi in 0..pool {
            let g = CopperGrid::from_probs(
                res,
                &final_probs[bi * hw..(bi + 1) * hw],
                0.5,
                &aligned_spec,
            );
            drc_flat.extend_from_slice(&g.to_f32());
            grids.push(g);
        }
        let ens_pred = self.model.surrogate.predict(&drc_flat, &cond_batch, pool);

        let bx = 0.5 * aligned_spec.canvas_w_mm + aligned_spec.board_margin_mm;
        let by_min = -(aligned_spec.feed_len_mm + aligned_spec.board_margin_mm * 0.75);
        let by_max = aligned_spec.canvas_h_mm + aligned_spec.board_margin_mm;
        let board_bounds = [-bx, by_min, bx, by_max];

        let mut proposals = Vec::with_capacity(pool);
        for bi in 0..pool {
            let p_slice = &mean_preds[bi * SURR_OUT_DIM..(bi + 1) * SURR_OUT_DIM];
            let (pred_fit, _) = differentiable_rf_fitness(p_slice, goal);
            let (freqs, s11_db) = decode_surrogate_s11(p_slice, goal);
            let pred_gain = (p_slice[S11_BINS] as f64) * 20.0;
            let grid = grids[bi].clone();
            let copper_rects = grid.merged_rects_mm(&aligned_spec);
            let luau_source = grid.to_luau(&aligned_spec);
            proposals.push(MlProposal {
                copper_grid: grid,
                prob_map: final_probs[bi * hw..(bi + 1) * hw].to_vec(),
                predicted_fitness: pred_fit,
                uncertainty_db: ens_pred.uncertainty[bi],
                acquisition_score: acq_scores[bi],
                pred_s11_freqs_ghz: freqs,
                pred_s11_db: s11_db,
                pred_gain_dbi: pred_gain,
                luau_source,
                copper_rects,
                board_bounds,
            });
        }

        proposals.sort_by(|a, b| b.acquisition_score.total_cmp(&a.acquisition_score));
        proposals
    }

    /// Select the single best novel candidate for the next real GPU/CPU FDTD simulation.
    pub fn propose_next_for_fdtd(&mut self, cfg: &MlSynthConfig) -> MlProposal {
        let progress = (self.iteration as f32 / cfg.max_iterations.max(1) as f32).clamp(0.0, 1.0);
        let ucb_beta = cfg.ucb_beta_start + (cfg.ucb_beta_end - cfg.ucb_beta_start) * progress;

        // Cold-start exploration: first 4 evaluations guarantee diverse canonical physics seeds
        if !self.model.is_pretrained() && self.replay.len() < 4 {
            let mut spec = cfg.spec.clone();
            spec.grid_res = self.model.header.grid_res;
            let grid = CopperGrid::sample_physics_prior(&spec, &mut self.rng, self.replay.len());
            let hash = hash_copper(&grid);
            self.seen_hashes.insert(hash);
            let cond = spec.encode_condition(&cfg.goal);
            let pred = self.model.surrogate.predict(&grid.to_f32(), &cond, 1);
            let (pred_fit, _) = differentiable_rf_fitness(&pred.mean, &cfg.goal);
            let (freqs, s11_db) = decode_surrogate_s11(&pred.mean, &cfg.goal);
            let bx = 0.5 * spec.canvas_w_mm + spec.board_margin_mm;
            let by_min = -(spec.feed_len_mm + spec.board_margin_mm * 0.75);
            let by_max = spec.canvas_h_mm + spec.board_margin_mm;
            return MlProposal {
                prob_map: grid.to_f32(),
                copper_rects: grid.merged_rects_mm(&spec),
                luau_source: grid.to_luau(&spec),
                copper_grid: grid,
                predicted_fitness: pred_fit,
                uncertainty_db: pred.uncertainty[0],
                acquisition_score: pred_fit + ucb_beta * pred.uncertainty[0],
                pred_s11_freqs_ghz: freqs,
                pred_s11_db: s11_db,
                pred_gain_dbi: (pred.mean[S11_BINS] as f64) * 20.0,
                board_bounds: [-bx, by_min, bx, by_max],
            };
        }

        let proposals = self.propose_instant(
            &cfg.spec,
            &cfg.goal,
            cfg.proposal_pool,
            cfg.refine_steps,
            ucb_beta,
        );

        // Pick highest-acquisition candidate not yet simulated
        for p in &proposals {
            let h = hash_copper(&p.copper_grid);
            if !self.seen_hashes.contains(&h) {
                self.seen_hashes.insert(h);
                return p.clone();
            }
        }

        // If all pool members collided with seen designs, perturb the top proposal slightly
        let mut spec = cfg.spec.clone();
        spec.grid_res = self.model.header.grid_res;
        let mut fallback = proposals[0].clone();
        let res = spec.grid_res;
        let bx = self.rng.range_usize(1, (res / 5).max(2));
        let by = self.rng.range_usize(1, (res / 5).max(2));
        let x0 = self.rng.range_usize(0, res - bx + 1);
        let y0 = self.rng.range_usize(0, res - by + 1);
        let val = self.rng.gen_bool(0.5);
        fallback
            .copper_grid
            .fill_rect(x0, y0, x0 + bx, y0 + by, val);
        fallback.copper_grid.repair_drc(&spec);
        fallback.luau_source = fallback.copper_grid.to_luau(&spec);
        fallback.copper_rects = fallback.copper_grid.merged_rects_mm(&spec);
        self.seen_hashes.insert(hash_copper(&fallback.copper_grid));
        fallback
    }

    /// Ingest a true GPU/CPU FDTD result into the replay buffer, compute pre-update surrogate S11
    /// MAE [dB], and perform live **Test-Time Online Adaptation** on the Surrogate Ensemble and
    /// Tandem Generator (strictly respecting the configured RAM cap).
    pub fn ingest_fdtd_and_adapt(&mut self, sample: FdtdSample, cfg: &MlSynthConfig) -> (f32, f32) {
        // 1. Measure real pre-update surrogate S11 MAE [dB] on this unseen FDTD result
        let copper_f32 = sample.unpack_copper_f32();
        let pre_pred = self.model.surrogate.predict(&copper_f32, &sample.cond, 1);
        let mut s11_mae_db = 0.0f32;
        for bi in 0..S11_BINS {
            s11_mae_db += ((pre_pred.mean[bi] - sample.target[bi]).abs()) * 40.0;
        }
        s11_mae_db /= S11_BINS as f32;
        let unc_db = pre_pred.uncertainty[0];

        // 2. Append to bounded replay buffer (FIFO eviction if RAM ceiling approached)
        self.replay.push(sample);
        self.refresh_memory_budget();
        while !self.budget.within_budget() && self.replay.len() > 16 {
            self.replay.remove(0);
            self.refresh_memory_budget();
        }
        self.iteration += 1;

        // 3. Test-Time Online Adaptation of Surrogate Ensemble (prioritizing newest + random replay)
        let n_rep = self.replay.len();
        let batch_sz = n_rep.min(8);
        let opt_surr = AdamWConfig {
            lr: cfg.online_lr,
            weight_decay: 1e-4,
            ..AdamWConfig::default()
        };

        for _ in 0..cfg.online_surrogate_steps {
            let mut copper_b = Vec::with_capacity(
                batch_sz * self.model.header.grid_res * self.model.header.grid_res,
            );
            let mut cond_b = Vec::with_capacity(batch_sz * COND_DIM);
            let mut targ_b = Vec::with_capacity(batch_sz * SURR_OUT_DIM);

            // Always include the newest FDTD observation for immediate loopback feedback!
            let newest = &self.replay[n_rep - 1];
            copper_b.extend_from_slice(&newest.unpack_copper_f32());
            cond_b.extend_from_slice(&newest.cond);
            targ_b.extend_from_slice(&newest.target);

            for _ in 1..batch_sz {
                let idx = self.rng.range_usize(0, n_rep);
                let s = &self.replay[idx];
                copper_b.extend_from_slice(&s.unpack_copper_f32());
                cond_b.extend_from_slice(&s.cond);
                targ_b.extend_from_slice(&s.target);
            }
            let _ = self
                .model
                .surrogate
                .train_step(&copper_b, &cond_b, &targ_b, batch_sz, opt_surr);
            self.total_online_steps += 1;
        }

        // 4. Online Tandem Generator Adaptation (distill from top-fitness replay elites + Tandem RF gradient)
        let opt_gen = AdamWConfig {
            lr: cfg.online_lr * 0.6,
            weight_decay: 1e-4,
            ..AdamWConfig::default()
        };
        if n_rep >= 2 {
            for st in 0..cfg.online_generator_steps {
                if st % 2 == 0 {
                    // Elite supervised distillation
                    let eb = n_rep.min(4);
                    let mut cond_b = Vec::with_capacity(eb * COND_DIM);
                    let mut cop_b = Vec::with_capacity(
                        eb * self.model.header.grid_res * self.model.header.grid_res,
                    );
                    for _ in 0..eb {
                        let idx = self.pick_elite_replay_idx();
                        cond_b.extend_from_slice(&self.replay[idx].cond);
                        cop_b.extend_from_slice(&self.replay[idx].unpack_copper_f32());
                    }
                    let _ = self.model.generator.train_supervised_batch(
                        &cond_b,
                        &cop_b,
                        eb,
                        cfg.spec.symmetry,
                        &mut self.rng,
                        opt_gen,
                    );
                } else if n_rep >= 4 || self.model.is_pretrained() {
                    // Tandem physics gradient step through frozen surrogate ensemble
                    let tb = 2usize;
                    let cond = cfg.spec.encode_condition(&cfg.goal);
                    let mut cond_b = Vec::with_capacity(tb * COND_DIM);
                    let mut goals = Vec::with_capacity(tb);
                    for _ in 0..tb {
                        cond_b.extend_from_slice(&cond);
                        goals.push(cfg.goal.clone());
                    }
                    let _ = self.model.generator.train_tandem_step(
                        &mut self.model.surrogate,
                        &cond_b,
                        &goals,
                        cfg.spec.symmetry,
                        0.75,
                        (cfg.goal.w_smooth as f32).max(0.03),
                        &mut self.rng,
                        opt_gen,
                    );
                }
            }
        }

        self.model.header.trained_samples = self.model.header.trained_samples.saturating_add(1);
        self.model.header.val_s11_mae_db = if self.model.header.val_s11_mae_db <= 0.0 {
            s11_mae_db
        } else {
            0.85 * self.model.header.val_s11_mae_db + 0.15 * s11_mae_db
        };
        self.refresh_memory_budget();
        (s11_mae_db, unc_db)
    }

    fn pick_elite_replay_idx(&mut self) -> usize {
        let mut order: Vec<usize> = (0..self.replay.len()).collect();
        order.sort_by(|&a, &b| self.replay[b].fitness.total_cmp(&self.replay[a].fitness));
        let top_k = (order.len() / 3).clamp(1, 6).min(order.len());
        order[self.rng.range_usize(0, top_k)]
    }
}

/// Insert a candidate into the top-`max_len` Hall of Fame (sorted descending by fitness,
/// prioritizing FDTD-verified records over unverified 1-shot previews).
pub fn update_ml_hall_of_fame(
    hof: &mut Vec<MlCandidateRecord>,
    record: MlCandidateRecord,
    max_len: usize,
) {
    hof.push(record);
    hof.sort_by(|a, b| {
        b.fdtd_verified
            .cmp(&a.fdtd_verified)
            .then_with(|| b.metrics.fitness.total_cmp(&a.metrics.fitness))
    });
    hof.truncate(max_len);
}

fn hash_copper(grid: &CopperGrid) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in grid.pack_bits() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
