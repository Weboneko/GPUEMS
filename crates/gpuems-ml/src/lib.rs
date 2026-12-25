//! Clean-room Apache-2.0 In-House ML Antenna Synthesis & FDTD Loopback Engine (`gpuems-ml`).
//!
//! Combines:
//! - A pure-Rust Rayon-parallel neural network engine (`nn`) with exact analytical backprop,
//!   AdamW, `fp16` weight compression, and strict memory budget tracking (`<= 2 GB`).
//! - Scale-invariant dimensionless physics conditioning (`physics`) so a single generalized
//!   `.gpuml` blob operates from ~0.4 GHz to 77 GHz across arbitrary PCB substrates.
//! - A 4-member Deep Ensemble CoordConv + FiLM Forward Physics Surrogate (`surrogate`) predicting
//!   64-bin broadband `S11(f)` + far-field directivity/F-B/SLL with epistemic uncertainty.
//! - A Conditional Tandem Inverse Generator (`generator`) with differentiable UCB logit refinement.
//! - Closed-loop FDTD Test-Time Adaptation (`loopback`) and offline GPU pre-trainer (`gpuems-train`).

pub mod blob;
pub mod generator;
pub mod gpu_ops;
pub mod loopback;
pub mod nn;
pub mod physics;
pub mod surrogate;

pub use blob::{
    AntennaMlModel, BlobPrecision, DatasetWriter, FLAG_HAS_FARFIELD, FLAG_HAS_S11,
    FLAG_IS_NATIVE_FDTD, FdtdSample, ModelBlobHeader, load_dataset,
};
pub use generator::{TandemGenerator, refine_logits_with_surrogate};
pub use gpu_ops::{active_ml_backend, set_ml_backend};
pub use loopback::{
    MlCandidateRecord, MlIterationStats, MlLoopbackEngine, MlProposal, MlSynthConfig,
    update_ml_hall_of_fame,
};
pub use nn::{AdamWConfig, MemoryBudget, MlRng};
pub use physics::{
    COND_DIM, CopperGrid, DEFAULT_GRID_RES, LATENT_DIM, PlanarAntennaSpec, S11_BINS, SURR_OUT_DIM,
    SymmetryMode, decode_dimensionless_goal, decode_surrogate_s11, differentiable_rf_fitness,
    encode_fdtd_target, sample_generalized_spec,
};
pub use surrogate::{EnsemblePrediction, ForwardSurrogate, SurrogateEnsemble};

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use gpuems_core::BackendChoice;
    use gpuems_evo::{coarsen_scene, evaluate_scene};

    use super::*;

    #[test]
    fn cpu_end_to_end_ml_instant_and_loopback_cycle() {
        let cfg = MlSynthConfig {
            backend: BackendChoice::Cpu,
            model_blob_path: None,
            proposal_pool: 4,
            refine_steps: 4,
            online_surrogate_steps: 2,
            online_generator_steps: 2,
            ..MlSynthConfig::default()
        };

        let (mut eng, _note) = MlLoopbackEngine::from_config(&cfg);
        assert!(eng.budget.within_budget());
        assert!(
            eng.budget.total_mb() < 200.0,
            "32x32 model should use well under 200 MB, got {:.1} MB",
            eng.budget.total_mb()
        );

        // 1. Instant 1-shot proposals work without FDTD
        let instant = eng.propose_instant(&cfg.spec, &cfg.goal, 4, 2, 0.3);
        assert_eq!(instant.len(), 4);
        assert_eq!(instant[0].copper_grid.res, 32);

        // 2. Closed-loop FDTD evaluation -> online test-time adaptation
        let prop = eng.propose_next_for_fdtd(&cfg);
        let eval = gpuems_lua::eval_scene_named(&prop.luau_source, "ml_e2e_test").unwrap();
        let coarse = coarsen_scene(&eval.scene, 2.8, 350, -14.0);
        let cancel = AtomicBool::new(false);
        let res = evaluate_scene(
            &coarse,
            BackendChoice::Cpu,
            &cfg.goal,
            prop.copper_grid.perimeter_roughness(),
            false,
            &cancel,
        )
        .expect("CPU FDTD eval must succeed");

        let cond = cfg.spec.encode_condition(&cfg.goal);
        let target = encode_fdtd_target(&cfg.goal, res.sparam.as_ref(), &res.metrics);
        let sample = FdtdSample::new(&prop.copper_grid, cond, target, res.metrics.fitness as f32);
        let (mae_db, unc_db) = eng.ingest_fdtd_and_adapt(sample, &cfg);
        assert!(mae_db.is_finite());
        assert!(unc_db.is_finite());
        assert_eq!(eng.replay.len(), 1);
        assert!(eng.budget.within_budget());
    }
}
