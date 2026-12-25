//! Offline Generalized GPU FDTD Dataset Generator & Pre-Trainer CLI (`gpuems-train`).
//!
//! Produces the finished generalized `.gpuml` model blob used by the GPUEMS `SYNTHESIS` workspace:
//!
//! ```bash
//! # 1. Generate generalized dimensionless 32x32 FDTD training data on CUDA/WGPU/CPU:
//! cargo run --release -p gpuems-ml --bin gpuems-train -- generate \
//!     --samples 2000 --backend cuda --out data/generalized_32x32.gpuds
//!
//! # 2. Train the 4x Surrogate Ensemble + Conditional Tandem Inverse Generator into a .gpuml blob:
//! cargo run --release -p gpuems-ml --bin gpuems-train -- train \
//!     --data data/generalized_32x32.gpuds --epochs 40 --out assets/models/antenna_32x32_v1.gpuml
//!
//! # 3. Benchmark the finished .gpuml blob (1-shot latency + live 10-step FDTD loopback):
//! cargo run --release -p gpuems-ml --bin gpuems-train -- eval \
//!     --model assets/models/antenna_32x32_v1.gpuml --freq 5.8 --steps 8 --backend cuda
//! ```

use std::env;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use gpuems_core::BackendChoice;
use gpuems_evo::{FitnessGoal, coarsen_scene, evaluate_scene};
use gpuems_ml::{
    AdamWConfig, AntennaMlModel, BlobPrecision, COND_DIM, CopperGrid, DEFAULT_GRID_RES,
    DatasetWriter, FdtdSample, MlLoopbackEngine, MlRng, MlSynthConfig, PlanarAntennaSpec, S11_BINS,
    SURR_OUT_DIM, SymmetryMode, encode_fdtd_target, load_dataset, sample_generalized_spec,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "generate" => run_generate(&args[1..]),
        "train" => run_train(&args[1..]),
        "eval" => run_eval(&args[1..]),
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!(
        "gpuems-train — Offline Generalized Antenna ML Dataset Generator & Pre-Trainer\n\
         \n\
         Subcommands:\n\
         \x20 generate  --samples N [--res 32] [--backend cuda|wgpu|cpu] [--seed 42] --out PATH.gpuds\n\
         \x20 train     --data PATH.gpuds [--epochs 35] [--batch 16] [--lr 1.5e-3] [--width 1.0]\n\
         \x20           [--ensemble 4] [--tandem-epochs 12] [--precision fp16|fp32] --out PATH.gpuml\n\
         \x20 eval      --model PATH.gpuml [--freq 5.8] [--eps-r 3.0] [--h-mm 0.76] [--steps 8] [--backend cuda|wgpu|cpu]"
    );
}

fn get_arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn parse_backend(s: &str) -> BackendChoice {
    match s.to_ascii_lowercase().as_str() {
        "cuda" => BackendChoice::Cuda,
        "wgpu" => BackendChoice::Wgpu,
        "rocm" => BackendChoice::Rocm,
        _ => BackendChoice::Cpu,
    }
}

fn run_generate(args: &[String]) {
    let samples: usize = get_arg(args, "--samples")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    let grid_res: usize = get_arg(args, "--res")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_GRID_RES);
    let backend = parse_backend(get_arg(args, "--backend").unwrap_or("cuda"));
    let seed: u64 = get_arg(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2026);
    let out_path = PathBuf::from(get_arg(args, "--out").unwrap_or("data/generalized_32x32.gpuds"));

    println!(
        "[gpuems-train] Generating {samples} generalized {grid_res}x{grid_res} FDTD samples on {} -> {}",
        backend.label(),
        out_path.display()
    );

    let mut writer = DatasetWriter::create(&out_path, grid_res).expect("create dataset");
    let mut rng = MlRng::from_seed(seed);
    let cancel = AtomicBool::new(false);
    let t_start = Instant::now();

    for i in 0..samples {
        let (spec, goal) = sample_generalized_spec(&mut rng, grid_res);
        let grid = CopperGrid::sample_physics_prior(&spec, &mut rng, i);
        let luau = grid.to_luau(&spec);
        let eval = match gpuems_lua::eval_scene_named(&luau, "train_gen.luau") {
            Ok(e) => e,
            Err(e) => {
                eprintln!("  skip #{i}: luau error: {e}");
                continue;
            }
        };
        let coarse = coarsen_scene(&eval.scene, 1.35, 9_000, -24.0);
        let res = match evaluate_scene(
            &coarse,
            backend,
            &goal,
            grid.perimeter_roughness(),
            false,
            &cancel,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  skip #{i}: FDTD error: {e}");
                continue;
            }
        };

        let cond = spec.encode_condition(&goal);
        let target = encode_fdtd_target(&goal, res.sparam.as_ref(), &res.metrics);
        let sample = FdtdSample::new(&grid, cond, target, res.metrics.fitness as f32);
        writer.append(&sample).expect("append sample");

        if (i + 1) % 10 == 0 || i + 1 == samples {
            let elapsed = t_start.elapsed().as_secs_f64();
            let rate = (i + 1) as f64 / elapsed.max(1e-3);
            let eta_s = (samples - (i + 1)) as f64 / rate.max(1e-6);
            println!(
                "  [{:>5}/{samples}] f0={:>5.2}G er={:>4.1} | S11={:>6.2} dB | D={:>5.2} dBi | Fit={:>5.1} | {:.2} samp/s | ETA {:.0}s",
                i + 1,
                spec.f0_ghz,
                spec.eps_r,
                res.metrics.worst_inband_s11_db,
                res.metrics.target_dbi,
                res.metrics.fitness,
                rate,
                eta_s
            );
        }
    }
    writer.flush().expect("flush dataset");
    println!(
        "[gpuems-train] Done! Wrote {} samples in {:.1}s -> {}",
        writer.count(),
        t_start.elapsed().as_secs_f64(),
        out_path.display()
    );
}

fn run_train(args: &[String]) {
    let data_path =
        PathBuf::from(get_arg(args, "--data").unwrap_or("data/generalized_32x32.gpuds"));
    let epochs: usize = get_arg(args, "--epochs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(35);
    let tandem_epochs: usize = get_arg(args, "--tandem-epochs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let batch_size: usize = get_arg(args, "--batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let lr: f32 = get_arg(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5e-3);
    let width: f32 = get_arg(args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let ensemble_size: usize = get_arg(args, "--ensemble")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let precision = match get_arg(args, "--precision").unwrap_or("fp16") {
        "fp32" => BlobPrecision::Fp32,
        _ => BlobPrecision::Fp16,
    };
    let out_path =
        PathBuf::from(get_arg(args, "--out").unwrap_or("assets/models/antenna_32x32_v1.gpuml"));

    let (grid_res, mut samples) = load_dataset(&data_path).expect("load dataset");
    assert!(
        samples.len() >= 10,
        "dataset needs at least 10 samples (found {})",
        samples.len()
    );

    let mut rng = MlRng::from_seed(777);
    rng.shuffle(&mut samples);
    let n_val = (samples.len() / 10).max(2);
    let n_train = samples.len() - n_val;
    let (train_set, val_set) = samples.split_at(n_train);

    let mut model = AntennaMlModel::new_fresh(
        format!("gpuems_generalized_{grid_res}x{grid_res}_v1"),
        grid_res,
        ensemble_size,
        width,
        2026,
    );

    println!(
        "[gpuems-train] Training {} ({grid_res}x{grid_res}, M={ensemble_size}, width={width:.2}, {:.2}M params, {:.1} MB weights)",
        model.header.name,
        model.total_params() as f64 / 1e6,
        model.weights_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!("[gpuems-train] Dataset: {n_train} train / {n_val} val samples");

    // Stage 1: Train 4-member Forward Physics Surrogate Ensemble
    let hw = grid_res * grid_res;
    let mut order: Vec<usize> = (0..n_train).collect();
    let t0 = Instant::now();
    let mut best_val_s11 = f32::INFINITY;
    let mut last_val_gain = 0.0f32;

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let cos_mult = 0.1
            + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * ep as f32 / epochs.max(1) as f32).cos());
        let opt = AdamWConfig {
            lr: lr * cos_mult,
            ..AdamWConfig::default()
        };

        let mut ep_loss = 0.0f32;
        let mut ep_mae = 0.0f32;
        let mut steps = 0usize;

        for chunk in order.chunks(batch_size) {
            let bs = chunk.len();
            let mut copper_b = Vec::with_capacity(bs * hw);
            let mut cond_b = Vec::with_capacity(bs * COND_DIM);
            let mut targ_b = Vec::with_capacity(bs * SURR_OUT_DIM);
            for &idx in chunk {
                copper_b.extend_from_slice(&train_set[idx].unpack_copper_f32());
                cond_b.extend_from_slice(&train_set[idx].cond);
                targ_b.extend_from_slice(&train_set[idx].target);
            }
            let (l, m) = model
                .surrogate
                .train_step(&copper_b, &cond_b, &targ_b, bs, opt);
            ep_loss += l;
            ep_mae += m;
            steps += 1;
        }

        // Validation accuracy
        let (val_s11_mae, val_gain_mae) = eval_surrogate_val(&model, val_set);
        best_val_s11 = best_val_s11.min(val_s11_mae);
        last_val_gain = val_gain_mae;

        if (ep + 1) % 5 == 0 || ep == 0 || ep + 1 == epochs {
            println!(
                "  [Surrogate Ep {:>3}/{epochs}] train_loss={:.4} train_S11_MAE={:.2} dB | val_S11_MAE={:.2} dB val_Gain_MAE={:.2} dBi ({:.1}s)",
                ep + 1,
                ep_loss / steps.max(1) as f32,
                ep_mae / steps.max(1) as f32,
                val_s11_mae,
                val_gain_mae,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Stage 2: Train Conditional Tandem Inverse Generator (top-35% elite BCE + Tandem surrogate gradients)
    let mut elite_indices: Vec<usize> = (0..n_train).collect();
    elite_indices.sort_by(|&a, &b| train_set[b].fitness.total_cmp(&train_set[a].fitness));
    elite_indices.truncate((n_train * 35 / 100).max(4));
    println!(
        "[gpuems-train] Stage 2: Training Tandem Inverse Generator ({tandem_epochs} epochs, {} elite anchors)...",
        elite_indices.len()
    );

    for ep in 0..tandem_epochs {
        rng.shuffle(&mut elite_indices);
        let opt_g = AdamWConfig {
            lr: lr * 0.75 * (1.0 - 0.6 * ep as f32 / tandem_epochs.max(1) as f32),
            ..AdamWConfig::default()
        };
        let mut bce_sum = 0.0f32;
        let mut tandem_fit_sum = 0.0f32;
        let mut n_steps = 0usize;

        for chunk in elite_indices.chunks(batch_size.min(8)) {
            let bs = chunk.len();
            let mut cond_b = Vec::with_capacity(bs * COND_DIM);
            let mut cop_b = Vec::with_capacity(bs * hw);
            let mut goals = Vec::with_capacity(bs);
            for &idx in chunk {
                cond_b.extend_from_slice(&train_set[idx].cond);
                cop_b.extend_from_slice(&train_set[idx].unpack_copper_f32());
                goals.push(FitnessGoal::for_center_ghz(5.8));
            }
            let bce = model.generator.train_supervised_batch(
                &cond_b,
                &cop_b,
                bs,
                SymmetryMode::MirrorX,
                &mut rng,
                opt_g,
            );
            let tfit = model.generator.train_tandem_step(
                &mut model.surrogate,
                &cond_b,
                &goals,
                SymmetryMode::MirrorX,
                0.85 - 0.35 * (ep as f32 / tandem_epochs.max(1) as f32),
                0.08,
                &mut rng,
                opt_g,
            );
            bce_sum += bce;
            tandem_fit_sum += tfit;
            n_steps += 1;
        }
        println!(
            "  [Generator Ep {:>2}/{tandem_epochs}] elite_BCE={:.4} | tandem_pred_fit={:.2}",
            ep + 1,
            bce_sum / n_steps.max(1) as f32,
            tandem_fit_sum / n_steps.max(1) as f32
        );
    }

    model.header.trained_samples = samples.len();
    model.header.val_s11_mae_db = best_val_s11;
    model.header.val_gain_mae_dbi = last_val_gain;
    model.drop_optimizer_state();
    model
        .save_blob(&out_path, precision)
        .expect("save .gpuml blob");

    let size_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    println!(
        "[gpuems-train] Saved finished generalized model blob -> {} ({size_mb:.2} MB, val S11 MAE={best_val_s11:.2} dB)",
        out_path.display()
    );
}

fn eval_surrogate_val(model: &AntennaMlModel, val_set: &[FdtdSample]) -> (f32, f32) {
    let n = val_set.len();
    let hw = model.header.grid_res * model.header.grid_res;
    let mut copper_b = Vec::with_capacity(n * hw);
    let mut cond_b = Vec::with_capacity(n * COND_DIM);
    for s in val_set {
        copper_b.extend_from_slice(&s.unpack_copper_f32());
        cond_b.extend_from_slice(&s.cond);
    }
    let pred = model.surrogate.predict(&copper_b, &cond_b, n);
    let mut s11_err = 0.0f64;
    let mut gain_err = 0.0f64;
    for (bi, s) in val_set.iter().enumerate() {
        let off = bi * SURR_OUT_DIM;
        for k in 0..S11_BINS {
            s11_err += ((pred.mean[off + k] - s.target[k]).abs() * 40.0) as f64;
        }
        gain_err += ((pred.mean[off + S11_BINS] - s.target[S11_BINS]).abs() * 20.0) as f64;
    }
    (
        (s11_err / (n * S11_BINS).max(1) as f64) as f32,
        (gain_err / n.max(1) as f64) as f32,
    )
}

fn run_eval(args: &[String]) {
    let model_path = get_arg(args, "--model").map(PathBuf::from);
    let freq: f64 = get_arg(args, "--freq")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5.8);
    let eps_r: f64 = get_arg(args, "--eps-r")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let h_mm: f64 = get_arg(args, "--h-mm")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.76);
    let steps: usize = get_arg(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let backend = parse_backend(get_arg(args, "--backend").unwrap_or("cuda"));

    let cfg = MlSynthConfig {
        backend,
        model_blob_path: model_path,
        spec: PlanarAntennaSpec::for_frequency(freq, eps_r, h_mm),
        goal: FitnessGoal::for_center_ghz(freq),
        max_iterations: steps,
        ..MlSynthConfig::default()
    };

    let (mut eng, note) = MlLoopbackEngine::from_config(&cfg);
    println!("[gpuems-eval] {note}");
    println!(
        "[gpuems-eval] Target: {freq:.2} GHz, eps_r={eps_r:.2}, h={h_mm:.2} mm | RAM={:.1}/{:.0} MB",
        eng.budget.total_mb(),
        eng.budget.max_mb()
    );

    let t_inst = Instant::now();
    let instant = eng.propose_instant(&cfg.spec, &cfg.goal, 8, cfg.refine_steps, 0.25);
    println!(
        "[gpuems-eval] 1-Shot Instant Inference ({} proposals): {:.1} ms | top pred_fit={:.2} unc={:.2} dB",
        instant.len(),
        t_inst.elapsed().as_secs_f64() * 1e3,
        instant[0].predicted_fitness,
        instant[0].uncertainty_db
    );

    let cancel = AtomicBool::new(false);
    let mut best_fit = f64::NEG_INFINITY;
    for it in 0..steps {
        let prop = eng.propose_next_for_fdtd(&cfg);
        let eval = gpuems_lua::eval_scene_named(&prop.luau_source, "ml_eval").expect("luau");
        let coarse = coarsen_scene(&eval.scene, 1.35, 9_000, -25.0);
        let res = evaluate_scene(
            &coarse,
            backend,
            &cfg.goal,
            prop.copper_grid.perimeter_roughness(),
            false,
            &cancel,
        )
        .expect("FDTD eval");
        let cond = cfg.spec.encode_condition(&cfg.goal);
        let target = encode_fdtd_target(&cfg.goal, res.sparam.as_ref(), &res.metrics);
        let sample = FdtdSample::new(&prop.copper_grid, cond, target, res.metrics.fitness as f32);
        let (mae_db, unc_db) = eng.ingest_fdtd_and_adapt(sample, &cfg);
        best_fit = best_fit.max(res.metrics.fitness);
        println!(
            "  Iter {:>2}/{steps}: Fit={:>6.2} (best={:>6.2}) | S11={:>6.2} dB (f={:.3}G) | D={:>5.2} dBi | SurrMAE={:.2} dB Unc={:.2} dB | RAM={:.1} MB",
            it + 1,
            res.metrics.fitness,
            best_fit,
            res.metrics.worst_inband_s11_db,
            res.metrics.f_res_ghz,
            res.metrics.target_dbi,
            mae_db,
            unc_db,
            eng.budget.total_mb(),
        );
    }
}
