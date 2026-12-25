//! Offline Generalized GPU FDTD Dataset Generator, Pre-Trainer & Live HTML Monitor CLI (`gpuems-train`).
//!
//! Produces the finished generalized `.gpuml` model blob used by the GPUEMS `SYNTHESIS` workspace
//! and writes a live self-updating `training_status.html` dashboard (`#212121` / `#ffab40` / `0px`):
//!
//! ```bash
//! # Full end-to-end pipeline (generate FDTD dataset -> train .gpuml -> eval + live HTML status):
//! cargo run --release -p gpuems-ml --bin gpuems-train -- pipeline \
//!     --samples 1500 --backend cuda --epochs 50 --tandem-epochs 18 --width 1.5 \
//!     --data data/generalized_32x32.gpuds --out assets/models/antenna_32x32_v1.gpuml \
//!     --status-dir data
//! ```

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gpuems_core::BackendChoice;
use gpuems_evo::{FitnessGoal, coarsen_scene, evaluate_scene};
use gpuems_ml::{
    AdamWConfig, AntennaMlModel, BlobPrecision, COND_DIM, CopperGrid, DEFAULT_GRID_RES,
    DatasetWriter, FLAG_HAS_FARFIELD, FLAG_HAS_S11, FdtdSample, MlLoopbackEngine, MlRng,
    MlSynthConfig, PlanarAntennaSpec, S11_BINS, SURR_OUT_DIM, SymmetryMode,
    decode_dimensionless_goal, encode_fdtd_target, load_dataset, sample_generalized_spec,
    set_ml_backend,
};
use serde::Serialize;

const DASHBOARD_HTML: &str = include_str!("training_status.html");

#[derive(Debug, Clone, Serialize)]
struct SampleSnapshot {
    f0_ghz: f64,
    eps_r: f64,
    h_mm: f64,
    s11_db: f64,
    gain_dbi: f64,
    fitness: f64,
    copper_bits_str: String,
}

#[derive(Debug, Clone, Serialize)]
struct SamplePoint {
    idx: usize,
    s11_db: f64,
    fitness: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SurrogateEpochPoint {
    epoch: usize,
    train_loss: f32,
    train_s11_mae: f32,
    val_s11_mae: f32,
    val_gain_mae: f32,
}

#[derive(Debug, Clone, Serialize)]
struct GeneratorEpochPoint {
    epoch: usize,
    elite_bce: f32,
    tandem_fit: f32,
}

#[derive(Debug, Clone, Serialize)]
struct LogEntry {
    step: String,
    phase: String,
    detail: String,
    elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize)]
struct TrainingStatus {
    phase: String,
    backend: String,
    grid_res: usize,
    progress_pct: f64,
    elapsed_secs: f64,
    eta_secs: f64,
    status_message: String,
    updated_at: String,
    samples_done: usize,
    samples_target: usize,
    samples_per_sec: f64,
    val_s11_mae_db: f32,
    val_gain_mae_dbi: f32,
    total_params: usize,
    blob_path: String,
    blob_size_mb: f64,
    latest_sample: Option<SampleSnapshot>,
    best_sample: Option<SampleSnapshot>,
    sample_history: Vec<SamplePoint>,
    surrogate_epochs: Vec<SurrogateEpochPoint>,
    generator_epochs: Vec<GeneratorEpochPoint>,
    recent_logs: Vec<LogEntry>,
}

struct StatusTracker {
    dir: PathBuf,
    start: Instant,
    state: TrainingStatus,
}

impl StatusTracker {
    fn new(
        dir: PathBuf,
        backend: &str,
        grid_res: usize,
        samples_target: usize,
        blob_path: &Path,
    ) -> Self {
        let _ = fs::create_dir_all(&dir);
        let html_path = dir.join("training_status.html");
        let _ = fs::write(&html_path, DASHBOARD_HTML);
        let mut tracker = Self {
            dir,
            start: Instant::now(),
            state: TrainingStatus {
                phase: "starting".into(),
                backend: backend.into(),
                grid_res,
                progress_pct: 0.0,
                elapsed_secs: 0.0,
                eta_secs: -1.0,
                status_message: "Initializing GPUEMS-ML training pipeline...".into(),
                updated_at: utc_timestamp_short(),
                samples_done: 0,
                samples_target,
                samples_per_sec: 0.0,
                val_s11_mae_db: 0.0,
                val_gain_mae_dbi: 0.0,
                total_params: 0,
                blob_path: blob_path.display().to_string(),
                blob_size_mb: 0.0,
                latest_sample: None,
                best_sample: None,
                sample_history: Vec::new(),
                surrogate_epochs: Vec::new(),
                generator_epochs: Vec::new(),
                recent_logs: Vec::new(),
            },
        };
        tracker.flush();
        tracker
    }

    fn push_log(
        &mut self,
        step: impl Into<String>,
        phase: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.state.recent_logs.push(LogEntry {
            step: step.into(),
            phase: phase.into(),
            detail: detail.into(),
            elapsed_secs: self.start.elapsed().as_secs_f64(),
        });
        if self.state.recent_logs.len() > 64 {
            self.state.recent_logs.remove(0);
        }
    }

    fn flush(&mut self) {
        self.state.elapsed_secs = self.start.elapsed().as_secs_f64();
        self.state.updated_at = utc_timestamp_short();
        if let Ok(json) = serde_json::to_string(&self.state) {
            let tmp_json = self.dir.join("training_status.json.tmp");
            let dst_json = self.dir.join("training_status.json");
            if fs::write(&tmp_json, &json).is_ok() {
                let _ = fs::rename(&tmp_json, &dst_json);
            }
            // Also write JS wrapper so opening training_status.html over `file://` updates with zero CORS issues
            let js = format!("window.GPUEMS_TRAIN_STATUS = {json};\n");
            let tmp_js = self.dir.join("training_status.js.tmp");
            let dst_js = self.dir.join("training_status.js");
            if fs::write(&tmp_js, js).is_ok() {
                let _ = fs::rename(&tmp_js, &dst_js);
            }
        }
    }
}

fn utc_timestamp_short() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let h = (secs / 3600) % 24;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02} UTC")
}

fn copper_bits_string(g: &CopperGrid) -> String {
    g.cells.iter().map(|&c| if c { '1' } else { '0' }).collect()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "pipeline" => run_pipeline(&args[1..]),
        "generate" => {
            let status_dir = PathBuf::from(get_arg(&args[1..], "--status-dir").unwrap_or("data"));
            let samples: usize = get_arg(&args[1..], "--samples")
                .and_then(|s| s.parse().ok())
                .unwrap_or(500);
            let res: usize = get_arg(&args[1..], "--res")
                .and_then(|s| s.parse().ok())
                .unwrap_or(DEFAULT_GRID_RES);
            let backend = parse_backend(get_arg(&args[1..], "--backend").unwrap_or("cuda"));
            let mut tracker = StatusTracker::new(
                status_dir,
                backend.label(),
                res,
                samples,
                Path::new("assets/models/antenna_32x32_v1.gpuml"),
            );
            run_generate(&args[1..], &mut tracker, 0.0, 100.0);
            tracker.state.phase = "done".into();
            tracker.state.progress_pct = 100.0;
            tracker.state.eta_secs = 0.0;
            tracker.flush();
        }
        "train" => {
            let status_dir = PathBuf::from(get_arg(&args[1..], "--status-dir").unwrap_or("data"));
            let out_path = PathBuf::from(
                get_arg(&args[1..], "--out").unwrap_or("assets/models/antenna_32x32_v1.gpuml"),
            );
            let train_backend =
                parse_backend(get_arg(&args[1..], "--train-backend").unwrap_or("cuda"));
            let resolved = set_ml_backend(train_backend);
            println!(
                "[gpuems-train] Neural compute backend: CubeCL {}",
                resolved.label()
            );
            let mut tracker = StatusTracker::new(
                status_dir,
                &format!("CubeCL {}", resolved.label()),
                DEFAULT_GRID_RES,
                0,
                &out_path,
            );
            run_train(&args[1..], &mut tracker, 0.0, 100.0);
            tracker.state.phase = "done".into();
            tracker.state.progress_pct = 100.0;
            tracker.state.eta_secs = 0.0;
            tracker.flush();
        }
        "calibrate" => run_calibrate(&args[1..]),
        "eval" => run_eval(&args[1..], None),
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
         \x20 pipeline  --samples N [--res 32] [--backend cuda|wgpu|cpu] [--epochs 50] [--tandem-epochs 18]\n\
         \x20           [--width 1.5] [--ensemble 4] [--data data/generalized_32x32.gpuds]\n\
         \x20           [--out assets/models/antenna_32x32_v1.gpuml] [--status-dir data]\n\
         \x20 generate  --samples N [--res 32] [--backend cuda|wgpu|cpu] [--seed 2026] --out PATH.gpuds\n\
         \x20 train     --data PATH.gpuds [--data PATH2.gpuds ...] [--resume-model BASE.gpuml]\n\
         \x20           [--epochs 40] [--batch 16] [--lr 1.5e-3] [--width 1.5] [--native-weight 2.5]\n\
         \x20           [--ensemble 4] [--tandem-epochs 15] [--precision fp16|fp32] --out PATH.gpuml\n\
         \x20 calibrate --base-model BASE.gpuml --samples N [--backend cuda|wgpu|cpu]\n\
         \x20           [--extra-data PATH.gpuds ...] [--out assets/models/antenna_32x32_v1.gpuml]\n\
         \x20 eval      --model PATH.gpuml [--freq 5.8] [--eps-r 3.0] [--h-mm 0.76] [--steps 8] [--backend cuda|wgpu|cpu]"
    );
}

fn get_arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn get_all_args<'a>(args: &'a [String], flag: &str) -> Vec<&'a str> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].as_str())
        .collect()
}

fn parse_backend(s: &str) -> BackendChoice {
    match s.to_ascii_lowercase().as_str() {
        "cuda" => BackendChoice::Cuda,
        "wgpu" => BackendChoice::Wgpu,
        "rocm" => BackendChoice::Rocm,
        _ => BackendChoice::Cpu,
    }
}

fn run_pipeline(args: &[String]) {
    let samples: usize = get_arg(args, "--samples")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1500);
    let grid_res: usize = get_arg(args, "--res")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_GRID_RES);
    let backend = parse_backend(get_arg(args, "--backend").unwrap_or("cuda"));
    let data_path = get_arg(args, "--data").unwrap_or("data/generalized_32x32.gpuds");
    let out_path = get_arg(args, "--out").unwrap_or("assets/models/antenna_32x32_v1.gpuml");
    let status_dir = PathBuf::from(get_arg(args, "--status-dir").unwrap_or("data"));

    let mut tracker = StatusTracker::new(
        status_dir.clone(),
        backend.label(),
        grid_res,
        samples,
        Path::new(out_path),
    );
    println!(
        "[gpuems-train] Live HTML dashboard -> {}",
        status_dir.join("training_status.html").display()
    );

    // 1. Generate FDTD dataset (0% -> 82%)
    let mut gen_args = args.to_vec();
    gen_args.push("--out".into());
    gen_args.push(data_path.into());
    run_generate(&gen_args, &mut tracker, 0.0, 82.0);

    // 2. Train Surrogate Ensemble + Tandem Generator (82% -> 96%)
    let mut train_args = args.to_vec();
    train_args.push("--data".into());
    train_args.push(data_path.into());
    train_args.push("--out".into());
    train_args.push(out_path.into());
    run_train(&train_args, &mut tracker, 82.0, 96.0);

    // 3. Final Verification Benchmark on 5.8 GHz (96% -> 100%)
    tracker.state.phase = "evaluating".into();
    tracker.state.status_message =
        "Running final 5.8 GHz CUDA loopback benchmark on finished .gpuml blob...".into();
    tracker.flush();
    let eval_args = vec![
        "--model".into(),
        out_path.into(),
        "--freq".into(),
        "5.8".into(),
        "--steps".into(),
        "5".into(),
        "--backend".into(),
        backend.label().to_ascii_lowercase(),
    ];
    run_eval(&eval_args, Some(&mut tracker));

    tracker.state.phase = "done".into();
    tracker.state.progress_pct = 100.0;
    tracker.state.eta_secs = 0.0;
    tracker.state.status_message = format!(
        "COMPLETE! Finished generalized model blob saved to {out_path} ({:.2} MB fp16, Val S11 MAE {:.2} dB).",
        tracker.state.blob_size_mb, tracker.state.val_s11_mae_db
    );
    tracker.push_log("DONE", "complete", tracker.state.status_message.clone());
    tracker.flush();
}

fn run_generate(args: &[String], tracker: &mut StatusTracker, pct_lo: f64, pct_hi: f64) {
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
    // Take the LAST `--out` value if pipeline appended one
    let out_str = args
        .windows(2)
        .rev()
        .find(|w| w[0] == "--out")
        .map(|w| w[1].as_str())
        .unwrap_or("data/generalized_32x32.gpuds");
    let out_path = PathBuf::from(out_str);

    println!(
        "[gpuems-train] Generating {samples} generalized {grid_res}x{grid_res} FDTD samples on {} -> {}",
        backend.label(),
        out_path.display()
    );
    tracker.state.phase = "generating".into();
    tracker.state.samples_target = samples;
    tracker.state.status_message = format!(
        "Simulating {samples} generalized {grid_res}x{grid_res} planar antennas on {} FDTD...",
        backend.label()
    );
    tracker.push_log(
        "GEN 0",
        "generating",
        format!("Started {samples} samples on {}", backend.label()),
    );
    tracker.flush();

    let mut writer = DatasetWriter::create(&out_path, grid_res).expect("create dataset");
    let mut rng = MlRng::from_seed(seed);
    let cancel = AtomicBool::new(false);
    let t_start = Instant::now();
    let mut best_fit = f64::NEG_INFINITY;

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

        let done = i + 1;
        let elapsed = t_start.elapsed().as_secs_f64();
        let rate = done as f64 / elapsed.max(1e-3);
        let eta_s = (samples - done) as f64 / rate.max(1e-6);

        let snap = SampleSnapshot {
            f0_ghz: spec.f0_ghz,
            eps_r: spec.eps_r,
            h_mm: spec.h_mm,
            s11_db: res.metrics.best_s11_db,
            gain_dbi: res.metrics.target_dbi,
            fitness: res.metrics.fitness,
            copper_bits_str: copper_bits_string(&grid),
        };
        if res.metrics.fitness > best_fit {
            best_fit = res.metrics.fitness;
            tracker.state.best_sample = Some(snap.clone());
        }
        tracker.state.latest_sample = Some(snap);
        tracker.state.samples_done = done;
        tracker.state.samples_per_sec = rate;
        tracker.state.progress_pct =
            pct_lo + (pct_hi - pct_lo) * (done as f64 / samples.max(1) as f64);
        tracker.state.eta_secs = eta_s;
        tracker.state.status_message = format!(
            "Simulating sample {done}/{samples} | f0={:.2} GHz, er={:.1} | S11={:.2} dB, D={:.2} dBi",
            spec.f0_ghz, spec.eps_r, res.metrics.best_s11_db, res.metrics.target_dbi
        );
        if done % 2 == 0 || done == samples {
            tracker.state.sample_history.push(SamplePoint {
                idx: done,
                s11_db: res.metrics.best_s11_db,
                fitness: res.metrics.fitness,
            });
            if tracker.state.sample_history.len() > 240 {
                // Downsample every other point to keep status JSON compact
                tracker.state.sample_history = tracker
                    .state
                    .sample_history
                    .iter()
                    .step_by(2)
                    .cloned()
                    .collect();
            }
        }
        if done % 10 == 0 || done == samples {
            let line = format!(
                "f0={:.2}G er={:.1} | S11={:.2} dB | D={:.2} dBi | Fit={:.1} | {:.2} samp/s",
                spec.f0_ghz,
                spec.eps_r,
                res.metrics.best_s11_db,
                res.metrics.target_dbi,
                res.metrics.fitness,
                rate
            );
            println!("  [{done:>5}/{samples}] {line} | ETA {:.0}s", eta_s);
            tracker.push_log(format!("{done}/{samples}"), "generating", line);
        }
        tracker.flush();
    }
    writer.flush().expect("flush dataset");
    println!(
        "[gpuems-train] Done! Wrote {} samples in {:.1}s -> {}",
        writer.count(),
        t_start.elapsed().as_secs_f64(),
        out_path.display()
    );
}

fn run_train(args: &[String], tracker: &mut StatusTracker, pct_lo: f64, pct_hi: f64) {
    let mut data_paths: Vec<PathBuf> = get_all_args(args, "--data")
        .into_iter()
        .map(PathBuf::from)
        .collect();
    if data_paths.is_empty() {
        data_paths.push(PathBuf::from("data/generalized_32x32.gpuds"));
    }
    let resume_path = get_arg(args, "--resume-model").map(PathBuf::from);
    let epochs: usize = get_arg(args, "--epochs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(45);
    let tandem_epochs: usize = get_arg(args, "--tandem-epochs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let batch_size: usize = get_arg(args, "--batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let lr: f32 = get_arg(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5e-3);
    let native_weight: f32 = get_arg(args, "--native-weight")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.5);
    let width: f32 = get_arg(args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5);
    let ensemble_size: usize = get_arg(args, "--ensemble")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let precision = match get_arg(args, "--precision").unwrap_or("fp16") {
        "fp32" => BlobPrecision::Fp32,
        _ => BlobPrecision::Fp16,
    };
    let out_str = args
        .windows(2)
        .rev()
        .find(|w| w[0] == "--out")
        .map(|w| w[1].as_str())
        .unwrap_or("assets/models/antenna_32x32_v1.gpuml");
    let out_path = PathBuf::from(out_str);

    // Load and balance multiple .gpuds sources cleanly
    let mut grid_res = DEFAULT_GRID_RES;
    let mut source_buckets: Vec<(String, Vec<FdtdSample>)> = Vec::new();
    for p in &data_paths {
        if !p.is_file() {
            eprintln!("[gpuems-train] Skipping missing dataset: {}", p.display());
            continue;
        }
        let (res, mut ds) = load_dataset(p).unwrap_or_else(|e| panic!("load {}: {e}", p.display()));
        grid_res = res;
        for s in &mut ds {
            if s.is_native_fdtd() {
                s.sample_weight *= native_weight;
            }
        }
        println!(
            "[gpuems-train] Loaded {} ({} samples, {res}x{res})",
            p.display(),
            ds.len()
        );
        source_buckets.push((p.display().to_string(), ds));
    }

    let mut samples: Vec<FdtdSample> = Vec::new();
    let max_bucket = source_buckets
        .iter()
        .map(|(_, v)| v.len())
        .max()
        .unwrap_or(1);
    let target_per_bucket = max_bucket.min(3500);
    let mut rng = MlRng::from_seed(777);
    for (name, mut bucket) in source_buckets {
        if bucket.is_empty() {
            continue;
        }
        let orig = bucket.len();
        if orig < target_per_bucket && orig >= 16 {
            let copies = (target_per_bucket / orig).clamp(1, 3);
            let mut expanded = Vec::with_capacity(orig * copies);
            for _ in 0..copies {
                expanded.extend(bucket.iter().cloned());
            }
            println!(
                "[gpuems-train] Balanced source {name}: {orig} -> {} samples ({copies}x)",
                expanded.len()
            );
            samples.extend(expanded);
        } else {
            rng.shuffle(&mut bucket);
            samples.extend(bucket);
        }
    }
    assert!(
        samples.len() >= 10,
        "datasets need at least 10 total samples (found {})",
        samples.len()
    );

    rng.shuffle(&mut samples);
    let n_val = (samples.len() / 10).clamp(4, 400);
    let n_train = samples.len() - n_val;
    let (train_set, val_set) = samples.split_at(n_train);

    let mut model = if let Some(rp) = &resume_path {
        let mut m = AntennaMlModel::load_blob(rp).expect("load --resume-model");
        println!(
            "[gpuems-train] Resuming fine-tuning from {} ({:.2}M params, prev {} samples)",
            rp.display(),
            m.total_params() as f64 / 1e6,
            m.header.trained_samples
        );
        m.header.name = format!("gpuems_generalized_{grid_res}x{grid_res}_v1");
        m
    } else {
        AntennaMlModel::new_fresh(
            format!("gpuems_generalized_{grid_res}x{grid_res}_v1"),
            grid_res,
            ensemble_size,
            width,
            2026,
        )
    };

    tracker.state.phase = "training_surrogate".into();
    tracker.state.total_params = model.total_params();
    tracker.state.samples_done = samples.len();
    tracker.state.samples_target = samples.len();
    tracker.state.blob_path = out_path.display().to_string();
    tracker.push_log(
        "TRAIN",
        "surrogate",
        format!(
            "Training {:.2}M params ({n_train} train / {n_val} val, M={ensemble_size}, w={width:.2})",
            model.total_params() as f64 / 1e6
        ),
    );
    tracker.flush();

    println!(
        "[gpuems-train] Training {} ({grid_res}x{grid_res}, M={ensemble_size}, width={width:.2}, {:.2}M params, {:.1} MB weights)",
        model.header.name,
        model.total_params() as f64 / 1e6,
        model.weights_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!("[gpuems-train] Dataset: {n_train} train / {n_val} val samples");

    let hw = grid_res * grid_res;
    let mut order: Vec<usize> = (0..n_train).collect();
    let t0 = Instant::now();
    let mut best_val_s11 = f32::INFINITY;
    let mut last_val_gain = 0.0f32;
    let total_eps = (epochs + tandem_epochs).max(1) as f64;

    let mut last_flush = Instant::now();
    let total_batches = n_train.div_ceil(batch_size).max(1);

    for ep in 0..epochs {
        rng.shuffle(&mut order);
        let cos_mult = 0.08
            + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * ep as f32 / epochs.max(1) as f32).cos());
        let opt = AdamWConfig {
            lr: lr * cos_mult,
            ..AdamWConfig::default()
        };

        let mut ep_loss = 0.0f32;
        let mut ep_mae = 0.0f32;
        let mut steps = 0usize;

        for (bi, chunk) in order.chunks(batch_size).enumerate() {
            let bs = chunk.len();
            let mut copper_b = Vec::with_capacity(bs * hw);
            let mut cond_b = Vec::with_capacity(bs * COND_DIM);
            let mut targ_b = Vec::with_capacity(bs * SURR_OUT_DIM);
            let mut flags_b = Vec::with_capacity(bs);
            let mut weights_b = Vec::with_capacity(bs);
            for &idx in chunk {
                let s = &train_set[idx];
                copper_b.extend_from_slice(&s.unpack_copper_f32());
                cond_b.extend_from_slice(&s.cond);
                targ_b.extend_from_slice(&s.target);
                flags_b.push(s.label_flags);
                weights_b.push(s.sample_weight);
            }
            let (l, m) = model
                .surrogate
                .train_step_masked(&copper_b, &cond_b, &targ_b, &flags_b, &weights_b, bs, opt);
            ep_loss += l;
            ep_mae += m;
            steps += 1;

            // Stream live batch-level progress to training_status.html every ~1.5 seconds
            if last_flush.elapsed().as_secs_f64() >= 1.5 {
                let frac_ep = ep as f64 + (bi + 1) as f64 / total_batches as f64;
                let elapsed = t0.elapsed().as_secs_f64().max(0.1);
                let samp_done_total = (ep * n_train) + ((bi + 1) * batch_size).min(n_train);
                tracker.state.samples_per_sec = samp_done_total as f64 / elapsed;
                tracker.state.progress_pct = pct_lo + (pct_hi - pct_lo) * (frac_ep / total_eps);
                tracker.state.eta_secs =
                    (elapsed / frac_ep.max(1e-4)) * (total_eps - frac_ep).max(0.0);
                tracker.state.status_message = format!(
                    "Surrogate Ep {}/{epochs} | Batch {}/{total_batches} | Loss {:.4} | Train S11 MAE {:.2} dB ({:.0} samp/s)",
                    ep + 1,
                    bi + 1,
                    ep_loss / steps as f32,
                    ep_mae / steps as f32,
                    tracker.state.samples_per_sec
                );
                if let Some(&first_idx) = chunk.first() {
                    let s = &train_set[first_idx];
                    let g = CopperGrid::unpack_bits(grid_res, &s.copper_bits);
                    tracker.state.latest_sample = Some(SampleSnapshot {
                        f0_ghz: 0.0,
                        eps_r: (s.cond[3] as f64) * 10.0 + 1.0,
                        h_mm: 0.0,
                        s11_db: (s.target[..S11_BINS].iter().copied().fold(0.0f32, f32::min) * 40.0)
                            as f64,
                        gain_dbi: (s.target[S11_BINS] * 20.0) as f64,
                        fitness: s.fitness as f64,
                        copper_bits_str: copper_bits_string(&g),
                    });
                }
                tracker.flush();
                last_flush = Instant::now();
            }
        }

        let train_loss = ep_loss / steps.max(1) as f32;
        let train_mae = ep_mae / steps.max(1) as f32;
        let (val_s11_mae, val_gain_mae) = eval_surrogate_val(&model, val_set);
        best_val_s11 = best_val_s11.min(val_s11_mae);
        last_val_gain = val_gain_mae;

        let ep_elapsed = t0.elapsed().as_secs_f64();
        let ep_eta = (ep_elapsed / (ep + 1) as f64) * (total_eps - (ep + 1) as f64);
        tracker.state.val_s11_mae_db = best_val_s11;
        tracker.state.val_gain_mae_dbi = val_gain_mae;
        tracker.state.progress_pct = pct_lo + (pct_hi - pct_lo) * ((ep + 1) as f64 / total_eps);
        tracker.state.eta_secs = ep_eta;
        tracker.state.status_message = format!(
            "Surrogate Epoch {}/{epochs} | Train MAE {:.2} dB | Val MAE {:.2} dB | Gain MAE {:.2} dBi",
            ep + 1,
            train_mae,
            val_s11_mae,
            val_gain_mae
        );
        tracker.state.surrogate_epochs.push(SurrogateEpochPoint {
            epoch: ep + 1,
            train_loss,
            train_s11_mae: train_mae,
            val_s11_mae,
            val_gain_mae,
        });

        if (ep + 1) % 5 == 0 || ep == 0 || ep + 1 == epochs {
            let msg = format!(
                "loss={train_loss:.4} train_S11={train_mae:.2} dB | val_S11={val_s11_mae:.2} dB val_Gain={val_gain_mae:.2} dBi"
            );
            println!(
                "  [Surrogate Ep {:>3}/{epochs}] {msg} ({ep_elapsed:.1}s)",
                ep + 1
            );
            tracker.push_log(format!("Ep {}/{epochs}", ep + 1), "surrogate", msg);
        }
        tracker.flush();
    }

    // Stage 2: Conditional Tandem Inverse Generator (conditioned on each sample's true dimensionless bands!)
    let mut elite_indices: Vec<usize> = (0..n_train).collect();
    elite_indices.sort_by(|&a, &b| train_set[b].fitness.total_cmp(&train_set[a].fitness));
    elite_indices.truncate((n_train * 35 / 100).max(4));
    tracker.state.phase = "training_generator".into();
    tracker.push_log(
        "GEN-TRAIN",
        "generator",
        format!(
            "Stage 2 Tandem Generator ({tandem_epochs} epochs, {} elite anchors)",
            elite_indices.len()
        ),
    );
    tracker.flush();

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

        let t_bs = if gpuems_ml::active_ml_backend() == BackendChoice::Cpu {
            batch_size.min(8)
        } else {
            batch_size.min(64)
        };
        let total_t_batches = elite_indices.len().div_ceil(t_bs).max(1);
        for (bi, chunk) in elite_indices.chunks(t_bs).enumerate() {
            let bs = chunk.len();
            let mut cond_b = Vec::with_capacity(bs * COND_DIM);
            let mut cop_b = Vec::with_capacity(bs * hw);
            let mut goals = Vec::with_capacity(bs);
            for &idx in chunk {
                let s = &train_set[idx];
                cond_b.extend_from_slice(&s.cond);
                cop_b.extend_from_slice(&s.unpack_copper_f32());
                goals.push(decode_dimensionless_goal(&s.cond));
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

            if last_flush.elapsed().as_secs_f64() >= 1.5 {
                let frac_ep = epochs as f64 + ep as f64 + (bi + 1) as f64 / total_t_batches as f64;
                let elapsed = t0.elapsed().as_secs_f64().max(0.1);
                tracker.state.progress_pct = pct_lo + (pct_hi - pct_lo) * (frac_ep / total_eps);
                tracker.state.eta_secs =
                    (elapsed / frac_ep.max(1e-4)) * (total_eps - frac_ep).max(0.0);
                tracker.state.status_message = format!(
                    "Tandem Generator Ep {}/{tandem_epochs} | Batch {}/{total_t_batches} | BCE {:.4} | Pred RF Fit {:.2}",
                    ep + 1,
                    bi + 1,
                    bce_sum / n_steps as f32,
                    tandem_fit_sum / n_steps as f32
                );
                tracker.flush();
                last_flush = Instant::now();
            }
        }
        let bce = bce_sum / n_steps.max(1) as f32;
        let tfit = tandem_fit_sum / n_steps.max(1) as f32;
        let done_ep = epochs + ep + 1;
        tracker.state.progress_pct = pct_lo + (pct_hi - pct_lo) * (done_ep as f64 / total_eps);
        tracker.state.status_message = format!(
            "Tandem Generator Epoch {}/{tandem_epochs} | Elite BCE {bce:.4} | Pred RF Fit {tfit:.2}",
            ep + 1
        );
        tracker.state.generator_epochs.push(GeneratorEpochPoint {
            epoch: ep + 1,
            elite_bce: bce,
            tandem_fit: tfit,
        });
        let msg = format!("elite_BCE={bce:.4} | tandem_pred_fit={tfit:.2}");
        println!("  [Generator Ep {:>2}/{tandem_epochs}] {msg}", ep + 1);
        if (ep + 1) % 3 == 0 || ep + 1 == tandem_epochs {
            tracker.push_log(format!("Gen {}/{tandem_epochs}", ep + 1), "generator", msg);
        }
        tracker.flush();
    }

    model.header.trained_samples = samples.len();
    model.header.val_s11_mae_db = best_val_s11;
    model.header.val_gain_mae_dbi = last_val_gain;
    model.drop_optimizer_state();
    model
        .save_blob(&out_path, precision)
        .expect("save .gpuml blob");

    let size_mb = fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    tracker.state.blob_size_mb = size_mb;
    tracker.push_log(
        "SAVED",
        "blob",
        format!(
            "Exported {} ({size_mb:.2} MB, Val S11 MAE {best_val_s11:.2} dB)",
            out_path.display()
        ),
    );
    tracker.flush();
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
    let mut s11_cnt = 0usize;
    let mut gain_err = 0.0f64;
    let mut gain_cnt = 0usize;
    for (bi, s) in val_set.iter().enumerate() {
        let off = bi * SURR_OUT_DIM;
        if (s.label_flags & FLAG_HAS_S11) != 0 {
            for k in 0..S11_BINS {
                s11_err += ((pred.mean[off + k] - s.target[k]).abs() * 40.0) as f64;
                s11_cnt += 1;
            }
        }
        if (s.label_flags & FLAG_HAS_FARFIELD) != 0 {
            gain_err += ((pred.mean[off + S11_BINS] - s.target[S11_BINS]).abs() * 20.0) as f64;
            gain_cnt += 1;
        }
    }
    (
        (s11_err / s11_cnt.max(1) as f64) as f32,
        if gain_cnt > 0 {
            (gain_err / gain_cnt as f64) as f32
        } else {
            0.0
        },
    )
}

/// Stage B: Use a pre-trained `.gpuml` base model to propose active-learning calibration antennas
/// directly in GPUEMS's native CUDA/WGPU FDTD solver (no blind gambling), then fine-tune the
/// model blob on the native FDTD+NF2FF ground truth!
fn run_calibrate(args: &[String]) {
    let base_model_path =
        PathBuf::from(get_arg(args, "--base-model").unwrap_or("assets/models/base_external.gpuml"));
    let samples: usize = get_arg(args, "--samples")
        .and_then(|s| s.parse().ok())
        .unwrap_or(250);
    let backend = parse_backend(get_arg(args, "--backend").unwrap_or("cuda"));
    let out_blob =
        PathBuf::from(get_arg(args, "--out").unwrap_or("assets/models/antenna_32x32_v1.gpuml"));
    let cal_ds_path =
        PathBuf::from(get_arg(args, "--cal-data").unwrap_or("data/native_calibration_32x32.gpuds"));
    let status_dir = PathBuf::from(get_arg(args, "--status-dir").unwrap_or("data"));

    let mut cfg = MlSynthConfig {
        backend,
        model_blob_path: Some(base_model_path.clone()),
        proposal_pool: 10,
        refine_steps: 10,
        ..MlSynthConfig::default()
    };
    let (mut eng, note) = MlLoopbackEngine::from_config(&cfg);
    println!("[gpuems-calibrate] {note}");

    let grid_res = eng.model.header.grid_res;
    let mut tracker = StatusTracker::new(status_dir, backend.label(), grid_res, samples, &out_blob);
    tracker.state.phase = "calibrating_fdtd".into();
    tracker.state.total_params = eng.model.total_params();
    tracker.push_log("CAL 0", "calibrate", note);
    tracker.flush();

    let mut writer = DatasetWriter::create(&cal_ds_path, grid_res).expect("create cal dataset");
    let mut rng = MlRng::from_seed(9001);
    let cancel = AtomicBool::new(false);
    let t_start = Instant::now();
    let mut best_fit = f64::NEG_INFINITY;

    for i in 0..samples {
        let (spec, goal) = sample_generalized_spec(&mut rng, grid_res);
        cfg.spec = spec.clone();
        cfg.goal = goal.clone();

        let props = eng.propose_instant(&spec, &goal, 6, 8, 0.30);
        let prop = &props[0];
        let eval = match gpuems_lua::eval_scene_named(&prop.luau_source, "cal_gen.luau") {
            Ok(e) => e,
            Err(_) => continue,
        };
        let coarse = coarsen_scene(&eval.scene, 1.35, 9_000, -25.0);
        let res = match evaluate_scene(
            &coarse,
            backend,
            &goal,
            prop.copper_grid.perimeter_roughness(),
            false,
            &cancel,
        ) {
            Ok(r) => r,
            Err(_) => continue,
        };

        let cond = spec.encode_condition(&goal);
        let target = encode_fdtd_target(&goal, res.sparam.as_ref(), &res.metrics);
        let sample = FdtdSample::new(&prop.copper_grid, cond, target, res.metrics.fitness as f32);
        writer.append(&sample).expect("append cal sample");

        let done = i + 1;
        let elapsed = t_start.elapsed().as_secs_f64();
        let rate = done as f64 / elapsed.max(1e-3);
        let snap = SampleSnapshot {
            f0_ghz: spec.f0_ghz,
            eps_r: spec.eps_r,
            h_mm: spec.h_mm,
            s11_db: res.metrics.best_s11_db,
            gain_dbi: res.metrics.target_dbi,
            fitness: res.metrics.fitness,
            copper_bits_str: copper_bits_string(&prop.copper_grid),
        };
        if res.metrics.fitness > best_fit {
            best_fit = res.metrics.fitness;
            tracker.state.best_sample = Some(snap.clone());
        }
        tracker.state.latest_sample = Some(snap);
        tracker.state.samples_done = done;
        tracker.state.samples_per_sec = rate;
        tracker.state.progress_pct = 75.0 * (done as f64 / samples.max(1) as f64);
        tracker.state.eta_secs = (samples - done) as f64 / rate.max(1e-6);
        tracker.state.status_message = format!(
            "Stage B Calibration {done}/{samples} | f0={:.2}G | S11={:.2} dB | D={:.2} dBi",
            spec.f0_ghz, res.metrics.best_s11_db, res.metrics.target_dbi
        );
        if done % 10 == 0 || done == samples {
            let line = format!(
                "f0={:.2}G er={:.1} | S11={:.2} dB | D={:.2} dBi | Fit={:.1} | {:.2} samp/s",
                spec.f0_ghz,
                spec.eps_r,
                res.metrics.best_s11_db,
                res.metrics.target_dbi,
                res.metrics.fitness,
                rate
            );
            println!("  [Cal {done:>4}/{samples}] {line}");
            tracker.push_log(format!("Cal {done}/{samples}"), "calibrate", line);
        }
        tracker.flush();
    }
    writer.flush().expect("flush cal dataset");

    let mut ft_args: Vec<String> = vec![
        "--resume-model".into(),
        base_model_path.display().to_string(),
        "--data".into(),
        cal_ds_path.display().to_string(),
        "--epochs".into(),
        "25".into(),
        "--tandem-epochs".into(),
        "10".into(),
        "--lr".into(),
        "6e-4".into(),
        "--native-weight".into(),
        "3.0".into(),
        "--out".into(),
        out_blob.display().to_string(),
    ];
    for extra in get_all_args(args, "--extra-data") {
        ft_args.push("--data".into());
        ft_args.push(extra.to_owned());
    }
    // Ensure GPU neural compute is active during Stage B fine-tuning when requested
    let train_backend = parse_backend(get_arg(args, "--train-backend").unwrap_or("cuda"));
    let _ = set_ml_backend(train_backend);
    run_train(&ft_args, &mut tracker, 75.0, 100.0);
    tracker.state.phase = "done".into();
    tracker.state.progress_pct = 100.0;
    tracker.state.eta_secs = 0.0;
    tracker.flush();
}

fn run_eval(args: &[String], mut tracker: Option<&mut StatusTracker>) {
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
        let detail = format!(
            "Fit={:.2} (best={:.2}) | S11={:.2} dB (f={:.3}G) | D={:.2} dBi | SurrMAE={:.2} dB | RAM={:.1} MB",
            res.metrics.fitness,
            best_fit,
            res.metrics.worst_inband_s11_db,
            res.metrics.f_res_ghz,
            res.metrics.target_dbi,
            mae_db,
            eng.budget.total_mb(),
        );
        println!(
            "  Iter {:>2}/{steps}: {detail} | Unc={unc_db:.2} dB",
            it + 1
        );
        if let Some(tr) = tracker.as_deref_mut() {
            tr.push_log(format!("Eval {}/{steps}", it + 1), "eval", detail);
            tr.flush();
        }
    }
}
