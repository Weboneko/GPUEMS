//! Release FDTD throughput benchmark measuring MCells/s, GCells/s, and effective DRAM GB/s
//! across CPU, WGPU, and CUDA backends.
//!
//! Run with: `cargo run --release -p gpuems-gpu --example bench_fdtd`

use std::time::Instant;

use gpuems_core::{
    BackendChoice, Boundaries, CompiledScene, ExcitationSpec, FieldComponent, Grid3D, SceneSpec,
    SimSettings, SourceSpec,
};
use gpuems_gpu::create_backend;

fn make_bench_scene(n: usize, use_cpml: bool) -> CompiledScene {
    let grid = Grid3D::uniform(n, n, n, 1e-3, 1e-3, 1e-3).unwrap();
    let boundaries = if use_cpml {
        Boundaries::all_cpml(8)
    } else {
        Boundaries::all_pec()
    };
    let scene = SceneSpec {
        name: format!("bench_{n}x{n}x{n}"),
        grid,
        materials: vec![],
        primitives: vec![],
        boundaries,
        excitation: ExcitationSpec::Gaussian {
            f0: 3.0e9,
            fc: 2.0e9,
        },
        sources: vec![SourceSpec {
            field: FieldComponent::Ez,
            start: [0.0, 0.0, 0.0],
            stop: [0.0, 0.0, 0.0],
            amplitude: 1.0,
            hard: false,
        }],
        ports: vec![],
        probes: vec![],
        nf2ff: None,
        sim: SimSettings {
            max_steps: 10_000,
            end_energy_db: -200.0,
            cfl_safety: 0.98,
        },
    };
    CompiledScene::compile(&scene).unwrap()
}

fn bench_backend(choice: BackendChoice, n: usize, steps: usize, use_cpml: bool) {
    let compiled = make_bench_scene(n, use_cpml);
    let cells = compiled.grid.cell_count() as f64;
    let mut solver = match create_backend(choice, compiled) {
        Ok(s) => s,
        Err(e) => {
            println!("  [{:<4}] unavailable: {e}", choice.label());
            return;
        }
    };

    // Warmup (JIT compile + cache warm)
    let _ = solver.step_batch(16).unwrap();

    let t0 = Instant::now();
    let stats = solver.step_batch(steps).unwrap();
    let dt = t0.elapsed().as_secs_f64();

    let gcells_s = (cells * steps as f64) / (dt * 1.0e9);
    let mcells_s = gcells_s * 1000.0;
    // Minimum theoretical Yee traffic per cell per full step (uniform magnetic):
    // H-step: read 3E + read/write 3H = 9 floats (36 B)
    // E-step: read 3H + read/write 3E + read 1 mat_id = 10 u32/f32 (40 B)
    // Total ideal DRAM traffic = 76 bytes/cell/step.
    let eff_gb_s = (cells * steps as f64 * 76.0) / (dt * 1.0e9);

    println!(
        "  [{:<4}] {n:>3}^3 ({:>5.1}M cells) | {:>4} steps in {:>6.3}s | {:>8.1} MC/s ({:>5.2} GC/s) | eff {:>6.1} GB/s | E={:.2e}",
        choice.label(),
        cells / 1e6,
        steps,
        dt,
        mcells_s,
        gcells_s,
        eff_gb_s,
        stats.energy
    );
}

fn main() {
    println!("=== GPUEMS 3D Yee FDTD Throughput Benchmark ===");
    for &(label, cpml) in &[("PEC Interior Only", false), ("Full 6-Face CPML-8", true)] {
        println!("\n--- {label} ---");
        for &(n, steps_gpu, steps_cpu) in &[(64, 512, 128), (128, 256, 32), (256, 128, 4)] {
            bench_backend(BackendChoice::Cuda, n, steps_gpu, cpml);
            bench_backend(BackendChoice::Wgpu, n, steps_gpu, cpml);
            if n <= 128 {
                bench_backend(BackendChoice::Cpu, n, steps_cpu, cpml);
            }
        }
    }
}
