//! Headless CUDA/WGPU evolutionary antenna synthesis demo.
//!
//! Auto-builds a manufacturable 5.8 GHz planar PCB antenna from scratch on GPU using
//! 2D rectangular block crossover, BFS connectivity & checkerboard DRC repair, and
//! coarse-to-fine FDTD verification.

use std::sync::atomic::AtomicBool;

use gpuems_core::BackendChoice;
use gpuems_evo::{
    DetRng, FitnessGoal, PixelAntennaSpec, PixelGenome, coarsen_scene, evaluate_scene,
    evolve_pixel_generation,
};
use gpuems_lua::eval_scene_named;

fn main() {
    let spec = PixelAntennaSpec::for_frequency(5.8, 3.0, 0.76);
    let goal = FitnessGoal::for_center_ghz(5.8);
    let pop_size = 10usize;
    let gens = 6usize;
    let mut rng = DetRng::from_seed(2026);
    let cancel = AtomicBool::new(false);

    println!(
        "GPUEMS Evolutionary Pixel Auto-Builder | target 5.80 GHz | {}x{} grid ({:.1}x{:.1} mm) | pop={}, gens={}",
        spec.nx, spec.ny, spec.canvas_w_mm, spec.canvas_h_mm, pop_size, gens
    );

    let mut pop = PixelGenome::seed_population(&spec, pop_size, &mut rng);
    let mut best_genome = pop[0].clone();
    let mut best_fit = f64::NEG_INFINITY;

    for g in 0..gens {
        let mut fits = Vec::with_capacity(pop.len());
        let mut g_best = f64::NEG_INFINITY;
        let mut g_s11 = 0.0;
        let mut g_gain = 0.0;

        for genome in &pop {
            let luau = genome.to_luau(&spec);
            let eval = eval_scene_named(&luau, "pixel_demo").expect("luau eval");
            let coarse = coarsen_scene(&eval.scene, 1.5, 10_000, -25.0);
            let res = evaluate_scene(
                &coarse,
                BackendChoice::Cuda,
                &goal,
                genome.perimeter_roughness(),
                false,
                &cancel,
            )
            .expect("CUDA eval");
            let f = res.metrics.fitness;
            fits.push(f);
            if f > g_best {
                g_best = f;
                g_s11 = res.metrics.worst_inband_s11_db;
                g_gain = res.metrics.target_dbi;
            }
            if f > best_fit {
                best_fit = f;
                best_genome = genome.clone();
            }
        }
        let mean = fits.iter().sum::<f64>() / fits.len() as f64;
        println!(
            "Gen {}/{}: best_fit={:>6.2} (mean={:>6.2}) | S11={:>6.2} dB | Broadside={:.2} dBi",
            g + 1,
            gens,
            g_best,
            mean,
            g_s11,
            g_gain
        );

        if g + 1 < gens {
            pop = evolve_pixel_generation(&pop, &fits, &spec, 0.08, &mut rng);
        }
    }

    // Fine-verify champion on full mesh
    let luau = best_genome.to_luau(&spec);
    let eval = eval_scene_named(&luau, "pixel_champion").expect("champion eval");
    let fine = evaluate_scene(
        &eval.scene,
        BackendChoice::Cuda,
        &goal,
        best_genome.perimeter_roughness(),
        true,
        &cancel,
    )
    .expect("fine verify");
    println!(
        "CHAMPION (Fine-Verified, {} merged copper rects): Fit={:.2} | S11={:.2} dB @ {:.3} GHz | BW={:.0} MHz | Broadside={:.2} dBi | F/B={:.1} dB ({:.2} s)",
        best_genome.merged_rects_mm(&spec).len(),
        fine.metrics.fitness,
        fine.metrics.worst_inband_s11_db,
        fine.metrics.f_res_ghz,
        fine.metrics.bw_mhz,
        fine.metrics.target_dbi,
        fine.metrics.fb_db,
        fine.metrics.eval_secs
    );
}
