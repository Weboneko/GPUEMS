//! End-to-end CUDA verification benchmark: detunes `single_patch.luau` far off-resonance
//! and runs TuRBO GP (`Baseline -> Coarse Screen -> Top-K Fine Verify -> Fine Polish`)
//! with an `ems.constraint(...)` DRC check.

use std::collections::HashSet;
use std::sync::atomic::AtomicBool;

use gpuems_core::BackendChoice;
use gpuems_lua::eval_scene;
use gpuems_opt::{
    FidelityConfig, FitnessGoal, LocalPolishOptimizer, OptAlgo, OptEngine, ParamSpec,
    ParameterSpace, PolishMode, Rng, compute_sensitivity_tornado, evaluate_luau_candidate,
};

fn main() {
    let base_src = include_str!("../../../examples/patch_array_4x4_5g8/single_patch.luau");
    // Deliberately detune starting defaults (~600 MHz off-band!) and add a geometry constraint
    let detuned_src = base_src
        .replace(
            "ems.param(\"PATCH_L\", 13.62, { min = 11.5, max = 16.0, unit = \"mm\" })",
            "ems.param(\"PATCH_L\", 15.10, { min = 11.5, max = 16.0, step = 0.05, unit = \"mm\" })",
        )
        .replace(
            "ems.param(\"INSET\", 4.55, { min = 1.5, max = 6.0, unit = \"mm\" })",
            "ems.param(\"INSET\", 2.20, { min = 1.5, max = 6.0, step = 0.05, unit = \"mm\" })\nems.constraint(\"inset_ratio\", 0.45 * PATCH_L - INSET)",
        );

    let scanned = eval_scene(&detuned_src).expect("scan detuned single_patch");
    let specs: Vec<ParamSpec> = scanned.params.iter().map(ParamSpec::from).collect();
    let space = ParameterSpace::new(specs);
    let goal = FitnessGoal::for_center_ghz(5.8);
    let fidelity = FidelityConfig {
        use_coarse_search: true,
        coarse_mesh_scale: 1.5,
        coarse_end_db: -26.0,
        coarse_max_steps: 10_000,
        fine_end_db: -35.0,
        top_k_fine_verify: 2,
        fine_polish_steps: 6,
    };
    let cancel = AtomicBool::new(false);

    println!("=== Stage 0: Fine Baseline (Detuned Starting Script) ===");
    let base_eval = evaluate_luau_candidate(
        &detuned_src,
        &space.default_map(),
        BackendChoice::Cuda,
        &goal,
        &fidelity,
        true,
        &cancel,
    )
    .expect("baseline eval");
    println!(
        "  [BASE] Fit={:.2} | S11(5.8G)={:.1} dB | BestDip={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
        base_eval.metrics.fitness,
        base_eval.metrics.worst_inband_s11_db,
        base_eval.metrics.best_s11_db,
        base_eval.metrics.f_res_ghz,
        base_eval.metrics.target_dbi,
        base_eval.metrics.eval_secs,
    );

    println!("\n=== Stage 1: TuRBO GP Coarse Screen (20 evals) ===");
    let mut engine = OptEngine::new(OptAlgo::TurboGp, &space, 8, 42);
    let mut seen = HashSet::new();
    let mut rng = Rng::new(777);
    let mut coarse_results = Vec::new();
    let mut feas_x = Vec::new();
    let mut feas_fres = Vec::new();

    for i in 1..=20 {
        let (u, params) = engine.ask_unique(&space, &seen, &mut rng);
        seen.insert(space.dedup_key(&params));
        let ev = evaluate_luau_candidate(
            &detuned_src,
            &params,
            BackendChoice::Cuda,
            &goal,
            &fidelity,
            false,
            &cancel,
        )
        .expect("coarse eval");
        engine.tell(
            u.clone(),
            ev.metrics.fitness,
            ev.metrics.min_constraint_margin,
            ev.metrics.feasible,
        );
        if ev.metrics.feasible {
            println!(
                "  [#{i:02} CRSE] Fit={:5.2} | S11={:5.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s) | L={:.2} W={:.2} I={:.2}",
                ev.metrics.fitness,
                ev.metrics.worst_inband_s11_db,
                ev.metrics.f_res_ghz,
                ev.metrics.target_dbi,
                ev.metrics.eval_secs,
                params["PATCH_L"],
                params["PATCH_W"],
                params["INSET"],
            );
            feas_x.push(u);
            feas_fres.push(ev.metrics.f_res_ghz);
            coarse_results.push((ev.metrics.fitness, params));
        } else {
            println!(
                "  [#{i:02} CNSTR] Rejected pre-FDTD (viol={:.3}, {:.4}s)",
                ev.metrics.constraint_violation, ev.metrics.eval_secs
            );
        }
    }

    // Sensitivity Tornado for resonant frequency!
    println!("\n=== Sensitivity Tornado for f_res [GHz] ===");
    let tornado = compute_sensitivity_tornado(&space, &feas_x, &feas_fres, None);
    for s in &tornado {
        println!(
            "  {:10} | imp={:.2} | dir={:+.2} | slope={:+.3} GHz/{}",
            s.name, s.importance, s.signed_effect, s.physical_slope, s.unit
        );
    }

    coarse_results.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== Stage 2: Top-2 Fine Verification ===");
    let mut best_fine = None;
    for (rank, (_, params)) in coarse_results.iter().take(2).enumerate() {
        let ev = evaluate_luau_candidate(
            &detuned_src,
            params,
            BackendChoice::Cuda,
            &goal,
            &fidelity,
            true,
            &cancel,
        )
        .expect("fine verify");
        println!(
            "  [FINE #{}] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | BW={:.0} MHz | Gain={:.2} dBi ({:.2}s)",
            rank + 1,
            ev.metrics.fitness,
            ev.metrics.worst_inband_s11_db,
            ev.metrics.f_res_ghz,
            ev.metrics.bw_mhz,
            ev.metrics.target_dbi,
            ev.metrics.eval_secs,
        );
        if best_fine
            .as_ref()
            .is_none_or(|(bf, _): &(f64, _)| ev.metrics.fitness > *bf)
        {
            best_fine = Some((ev.metrics.fitness, params.clone()));
        }
    }

    let (mut champ_fit, mut champ_params) = best_fine.expect("at least one fine champion");
    println!("\n=== Stage 3: Fine-Mesh Pattern Polish (6 steps) ===");
    let mut polisher = LocalPolishOptimizer::new(
        PolishMode::PatternSearch,
        space.encode_map(&champ_params),
        Some(champ_fit),
        0.055,
    );
    let mut polish_seen = HashSet::new();
    polish_seen.insert(space.dedup_key(&champ_params));

    for step in 1..=6 {
        let raw_u = polisher.ask();
        let params = space.decode_to_map(&raw_u);
        let snapped_u = space.canonicalize_unit(&raw_u);
        if !polish_seen.insert(space.dedup_key(&params)) {
            polisher.tell(snapped_u, champ_fit - 1e-6);
            continue;
        }
        let ev = evaluate_luau_candidate(
            &detuned_src,
            &params,
            BackendChoice::Cuda,
            &goal,
            &fidelity,
            true,
            &cancel,
        )
        .expect("polish eval");
        polisher.tell(snapped_u, ev.metrics.fitness);
        println!(
            "  [PLSH {step}/6] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | BW={:.0} MHz | Gain={:.2} dBi ({:.2}s)",
            ev.metrics.fitness,
            ev.metrics.worst_inband_s11_db,
            ev.metrics.f_res_ghz,
            ev.metrics.bw_mhz,
            ev.metrics.target_dbi,
            ev.metrics.eval_secs,
        );
        if ev.metrics.fitness > champ_fit {
            champ_fit = ev.metrics.fitness;
            champ_params = params;
        }
    }

    println!("\n=== FINAL SUMMARY (BASE -> POLISHED CHAMPION) ===");
    println!(
        "  Fitness: {:.2} -> {:.2} (Δ{:+.2})",
        base_eval.metrics.fitness,
        champ_fit,
        champ_fit - base_eval.metrics.fitness
    );
    for spec in &space.specs {
        println!(
            "  {:8}: {:.2} -> {:.2} {}",
            spec.name, spec.default, champ_params[&spec.name], spec.unit
        );
    }
}
