//! Headless GPU FDTD antenna analyzer: evaluates a Luau scene on CUDA/WGPU/CPU and reports
//! mesh/CPML/NF2FF health, S11/Zin resonance & bandwidth, and 3D far-field directivity metrics.

use std::env;
use std::fs;
use std::time::Instant;

use gpuems_core::{BackendChoice, CompiledScene};
use gpuems_gpu::create_backend;
use gpuems_lua::eval_scene_named;
use gpuems_openems::{FrequencySweep, PortWaveform, SParamMatrix};

fn main() {
    let args: Vec<String> = env::args().collect();
    let script_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("examples/patch_array_4x4_5g8/scene.luau");
    let f_start_ghz: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5.0);
    let f_stop_ghz: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6.6);
    let f_target_ghz: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5.8);

    let source = fs::read_to_string(script_path).expect("failed to read Luau script");
    let eval = eval_scene_named(&source, script_path).expect("failed to evaluate Luau scene");
    for line in &eval.logs {
        println!("[LUAU] {line}");
    }

    let scene = eval.scene;
    let compiled = CompiledScene::compile(&scene).expect("failed to compile scene");
    let g = &compiled.grid;
    println!(
        "Grid: {}x{}x{} ({:.2}M cells) | dt = {:.4} ps | max_steps = {} | end = {:.1} dB",
        g.nx(),
        g.ny(),
        g.nz(),
        g.cell_count() as f64 / 1e6,
        compiled.dt * 1e12,
        compiled.sim.max_steps,
        compiled.sim.end_energy_db
    );

    // Audit Z-axis CPML & NF2FF enclosure relative to z = 0 ground plane
    let k_gnd = g.nearest_z(0.0);
    let k_top = g.nearest_z(0.76e-3);
    println!(
        "Z-audit: k_gnd={} (z={:.3} mm), k_top={} (z={:.3} mm), nz={} | zmin_pml={}, zmax_pml={}",
        k_gnd,
        g.z[k_gnd] * 1e3,
        k_top,
        g.z[k_top] * 1e3,
        g.nz(),
        compiled.cpml.zmin.cells,
        compiled.cpml.zmax.cells,
    );
    if k_gnd <= compiled.cpml.zmin.cells {
        println!(
            "  [WARN] Ground plane k_gnd={} overlaps zmin CPML (0..={})!",
            k_gnd, compiled.cpml.zmin.cells
        );
    }
    if let Some(nf) = &scene.nf2ff {
        let m = nf.margin_cells.max(1);
        let k0 = compiled.cpml.zmin.cells + m;
        let k1 = g.nz().saturating_sub(1 + compiled.cpml.zmax.cells + m);
        println!(
            "NF2FF box Z: k0={} (z={:.3} mm) .. k1={} (z={:.3} mm)",
            k0,
            g.z[k0] * 1e3,
            k1,
            g.z[k1] * 1e3
        );
        if k0 >= k_gnd {
            println!(
                "  [WARN] NF2FF bottom face k0={} is NOT below ground plane k_gnd={}!",
                k0, k_gnd
            );
        }
    }

    let mut backend = create_backend(BackendChoice::Cuda, compiled.clone())
        .expect("failed to create CUDA backend");
    println!("Backend: {}", backend.info().device_name);

    let t0 = Instant::now();
    let mut step = 0usize;
    let batch = 250usize;
    let mut last_energy_db = 0.0f32;
    while step < compiled.sim.max_steps {
        let to_run = batch.min(compiled.sim.max_steps - step);
        let stats = backend.step_batch(to_run).expect("step_batch failed");
        step = stats.step;
        last_energy_db = stats.energy_db;
        if stats.converged {
            break;
        }
    }
    let dt_wall = t0.elapsed().as_secs_f64();
    println!(
        "Solved {step} steps in {dt_wall:.2} s ({:.2} GC/s) | final energy = {last_energy_db:.1} dB",
        (g.cell_count() as f64 * step as f64) / (dt_wall * 1e9)
    );

    // S-parameters & input impedance
    let ports = backend.port_histories();
    if !ports.is_empty() {
        let wfs: Vec<PortWaveform<'_>> = ports
            .iter()
            .map(|p| PortWaveform {
                id: p.id,
                resistance: p.resistance,
                voltage: &p.voltage,
                current: &p.current,
            })
            .collect();
        let sweep = FrequencySweep {
            f_start_hz: f_start_ghz * 1e9,
            f_stop_hz: f_stop_ghz * 1e9,
            num_points: 161,
            r0: ports[0].resistance,
        };
        let mat = SParamMatrix::from_single_excitation(&wfs, 0, compiled.dt, sweep);
        let z0 = ports[0].resistance;

        let mut best_fi = 0usize;
        let mut best_s11 = f64::INFINITY;
        let mut target_fi = 0usize;
        let mut target_df = f64::INFINITY;

        for (fi, &f) in mat.freqs_hz.iter().enumerate() {
            let db = mat.mag_db(fi, 0, 0);
            if db < best_s11 {
                best_s11 = db;
                best_fi = fi;
            }
            let df = (f * 1e-9 - f_target_ghz).abs();
            if df < target_df {
                target_df = df;
                target_fi = fi;
            }
        }

        // Contiguous -10 dB bandwidth around target frequency
        let mut bw_lo = None;
        let mut bw_hi = None;
        if mat.mag_db(target_fi, 0, 0) <= -10.0 {
            let mut lo_i = target_fi;
            while lo_i > 0 && mat.mag_db(lo_i - 1, 0, 0) <= -10.0 {
                lo_i -= 1;
            }
            let mut hi_i = target_fi;
            while hi_i + 1 < mat.freqs_hz.len() && mat.mag_db(hi_i + 1, 0, 0) <= -10.0 {
                hi_i += 1;
            }
            bw_lo = Some(mat.freqs_hz[lo_i] * 1e-9);
            bw_hi = Some(mat.freqs_hz[hi_i] * 1e-9);
        }

        let s_to_z = |s: (f64, f64)| -> (f64, f64) {
            // Z = Z0 * (1 + S) / (1 - S)
            let nr = 1.0 + s.0;
            let ni = s.1;
            let dr = 1.0 - s.0;
            let di = -s.1;
            let d2 = (dr * dr + di * di).max(1e-30);
            (z0 * (nr * dr + ni * di) / d2, z0 * (ni * dr - nr * di) / d2)
        };

        let (r_res, x_res) = s_to_z(mat.get(best_fi, 0, 0));
        let (r_tgt, x_tgt) = s_to_z(mat.get(target_fi, 0, 0));
        println!(
            "S11 min: {:.2} dB @ {:.4} GHz (Z = {:.1} {:+.1}j Ohm, Z0 = {:.0} Ohm)",
            best_s11,
            mat.freqs_hz[best_fi] * 1e-9,
            r_res,
            x_res,
            z0
        );
        println!(
            "S11 @ {:.3} GHz: {:.2} dB (Z = {:.1} {:+.1}j Ohm)",
            mat.freqs_hz[target_fi] * 1e-9,
            mat.mag_db(target_fi, 0, 0),
            r_tgt,
            x_tgt
        );
        if let (Some(lo), Some(hi)) = (bw_lo, bw_hi) {
            println!(
                "-10 dB BW (contiguous @ {:.2} GHz): {:.3} - {:.3} GHz ({:.1} MHz, {:.2}%)",
                f_target_ghz,
                lo,
                hi,
                (hi - lo) * 1e3,
                100.0 * (hi - lo) / f_target_ghz
            );
        } else {
            println!("-10 dB BW @ {:.2} GHz: NONE", f_target_ghz);
        }
    }

    // Far-field directivity, beam squint, HPBW & sidelobe level
    if let Ok(Some(ff)) = backend.compute_farfield(0) {
        let broadside = ff.directivity_dbi[ff.idx(0, 0)];
        let back = ff.directivity_dbi[ff.idx(ff.thetas.len() - 1, 0)];
        let mut peak_ti = 0usize;
        let mut peak_pi = 0usize;
        let mut peak_val = f64::NEG_INFINITY;
        for ti in 0..ff.thetas.len() {
            for pi in 0..ff.phis.len() {
                let v = ff.directivity_dbi[ff.idx(ti, pi)];
                if v > peak_val {
                    peak_val = v;
                    peak_ti = ti;
                    peak_pi = pi;
                }
            }
        }
        // Compute sidelobe level in upper hemisphere (theta in [20..90 deg])
        let mut max_sll_dbi = f64::NEG_INFINITY;
        let mut sll_th = 0.0;
        let mut sll_ph = 0.0;
        for ti in 0..ff.thetas.len() {
            let th_deg = ff.thetas[ti].to_degrees();
            if !(22.0..=90.0).contains(&th_deg) {
                continue;
            }
            for pi in 0..ff.phis.len() {
                let v = ff.directivity_dbi[ff.idx(ti, pi)];
                if v > max_sll_dbi {
                    max_sll_dbi = v;
                    sll_th = th_deg;
                    sll_ph = ff.phis[pi].to_degrees();
                }
            }
        }
        println!(
            "Far-Field @ {:.2} GHz: peak = {:.2} dBi @ (theta={:.1} deg, phi={:.1} deg) | broadside = {:.2} dBi | F/B = {:.1} dB | SLL = {:.1} dB (@ {:.0}/{:.0} deg)",
            ff.freq_hz * 1e-9,
            ff.peak_dbi,
            ff.thetas[peak_ti].to_degrees(),
            ff.phis[peak_pi].to_degrees(),
            broadside,
            broadside - back,
            max_sll_dbi - ff.peak_dbi,
            sll_th,
            sll_ph
        );
    }
}
