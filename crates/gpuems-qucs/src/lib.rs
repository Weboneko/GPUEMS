//! Clean-room Apache-2.0 Qucs-style RF schematic model, <2 ms analytical S-parameter solver,
//! microstrip LineCalc synthesis, and physical-layout -> Luau compiler.

pub mod codegen;
pub mod fast_sim;
pub mod microstrip;
pub mod presets;
pub mod schema;

pub use codegen::{
    LayoutBox, LayoutPort, LayoutVia, PhysicalLayout, build_physical_layout, compile_to_luau,
};
pub use fast_sim::simulate_fast;
pub use microstrip::{
    MicrostripParams, analyze_mcoupled, analyze_mlin, electrical_length_mm, synthesize_mlin_width,
};
pub use presets::schematic_presets;
pub use schema::{ComponentInst, ComponentKind, Schematic, Substrate, SweepConfig, Wire};

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_core::CompiledScene;

    #[test]
    fn linecalc_synthesizes_50_ohm_microstrip_accurately() {
        let sub = Substrate::default();
        let w = synthesize_mlin_width(&sub, 50.0, 5.8e9);
        let p = analyze_mlin(&sub, w, 5.8e9);
        assert!(
            (p.z0 - 50.0).abs() < 0.05,
            "expected Z0=50 Ohm, got {:.3}",
            p.z0
        );
    }

    #[test]
    fn quarter_wave_transformer_matches_at_5p8ghz() {
        let sch = presets::quarter_wave_transformer();
        let mat = simulate_fast(&sch);
        assert_eq!(mat.num_ports, 2);
        // Find frequency closest to 5.8 GHz
        let (fi, _) = mat
            .freqs_hz
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - 5.8e9).abs().total_cmp(&(b.1 - 5.8e9).abs()))
            .unwrap();
        let s11_db = mat.mag_db(fi, 0, 0);
        let s21_db = mat.mag_db(fi, 1, 0);
        assert!(
            s11_db < -25.0,
            "expected quarter-wave S11 < -25 dB at 5.8 GHz, got {s11_db:.2} dB"
        );
        assert!(
            s21_db > -0.5,
            "expected quarter-wave S21 > -0.5 dB at 5.8 GHz, got {s21_db:.2} dB"
        );
    }

    #[test]
    fn equal_tee_splitter_divides_power_minus_3db() {
        let sch = presets::equal_tee_splitter();
        let mat = simulate_fast(&sch);
        assert_eq!(mat.num_ports, 3);
        let (fi, _) = mat
            .freqs_hz
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - 5.8e9).abs().total_cmp(&(b.1 - 5.8e9).abs()))
            .unwrap();
        let s21 = mat.mag_db(fi, 1, 0);
        let s31 = mat.mag_db(fi, 2, 0);
        assert!(
            (s21 - s31).abs() < 0.1,
            "splitter arms should be symmetric: S21={s21:.2}, S31={s31:.2}"
        );
        assert!(
            (s21 + 3.01).abs() < 1.2,
            "expected ~ -3 dB power split, got S21={s21:.2} dB"
        );
    }

    #[test]
    fn all_schematic_presets_compile_to_valid_luau_and_fdtd_scene() {
        for sch in schematic_presets() {
            let (luau, layout) = compile_to_luau(&sch);
            assert!(!layout.boxes.is_empty());
            assert!(!layout.ports.is_empty());
            let eval = gpuems_lua::eval_scene_named(&luau, &sch.name)
                .unwrap_or_else(|e| panic!("compiled Luau for '{}' failed: {e}\n{luau}", sch.name));
            let compiled = CompiledScene::compile(&eval.scene)
                .unwrap_or_else(|e| panic!("FDTD compile for '{}' failed: {e}", sch.name));
            assert!(compiled.dt > 0.0);
        }
    }
}
