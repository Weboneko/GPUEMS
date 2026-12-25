//! Clean-room Apache-2.0 Qucs-style RF schematic model, <2 ms analytical S-parameter solver,
//! microstrip LineCalc synthesis, and physical-layout -> Luau compiler.

pub mod codegen;
pub mod fast_sim;
pub mod microstrip;
pub mod part;
pub mod presets;
pub mod schema;

pub use codegen::{
    LayoutBox, LayoutBox3d, LayoutCyl3d, LayoutPort, LayoutVia, PhysicalLayout,
    build_physical_layout, build_physical_layout_with_parts, compile_to_luau,
    compile_to_luau_with_parts,
};
pub use fast_sim::{simulate_fast, simulate_fast_with_parts};
pub use microstrip::{
    MicrostripParams, analyze_mcoupled, analyze_mlin, electrical_length_mm, synthesize_mlin_width,
};
pub use part::{
    EvaluatedPart2D, PART_SCHEMA_VERSION, PartAnalyticalModel, PartDefinition, PartGeomSpec,
    PartLibrary, PartParamSpec, PartPinSpec, eval_expr, evaluate_part_2d,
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

    #[test]
    fn custom_json_part_parses_resonates_and_compiles_to_luau() {
        let raw =
            include_str!("../../../examples/manager_tree_5g8/parts/patch_5g8_teflon.part.json");
        let def: PartDefinition = serde_json::from_str(raw).expect("valid patch_5g8_teflon JSON");
        assert_eq!(def.schema_version, PART_SCHEMA_VERSION);
        assert_eq!(def.id, "patch_5g8_teflon");

        let mut lib = PartLibrary::default();
        let params = def.default_param_values();
        lib.insert(def);

        let sch = Schematic {
            name: "5.8 GHz Patch Test".into(),
            substrate: Substrate {
                name: "Teflon 0.76".into(),
                eps_r: 3.0,
                h_mm: 0.76,
                t_um: 35.0,
                tan_d: 0.0018,
                rho: 1.72e-8,
            },
            sweep: SweepConfig {
                f_start_ghz: 4.5,
                f_stop_ghz: 7.0,
                num_points: 251,
                f0_ghz: 5.8,
            },
            components: vec![
                ComponentInst {
                    id: 1,
                    designator: "P1".into(),
                    x: -4,
                    y: 0,
                    rot_deg: 0,
                    kind: ComponentKind::Port {
                        port_num: 1,
                        z0: 100.0,
                        excite: true,
                    },
                },
                ComponentInst {
                    id: 2,
                    designator: "ANT1".into(),
                    x: 0,
                    y: 0,
                    rot_deg: 0,
                    kind: ComponentKind::CustomPart {
                        part_id: "patch_5g8_teflon".into(),
                        params,
                    },
                },
            ],
            wires: vec![Wire {
                x1: -4,
                y1: 0,
                x2: -2,
                y2: 0,
            }],
        };

        // Fast analytical patch cavity model must show a clear resonance dip near 5.8 GHz
        let mat = simulate_fast_with_parts(&sch, &lib);
        assert_eq!(mat.num_ports, 1);
        let min_s11_db = (0..mat.freqs_hz.len())
            .map(|fi| mat.mag_db(fi, 0, 0))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_s11_db < -15.0,
            "expected patch cavity resonance dip < -15 dB, got {min_s11_db:.2} dB"
        );

        // Compile schematic containing CustomPart directly to valid Luau + FDTD CompiledScene
        let (luau, layout) = compile_to_luau_with_parts(&sch, &lib);
        assert_eq!(layout.boxes.len(), 4);
        assert_eq!(layout.ports.len(), 1);
        let eval = gpuems_lua::eval_scene_named(&luau, "patch_test")
            .unwrap_or_else(|e| panic!("custom part Luau failed: {e}\n{luau}"));
        let compiled = CompiledScene::compile(&eval.scene).unwrap();
        assert!(compiled.dt > 0.0);
    }

    #[test]
    fn example_project_schematics_parse_and_simulate() {
        let s1: Schematic = serde_json::from_str(include_str!(
            "../../../examples/manager_tree_5g8/schematic.json"
        ))
        .expect("manager_tree schematic.json must parse");
        assert_eq!(s1.substrate.eps_r, 3.0);

        let s2: Schematic = serde_json::from_str(include_str!(
            "../../../examples/patch_array_4x4_5g8/schematic.json"
        ))
        .expect("patch_array_4x4 schematic.json must parse");
        let mut lib = PartLibrary::default();
        let def: PartDefinition = serde_json::from_str(include_str!(
            "../../../examples/patch_array_4x4_5g8/parts/patch_5g8_teflon.part.json"
        ))
        .unwrap();
        lib.insert(def);
        let mat = simulate_fast_with_parts(&s2, &lib);
        assert_eq!(mat.num_ports, 1);

        // Verify schematic physical layout exports cleanly to Gerber & KiCad
        let layout = build_physical_layout_with_parts(&s2, &lib);
        let pcb = layout.to_pcb_export_data(&s2.name, s2.substrate.h_mm);
        assert!(!pcb.top_copper.is_empty());
        let kicad = gpuems_openems::pcb_to_kicad_string(&pcb);
        assert!(kicad.contains("(kicad_pcb"));
        assert!(kicad.contains("\"F.Cu\""));

        // Verify real 3D EM single-layer 4x4 patch array Luau scene exports cleanly to PCB
        let eval = gpuems_lua::eval_scene_named(
            include_str!("../../../examples/patch_array_4x4_5g8/scene.luau"),
            "patch_array_4x4_5g8/scene.luau",
        )
        .expect("patch_array_4x4_5g8 scene.luau must evaluate");
        let array_pcb =
            gpuems_openems::PcbExportData::from_scene(&eval.scene).expect("array PCB export");
        assert!(array_pcb.has_bottom_ground);
        assert_eq!(array_pcb.top_copper.len(), 189);
        assert_eq!(array_pcb.ports.len(), 1);
        assert!((array_pcb.thickness_mm - 0.76).abs() < 1e-6);
        let array_gerber = gpuems_openems::gerber_top_copper(&array_pcb);
        assert!(array_gerber.contains("G36*"));
        assert!(array_gerber.contains("M02*"));
    }
}
