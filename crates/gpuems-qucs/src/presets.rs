//! Starter RF microstrip schematics for instant Qucs-style fast preview + 3D EM testing.

use crate::microstrip::{electrical_length_mm, synthesize_mlin_width};
use crate::schema::{ComponentInst, ComponentKind, Schematic, Substrate, SweepConfig, Wire};

/// Return the 3 built-in RF schematic templates.
pub fn schematic_presets() -> Vec<Schematic> {
    vec![
        quarter_wave_transformer(),
        stepped_impedance_lpf(),
        equal_tee_splitter(),
    ]
}

/// 5.8 GHz Quarter-Wave Impedance Transformer (50 Ohm -> 70.7 Ohm lambda/4 -> 100 Ohm).
pub fn quarter_wave_transformer() -> Schematic {
    let sub = Substrate::default(); // RO3003, eps_r=3.0, h=0.76 mm
    let f0 = 5.8e9;
    let w50 = synthesize_mlin_width(&sub, 50.0, f0);
    let w70 = synthesize_mlin_width(&sub, 70.71, f0);
    let l_qw = electrical_length_mm(&sub, w70, 90.0, f0);

    Schematic {
        name: "5.8 GHz Quarter-Wave Transformer".into(),
        substrate: sub,
        sweep: SweepConfig {
            f_start_ghz: 1.0,
            f_stop_ghz: 11.0,
            num_points: 201,
            f0_ghz: 5.8,
        },
        components: vec![
            ComponentInst {
                id: 1,
                designator: "P1".into(),
                x: -10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 1,
                    z0: 50.0,
                    excite: true,
                },
            },
            ComponentInst {
                id: 2,
                designator: "MS1".into(),
                x: -6,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w50,
                    l_mm: 6.0,
                },
            },
            ComponentInst {
                id: 3,
                designator: "MS_QW".into(),
                x: 0,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w70,
                    l_mm: l_qw,
                },
            },
            ComponentInst {
                id: 4,
                designator: "MS2".into(),
                x: 6,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: synthesize_mlin_width(&Substrate::default(), 100.0, f0),
                    l_mm: 6.0,
                },
            },
            ComponentInst {
                id: 5,
                designator: "P2".into(),
                x: 10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 2,
                    z0: 100.0,
                    excite: false,
                },
            },
        ],
        wires: vec![
            Wire {
                x1: -10,
                y1: 0,
                x2: -8,
                y2: 0,
            },
            Wire {
                x1: -4,
                y1: 0,
                x2: -2,
                y2: 0,
            },
            Wire {
                x1: 2,
                y1: 0,
                x2: 4,
                y2: 0,
            },
            Wire {
                x1: 8,
                y1: 0,
                x2: 10,
                y2: 0,
            },
        ],
    }
}

/// 3-Stage Stepped-Impedance Microstrip Low-Pass Filter (~4 GHz cutoff).
pub fn stepped_impedance_lpf() -> Schematic {
    let sub = Substrate::default();
    let f0 = 4.0e9;
    let w50 = synthesize_mlin_width(&sub, 50.0, f0);
    let w_low = synthesize_mlin_width(&sub, 22.0, f0);
    let w_high = synthesize_mlin_width(&sub, 110.0, f0);

    Schematic {
        name: "Stepped-Impedance Low-Pass Filter".into(),
        substrate: sub,
        sweep: SweepConfig {
            f_start_ghz: 0.5,
            f_stop_ghz: 10.0,
            num_points: 201,
            f0_ghz: 4.0,
        },
        components: vec![
            ComponentInst {
                id: 1,
                designator: "P1".into(),
                x: -14,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 1,
                    z0: 50.0,
                    excite: true,
                },
            },
            ComponentInst {
                id: 2,
                designator: "MS_IN".into(),
                x: -10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w50,
                    l_mm: 5.0,
                },
            },
            ComponentInst {
                id: 3,
                designator: "C1".into(),
                x: -5,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w_low,
                    l_mm: 4.2,
                },
            },
            ComponentInst {
                id: 4,
                designator: "L1".into(),
                x: 0,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w_high,
                    l_mm: 7.5,
                },
            },
            ComponentInst {
                id: 5,
                designator: "C2".into(),
                x: 5,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w_low,
                    l_mm: 4.2,
                },
            },
            ComponentInst {
                id: 6,
                designator: "MS_OUT".into(),
                x: 10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w50,
                    l_mm: 5.0,
                },
            },
            ComponentInst {
                id: 7,
                designator: "P2".into(),
                x: 14,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 2,
                    z0: 50.0,
                    excite: false,
                },
            },
        ],
        wires: vec![
            Wire {
                x1: -14,
                y1: 0,
                x2: -12,
                y2: 0,
            },
            Wire {
                x1: -8,
                y1: 0,
                x2: -7,
                y2: 0,
            },
            Wire {
                x1: -3,
                y1: 0,
                x2: -2,
                y2: 0,
            },
            Wire {
                x1: 2,
                y1: 0,
                x2: 3,
                y2: 0,
            },
            Wire {
                x1: 7,
                y1: 0,
                x2: 8,
                y2: 0,
            },
            Wire {
                x1: 12,
                y1: 0,
                x2: 14,
                y2: 0,
            },
        ],
    }
}

/// 5.8 GHz 1-to-2 Equal Microstrip Power Splitter using `MTEE` + quarter-wave 70.7 Ohm arms.
pub fn equal_tee_splitter() -> Schematic {
    let sub = Substrate::default();
    let f0 = 5.8e9;
    let w50 = synthesize_mlin_width(&sub, 50.0, f0);
    let w70 = synthesize_mlin_width(&sub, 70.71, f0);
    let l_qw = electrical_length_mm(&sub, w70, 90.0, f0);

    Schematic {
        name: "5.8 GHz 1-to-2 MTEE Power Splitter".into(),
        substrate: sub,
        sweep: SweepConfig {
            f_start_ghz: 2.0,
            f_stop_ghz: 10.0,
            num_points: 201,
            f0_ghz: 5.8,
        },
        components: vec![
            ComponentInst {
                id: 1,
                designator: "P1".into(),
                x: 0,
                y: 10,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 1,
                    z0: 50.0,
                    excite: true,
                },
            },
            ComponentInst {
                id: 2,
                designator: "MS_IN".into(),
                x: 0,
                y: 6,
                rot_deg: 90,
                kind: ComponentKind::Mlin {
                    w_mm: w50,
                    l_mm: 6.0,
                },
            },
            ComponentInst {
                id: 3,
                designator: "TEE1".into(),
                x: 0,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mtee {
                    w1_mm: w70,
                    w2_mm: w70,
                    w3_mm: w50,
                },
            },
            ComponentInst {
                id: 4,
                designator: "ARM_L".into(),
                x: -6,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w70,
                    l_mm: l_qw,
                },
            },
            ComponentInst {
                id: 5,
                designator: "ARM_R".into(),
                x: 6,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Mlin {
                    w_mm: w70,
                    l_mm: l_qw,
                },
            },
            ComponentInst {
                id: 6,
                designator: "P2".into(),
                x: -10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 2,
                    z0: 50.0,
                    excite: false,
                },
            },
            ComponentInst {
                id: 7,
                designator: "P3".into(),
                x: 10,
                y: 0,
                rot_deg: 0,
                kind: ComponentKind::Port {
                    port_num: 3,
                    z0: 50.0,
                    excite: false,
                },
            },
        ],
        wires: vec![
            Wire {
                x1: 0,
                y1: 10,
                x2: 0,
                y2: 8,
            },
            Wire {
                x1: 0,
                y1: 4,
                x2: 0,
                y2: 2,
            },
            Wire {
                x1: -2,
                y1: 0,
                x2: -4,
                y2: 0,
            },
            Wire {
                x1: 2,
                y1: 0,
                x2: 4,
                y2: 0,
            },
            Wire {
                x1: -8,
                y1: 0,
                x2: -10,
                y2: 0,
            },
            Wire {
                x1: 8,
                y1: 0,
                x2: 10,
                y2: 0,
            },
        ],
    }
}
