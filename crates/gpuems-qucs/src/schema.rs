use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::part::PartLibrary;

/// Microstrip dielectric & metal substrate definition (Qucs `MSUB` equivalent).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Substrate {
    pub name: String,
    /// Relative permittivity (e.g. 3.0 for RO3003, 4.4 for FR-4).
    pub eps_r: f64,
    /// Dielectric thickness [mm].
    pub h_mm: f64,
    /// Copper thickness [um].
    pub t_um: f64,
    /// Loss tangent `tan(delta)`.
    pub tan_d: f64,
    /// Conductor resistivity [Ohm*m] (copper ~ 1.72e-8).
    pub rho: f64,
}

impl Default for Substrate {
    fn default() -> Self {
        Self {
            name: "RO3003".into(),
            eps_r: 3.0,
            h_mm: 0.76,
            t_um: 35.0,
            tan_d: 0.0013,
            rho: 1.72e-8,
        }
    }
}

/// Frequency sweep for both fast analytical preview and 3D EM excitation synthesis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepConfig {
    pub f_start_ghz: f64,
    pub f_stop_ghz: f64,
    pub num_points: usize,
    pub f0_ghz: f64,
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            f_start_ghz: 1.0,
            f_stop_ghz: 10.0,
            num_points: 201,
            f0_ghz: 5.8,
        }
    }
}

/// Full clean-room RF microstrip + lumped component library (Qucs-style).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ComponentKind {
    Mlin {
        w_mm: f64,
        l_mm: f64,
    },
    Mtee {
        w1_mm: f64,
        w2_mm: f64,
        w3_mm: f64,
    },
    Mcross {
        w1_mm: f64,
        w2_mm: f64,
        w3_mm: f64,
        w4_mm: f64,
    },
    Mbend {
        w_mm: f64,
    },
    Mmbend {
        w_mm: f64,
        miter: f64,
    },
    Mstep {
        w1_mm: f64,
        w2_mm: f64,
    },
    Mcoupled {
        w_mm: f64,
        s_mm: f64,
        l_mm: f64,
    },
    Mgap {
        w1_mm: f64,
        w2_mm: f64,
        s_mm: f64,
    },
    Mvia {
        d_mm: f64,
    },
    Mopen {
        w_mm: f64,
    },
    /// Inset-fed rectangular microstrip patch antenna.
    Mpatch {
        w_mm: f64,
        l_mm: f64,
        inset_mm: f64,
        gap_mm: f64,
        feed_w_mm: f64,
        feed_l_mm: f64,
    },
    /// Printed half-wave dipole radiating element.
    Mdipole {
        arm_l_mm: f64,
        arm_w_mm: f64,
        gap_mm: f64,
    },
    /// Open or via-shorted microstrip matching stub.
    Mstub {
        w_mm: f64,
        l_mm: f64,
        shorted: bool,
    },
    /// Extensible user-defined RF / antenna part loaded from `*.part.json`.
    CustomPart {
        part_id: String,
        #[serde(default)]
        params: BTreeMap<String, f64>,
    },
    Resistor {
        ohms: f64,
    },
    Inductor {
        nh: f64,
    },
    Capacitor {
        pf: f64,
    },
    Port {
        port_num: u32,
        z0: f64,
        excite: bool,
    },
    Gnd,
}

impl ComponentKind {
    pub fn short_type(&self) -> &'static str {
        match self {
            Self::Mlin { .. } => "MLIN",
            Self::Mtee { .. } => "MTEE",
            Self::Mcross { .. } => "MCROSS",
            Self::Mbend { .. } => "MBEND",
            Self::Mmbend { .. } => "MMBEND",
            Self::Mstep { .. } => "MSTEP",
            Self::Mcoupled { .. } => "MCOUPLED",
            Self::Mgap { .. } => "MGAP",
            Self::Mvia { .. } => "MVIA",
            Self::Mopen { .. } => "MOPEN",
            Self::Mpatch { .. } => "MPATCH",
            Self::Mdipole { .. } => "MDIPOLE",
            Self::Mstub { .. } => "MSTUB",
            Self::CustomPart { .. } => "CUSTOM",
            Self::Resistor { .. } => "R",
            Self::Inductor { .. } => "L",
            Self::Capacitor { .. } => "C",
            Self::Port { .. } => "Pac",
            Self::Gnd => "GND",
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Mlin { w_mm, l_mm } => format!("W={w_mm:.2} L={l_mm:.2}"),
            Self::Mtee {
                w1_mm,
                w2_mm,
                w3_mm,
            } => format!("{w1_mm:.1}/{w2_mm:.1}/{w3_mm:.1}"),
            Self::Mcross { w1_mm, .. } => format!("W={w1_mm:.2}"),
            Self::Mbend { w_mm } => format!("W={w_mm:.2}"),
            Self::Mmbend { w_mm, miter } => format!("W={w_mm:.2} M={miter:.2}"),
            Self::Mstep { w1_mm, w2_mm } => format!("{w1_mm:.2}->{w2_mm:.2}"),
            Self::Mcoupled { w_mm, s_mm, l_mm } => format!("W={w_mm:.2} S={s_mm:.2} L={l_mm:.1}"),
            Self::Mgap { s_mm, .. } => format!("S={s_mm:.2}"),
            Self::Mvia { d_mm } => format!("D={d_mm:.2}"),
            Self::Mopen { w_mm } => format!("W={w_mm:.2}"),
            Self::Mpatch { w_mm, l_mm, .. } => format!("{w_mm:.1}x{l_mm:.1}"),
            Self::Mdipole { arm_l_mm, .. } => format!("2x{arm_l_mm:.1}mm"),
            Self::Mstub { l_mm, shorted, .. } => {
                format!("L={l_mm:.1} {}", if *shorted { "SC" } else { "OC" })
            }
            Self::CustomPart { part_id, .. } => part_id.clone(),
            Self::Resistor { ohms } => format!("{ohms:.1} Ω"),
            Self::Inductor { nh } => format!("{nh:.2} nH"),
            Self::Capacitor { pf } => format!("{pf:.2} pF"),
            Self::Port { port_num, z0, .. } => format!("P{port_num} ({z0:.0}Ω)"),
            Self::Gnd => "GND".into(),
        }
    }

    /// Local pin offsets `(dx, dy)` in integer schematic grid units before rotation.
    pub fn local_pins(&self) -> &'static [(i32, i32)] {
        match self {
            Self::Mlin { .. }
            | Self::Mstep { .. }
            | Self::Mgap { .. }
            | Self::Mdipole { .. }
            | Self::Resistor { .. }
            | Self::Inductor { .. }
            | Self::Capacitor { .. } => &[(-2, 0), (2, 0)],
            Self::Mbend { .. } | Self::Mmbend { .. } => &[(-2, 0), (0, 2)],
            Self::Mtee { .. } => &[(-2, 0), (2, 0), (0, 2)],
            Self::Mcross { .. } => &[(-2, 0), (0, -2), (2, 0), (0, 2)],
            Self::Mcoupled { .. } => &[(-2, -1), (2, -1), (-2, 1), (2, 1)],
            Self::Mpatch { .. } | Self::Mstub { .. } | Self::CustomPart { .. } => &[(-2, 0)],
            Self::Mvia { .. } | Self::Mopen { .. } | Self::Port { .. } | Self::Gnd => &[(0, 0)],
        }
    }
}

/// Placed component instance on the integer schematic grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentInst {
    pub id: u32,
    pub designator: String,
    pub x: i32,
    pub y: i32,
    /// Rotation in degrees (`0`, `90`, `180`, `270`).
    pub rot_deg: i32,
    pub kind: ComponentKind,
}

impl ComponentInst {
    /// World schematic grid coordinates of each pin after rotation (using built-in pin table).
    pub fn pin_positions(&self) -> Vec<(i32, i32)> {
        self.pin_positions_with_lib(&PartLibrary::default())
    }

    /// World schematic grid coordinates of each pin after rotation (resolving custom JSON parts).
    pub fn pin_positions_with_lib(&self, lib: &PartLibrary) -> Vec<(i32, i32)> {
        let r = self.rot_deg.rem_euclid(360);
        let local: Vec<(i32, i32)> = match &self.kind {
            ComponentKind::CustomPart { part_id, .. } => {
                if let Some(def) = lib.get(part_id)
                    && !def.pins.is_empty()
                {
                    def.pins.iter().map(|p| (p.grid_dx, p.grid_dy)).collect()
                } else {
                    vec![(-2, 0)]
                }
            }
            _ => self.kind.local_pins().to_vec(),
        };
        local
            .into_iter()
            .map(|(dx, dy)| {
                let (rx, ry) = match r {
                    90 => (-dy, dx),
                    180 => (-dx, -dy),
                    270 => (dy, -dx),
                    _ => (dx, dy),
                };
                (self.x + rx, self.y + ry)
            })
            .collect()
    }
}

/// Electrical schematic wire connecting two grid points.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Wire {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

/// Complete RF schematic document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Schematic {
    pub name: String,
    pub substrate: Substrate,
    pub sweep: SweepConfig,
    pub components: Vec<ComponentInst>,
    pub wires: Vec<Wire>,
}

impl Default for Schematic {
    fn default() -> Self {
        Self {
            name: "Untitled Schematic".into(),
            substrate: Substrate::default(),
            sweep: SweepConfig::default(),
            components: Vec::new(),
            wires: Vec::new(),
        }
    }
}

impl Schematic {
    pub fn next_id(&self) -> u32 {
        self.components.iter().map(|c| c.id).max().unwrap_or(0) + 1
    }

    pub fn next_port_num(&self) -> u32 {
        self.components
            .iter()
            .filter_map(|c| match c.kind {
                ComponentKind::Port { port_num, .. } => Some(port_num),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1
    }
}
