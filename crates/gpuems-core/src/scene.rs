use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::grid::Grid3D;

/// Cartesian coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
}

/// Individual Yee electromagnetic field component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldComponent {
    Ex,
    Ey,
    Ez,
    Hx,
    Hy,
    Hz,
}

impl FieldComponent {
    pub fn is_electric(self) -> bool {
        matches!(self, Self::Ex | Self::Ey | Self::Ez)
    }
}

/// Scalar field quantity for 2D slice visualization or dumps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldQuantity {
    Ex,
    Ey,
    Ez,
    EMag,
    Hx,
    Hy,
    Hz,
    HMag,
}

impl FieldQuantity {
    pub const ALL: [Self; 8] = [
        Self::EMag,
        Self::Ex,
        Self::Ey,
        Self::Ez,
        Self::HMag,
        Self::Hx,
        Self::Hy,
        Self::Hz,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Ex => "Ex",
            Self::Ey => "Ey",
            Self::Ez => "Ez",
            Self::EMag => "|E|",
            Self::Hx => "Hx",
            Self::Hy => "Hy",
            Self::Hz => "Hz",
            Self::HMag => "|H|",
        }
    }
}

/// Orthogonal 2D preview plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SlicePlane {
    Xy,
    Xz,
    Yz,
}

impl SlicePlane {
    pub const ALL: [Self; 3] = [Self::Xy, Self::Xz, Self::Yz];

    pub fn label(self) -> &'static str {
        match self {
            Self::Xy => "XY (Z-cut)",
            Self::Xz => "XZ (Y-cut)",
            Self::Yz => "YZ (X-cut)",
        }
    }
}

/// Isotropic linear electromagnetic material.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialSpec {
    pub name: String,
    /// Relative permittivity (default 1.0).
    pub eps_r: f64,
    /// Relative permeability (default 1.0).
    pub mu_r: f64,
    /// Electric conductivity [S/m] (default 0.0).
    pub sigma_e: f64,
    /// Magnetic loss [Ohm/m] (default 0.0).
    pub sigma_m: f64,
    /// Perfect Electric Conductor (forces tangential E = 0).
    pub pec: bool,
    /// Optional RGBA preview tint `[r, g, b, a]` in `0.0..=1.0`.
    #[serde(default)]
    pub color: Option<[f32; 4]>,
}

impl MaterialSpec {
    pub fn vacuum() -> Self {
        Self {
            name: "vacuum".into(),
            eps_r: 1.0,
            mu_r: 1.0,
            sigma_e: 0.0,
            sigma_m: 0.0,
            pec: false,
            color: None,
        }
    }

    pub fn pec(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            eps_r: 1.0,
            mu_r: 1.0,
            sigma_e: 0.0,
            sigma_m: 0.0,
            pec: true,
            color: Some([0.95, 0.72, 0.30, 0.9]),
        }
    }
}

/// Supported 3D geometry primitives (CSXCAD-compatible).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PrimitiveKind {
    Box3D {
        start: [f64; 3],
        stop: [f64; 3],
    },
    Cylinder {
        start: [f64; 3],
        stop: [f64; 3],
        radius: f64,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
}

impl PrimitiveKind {
    /// Point-in-primitive test in world coordinates [m].
    pub fn contains(&self, p: [f64; 3]) -> bool {
        match *self {
            Self::Box3D { start, stop } => {
                // Allow a tiny tolerance on degenerate (2D sheet / 1D wire) axes so zero-thickness
                // metal planes placed on grid lines never miss due to float rounding.
                const SHEET_EPS: f64 = 1e-11;
                let (x0, x1) = (start[0].min(stop[0]), start[0].max(stop[0]));
                let (y0, y1) = (start[1].min(stop[1]), start[1].max(stop[1]));
                let (z0, z1) = (start[2].min(stop[2]), start[2].max(stop[2]));
                let ex = if (x1 - x0) < SHEET_EPS {
                    SHEET_EPS
                } else {
                    0.0
                };
                let ey = if (y1 - y0) < SHEET_EPS {
                    SHEET_EPS
                } else {
                    0.0
                };
                let ez = if (z1 - z0) < SHEET_EPS {
                    SHEET_EPS
                } else {
                    0.0
                };
                p[0] >= x0 - ex
                    && p[0] <= x1 + ex
                    && p[1] >= y0 - ey
                    && p[1] <= y1 + ey
                    && p[2] >= z0 - ez
                    && p[2] <= z1 + ez
            }
            Self::Sphere { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dz = p[2] - center[2];
                dx * dx + dy * dy + dz * dz <= radius * radius
            }
            Self::Cylinder {
                start,
                stop,
                radius,
            } => {
                let ax = stop[0] - start[0];
                let ay = stop[1] - start[1];
                let az = stop[2] - start[2];
                let len_sq = ax * ax + ay * ay + az * az;
                if len_sq <= 1e-30 {
                    return false;
                }
                let px = p[0] - start[0];
                let py = p[1] - start[1];
                let pz = p[2] - start[2];
                let t = (px * ax + py * ay + pz * az) / len_sq;
                if !(0.0..=1.0).contains(&t) {
                    return false;
                }
                let rx = px - t * ax;
                let ry = py - t * ay;
                let rz = pz - t * az;
                rx * rx + ry * ry + rz * rz <= radius * radius
            }
        }
    }

    /// Axis-aligned bounding box `(min, max)` in meters.
    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        match *self {
            Self::Box3D { start, stop } => (
                [
                    start[0].min(stop[0]),
                    start[1].min(stop[1]),
                    start[2].min(stop[2]),
                ],
                [
                    start[0].max(stop[0]),
                    start[1].max(stop[1]),
                    start[2].max(stop[2]),
                ],
            ),
            Self::Sphere { center, radius } => (
                [center[0] - radius, center[1] - radius, center[2] - radius],
                [center[0] + radius, center[1] + radius, center[2] + radius],
            ),
            Self::Cylinder {
                start,
                stop,
                radius,
            } => (
                [
                    start[0].min(stop[0]) - radius,
                    start[1].min(stop[1]) - radius,
                    start[2].min(stop[2]) - radius,
                ],
                [
                    start[0].max(stop[0]) + radius,
                    start[1].max(stop[1]) + radius,
                    start[2].max(stop[2]) + radius,
                ],
            ),
        }
    }
}

/// Material-assigned geometric primitive with CSXCAD-style priority.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrimitiveSpec {
    pub material: String,
    pub priority: i32,
    pub kind: PrimitiveKind,
}

/// Boundary condition type on one domain face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum BoundaryType {
    Pec,
    Pmc,
    Cpml { cells: usize },
}

/// Boundary conditions for all 6 faces of the 3D domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundaries {
    pub xmin: BoundaryType,
    pub xmax: BoundaryType,
    pub ymin: BoundaryType,
    pub ymax: BoundaryType,
    pub zmin: BoundaryType,
    pub zmax: BoundaryType,
}

impl Boundaries {
    pub fn all_pec() -> Self {
        Self {
            xmin: BoundaryType::Pec,
            xmax: BoundaryType::Pec,
            ymin: BoundaryType::Pec,
            ymax: BoundaryType::Pec,
            zmin: BoundaryType::Pec,
            zmax: BoundaryType::Pec,
        }
    }

    pub fn all_cpml(cells: usize) -> Self {
        let bc = BoundaryType::Cpml { cells };
        Self {
            xmin: bc,
            xmax: bc,
            ymin: bc,
            ymax: bc,
            zmin: bc,
            zmax: bc,
        }
    }
}

/// Time-domain excitation waveform.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExcitationSpec {
    /// OpenEMS-compatible Gaussian modulated pulse centered at `f0` with -20 dB half-bandwidth `fc`.
    Gaussian { f0: f64, fc: f64 },
    /// Smoothly ramped continuous-wave sinusoid at frequency `f0`.
    Sinusoid { f0: f64 },
    /// Single-step impulse at `step == 0`.
    Dirac,
}

impl ExcitationSpec {
    /// Evaluate normalized excitation amplitude at time `t` [s] and step index `step`.
    pub fn evaluate(&self, t: f64, step: usize) -> f32 {
        match *self {
            Self::Gaussian { f0, fc } => {
                // Match OpenEMS Gaussian pulse width: tau = sqrt(20 / ln(10)) / (pi * fc) ~ 0.938 / (pi * fc)
                let fc_safe = fc.max(1.0);
                let tau = 0.5 / fc_safe;
                let t0 = 4.0 * tau;
                let u = (t - t0) / tau;
                let env = (-u * u).exp();
                let carrier = if f0 > 0.0 {
                    (2.0 * std::f64::consts::PI * f0 * (t - t0)).sin()
                } else {
                    1.0
                };
                (env * carrier) as f32
            }
            Self::Sinusoid { f0 } => {
                let period = 1.0 / f0.max(1.0);
                let ramp = (t / (2.0 * period)).min(1.0);
                (ramp * (2.0 * std::f64::consts::PI * f0 * t).sin()) as f32
            }
            Self::Dirac => {
                if step == 0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Distributed or point field excitation box.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceSpec {
    pub field: FieldComponent,
    pub start: [f64; 3],
    pub stop: [f64; 3],
    pub amplitude: f32,
    /// Hard source overwrites field; soft source adds to field.
    pub hard: bool,
}

/// Lumped resistive port (for microstrip / antenna feed & S-parameter extraction).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LumpedPortSpec {
    pub id: u32,
    /// Port reference impedance [Ohm] (typically 50.0).
    pub resistance: f64,
    /// Electric field polarization axis across the port gap.
    pub axis: Axis,
    pub start: [f64; 3],
    pub stop: [f64; 3],
    pub excite: bool,
    pub amplitude: f32,
}

/// Time-domain point probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSpec {
    pub name: String,
    pub pos: [f64; 3],
    pub field: FieldComponent,
}

/// Simulation run parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimSettings {
    pub max_steps: usize,
    /// Stop early when relative field energy drops below this dB threshold (e.g., -50.0).
    pub end_energy_db: f32,
    /// CFL safety factor in `(0.0, 1.0)` (default 0.98).
    pub cfl_safety: f64,
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            max_steps: 2000,
            end_energy_db: -50.0,
            cfl_safety: 0.98,
        }
    }
}

/// Near-to-Far-Field (NF2FF) enclosing Huygens surface specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nf2ffSpec {
    /// Target far-field evaluation frequencies [Hz].
    pub freqs_hz: Vec<f64>,
    /// Cells of margin inside the CPML/domain boundary (default 2).
    pub margin_cells: usize,
}

/// Declarative electromagnetic simulation scene (produced by Luau or Rust API).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneSpec {
    pub name: String,
    pub grid: Grid3D,
    pub materials: Vec<MaterialSpec>,
    pub primitives: Vec<PrimitiveSpec>,
    pub boundaries: Boundaries,
    pub excitation: ExcitationSpec,
    pub sources: Vec<SourceSpec>,
    pub ports: Vec<LumpedPortSpec>,
    pub probes: Vec<ProbeSpec>,
    #[serde(default)]
    pub nf2ff: Option<Nf2ffSpec>,
    pub sim: SimSettings,
}

impl SceneSpec {
    /// Validate internal consistency before voxelization or export.
    pub fn validate(&self) -> CoreResult<()> {
        if !(0.05..=0.999).contains(&self.sim.cfl_safety) {
            return Err(CoreError::InvalidScene(format!(
                "cfl_safety must be in (0.05, 0.999], got {}",
                self.sim.cfl_safety
            )));
        }
        if self.sim.max_steps == 0 {
            return Err(CoreError::InvalidScene(
                "max_steps must be greater than 0".into(),
            ));
        }

        // Verify CPML thickness fits inside grid along each axis.
        let check_pml = |axis: char,
                         n: usize,
                         lo: BoundaryType,
                         hi: BoundaryType|
         -> CoreResult<()> {
            let c_lo = match lo {
                BoundaryType::Cpml { cells } => cells,
                _ => 0,
            };
            let c_hi = match hi {
                BoundaryType::Cpml { cells } => cells,
                _ => 0,
            };
            if c_lo + c_hi + 2 >= n {
                return Err(CoreError::InvalidScene(format!(
                    "CPML thickness ({c_lo} + {c_hi}) leaves no interior along {axis}-axis (len {n})"
                )));
            }
            Ok(())
        };
        check_pml(
            'x',
            self.grid.nx(),
            self.boundaries.xmin,
            self.boundaries.xmax,
        )?;
        check_pml(
            'y',
            self.grid.ny(),
            self.boundaries.ymin,
            self.boundaries.ymax,
        )?;
        check_pml(
            'z',
            self.grid.nz(),
            self.boundaries.zmin,
            self.boundaries.zmax,
        )?;

        Ok(())
    }
}
