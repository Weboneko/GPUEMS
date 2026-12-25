//! Extensible, versioned JSON part library (`*.part.json`) for custom RF & antenna components.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::schema::Substrate;

/// Current custom part JSON schema version.
pub const PART_SCHEMA_VERSION: u32 = 1;

/// Editable numeric parameter metadata inside a `*.part.json` definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartParamSpec {
    pub default: f64,
    #[serde(default = "default_param_min")]
    pub min: f64,
    #[serde(default = "default_param_max")]
    pub max: f64,
    #[serde(default = "default_param_step")]
    pub step: f64,
    #[serde(default)]
    pub unit: String,
}

fn default_param_min() -> f64 {
    0.0
}
fn default_param_max() -> f64 {
    200.0
}
fn default_param_step() -> f64 {
    0.05
}

/// Schematic & physical pin declaration for a custom part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartPinSpec {
    pub name: String,
    /// Schematic grid offset relative to component center before rotation.
    pub grid_dx: i32,
    pub grid_dy: i32,
    /// Physical local X coordinate expression [mm] relative to part origin.
    #[serde(default = "zero_expr")]
    pub phys_x: String,
    /// Physical local Y coordinate expression [mm] relative to part origin.
    #[serde(default = "zero_expr")]
    pub phys_y: String,
}

fn zero_expr() -> String {
    "0".into()
}

/// Declarative 2D/3D parametric geometry primitive inside a `*.part.json` definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PartGeomSpec {
    /// 2D PEC copper rectangle on top (`z = h`) or bottom (`z = 0`) of substrate [mm].
    CopperRect {
        x0: String,
        y0: String,
        x1: String,
        y1: String,
    },
    /// Dielectric/air cutout overriding lower-priority copper (for slots, notches, CPW gaps) [mm].
    CopperCutout {
        x0: String,
        y0: String,
        x1: String,
        y1: String,
    },
    /// Vertical PEC via from ground (`z = 0`) to top copper (`z = h`) [mm].
    Via {
        x: String,
        y: String,
        radius: String,
    },
    /// Arbitrary 3D box in local mm coordinates (`material`: `"copper"` | `"substrate"` | `"air"`).
    Box3d {
        x0: String,
        y0: String,
        z0: String,
        x1: String,
        y1: String,
        z1: String,
        #[serde(default = "default_copper_mat")]
        material: String,
    },
    /// Arbitrary 3D cylinder in local mm coordinates (`material`: `"copper"` | `"substrate"`).
    Cylinder3d {
        x0: String,
        y0: String,
        z0: String,
        x1: String,
        y1: String,
        z1: String,
        radius: String,
        #[serde(default = "default_copper_mat")]
        material: String,
    },
}

fn default_copper_mat() -> String {
    "copper".into()
}

/// Optional `<2 ms` fast analytical RF model for live schematic preview.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PartAnalyticalModel {
    /// Inset-fed rectangular microstrip patch cavity / transmission-line model.
    PatchCavity {
        w_expr: String,
        l_expr: String,
        #[serde(default = "zero_expr")]
        inset_expr: String,
    },
    /// Series R-L-C equivalent between pin 0 and pin 1 (or to ground if 1-pin).
    SeriesRlc {
        #[serde(default = "zero_expr")]
        r_expr: String,
        #[serde(default = "zero_expr")]
        l_nh_expr: String,
        #[serde(default = "zero_expr")]
        c_pf_expr: String,
    },
    /// Shunt R-L-C equivalent from pin 0 to ground.
    ShuntRlc {
        #[serde(default = "zero_expr")]
        r_expr: String,
        #[serde(default = "zero_expr")]
        l_nh_expr: String,
        #[serde(default = "zero_expr")]
        c_pf_expr: String,
    },
    /// Open-circuited microstrip stub from pin 0.
    OpenStub { w_expr: String, l_expr: String },
    /// Short-circuited microstrip stub from pin 0.
    ShortStub { w_expr: String, l_expr: String },
    /// Pure 3D EM geometry (open/pass-through in fast analytical preview, full-wave in 3D EM).
    #[default]
    EmOnly,
}

/// Versioned custom RF/antenna part definition loaded from `*.part.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartDefinition {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_prefix")]
    pub designator_prefix: String,
    #[serde(default)]
    pub params: BTreeMap<String, PartParamSpec>,
    #[serde(default)]
    pub pins: Vec<PartPinSpec>,
    #[serde(default)]
    pub geometry: Vec<PartGeomSpec>,
    #[serde(default)]
    pub analytical_model: PartAnalyticalModel,
}

fn default_category() -> String {
    "antenna".into()
}
fn default_prefix() -> String {
    "ANT".into()
}

impl PartDefinition {
    pub fn default_param_values(&self) -> BTreeMap<String, f64> {
        self.params
            .iter()
            .map(|(k, spec)| (k.clone(), spec.default))
            .collect()
    }

    pub fn build_vars(
        &self,
        overrides: &BTreeMap<String, f64>,
        sub: &Substrate,
    ) -> BTreeMap<String, f64> {
        let mut vars = self.default_param_values();
        for (k, &v) in overrides {
            vars.insert(k.clone(), v);
        }
        vars.insert("h_mm".into(), sub.h_mm);
        vars.insert("eps_r".into(), sub.eps_r);
        vars.insert("pi".into(), std::f64::consts::PI);
        vars
    }

    /// Starter template written when the user clicks `+ NEW PART` in Schematic Mode.
    pub fn starter_template(id: &str, name: &str) -> Self {
        let mut params = BTreeMap::new();
        params.insert(
            "patch_w_mm".into(),
            PartParamSpec {
                default: 18.27,
                min: 2.0,
                max: 120.0,
                step: 0.05,
                unit: "mm".into(),
            },
        );
        params.insert(
            "patch_l_mm".into(),
            PartParamSpec {
                default: 14.64,
                min: 2.0,
                max: 120.0,
                step: 0.05,
                unit: "mm".into(),
            },
        );
        params.insert(
            "inset_mm".into(),
            PartParamSpec {
                default: 4.20,
                min: 0.0,
                max: 12.0,
                step: 0.05,
                unit: "mm".into(),
            },
        );
        params.insert(
            "gap_mm".into(),
            PartParamSpec {
                default: 0.50,
                min: 0.1,
                max: 4.0,
                step: 0.02,
                unit: "mm".into(),
            },
        );
        params.insert(
            "feed_w_mm".into(),
            PartParamSpec {
                default: 0.51,
                min: 0.1,
                max: 6.0,
                step: 0.02,
                unit: "mm".into(),
            },
        );
        params.insert(
            "feed_l_mm".into(),
            PartParamSpec {
                default: 3.00,
                min: 0.2,
                max: 25.0,
                step: 0.05,
                unit: "mm".into(),
            },
        );

        Self {
            schema_version: PART_SCHEMA_VERSION,
            id: id.into(),
            name: name.into(),
            category: "antenna".into(),
            description: "Custom inset-fed rectangular patch antenna".into(),
            designator_prefix: "ANT".into(),
            params,
            pins: vec![PartPinSpec {
                name: "feed".into(),
                grid_dx: -2,
                grid_dy: 0,
                phys_x: "-feed_l_mm".into(),
                phys_y: "0".into(),
            }],
            geometry: vec![
                PartGeomSpec::CopperRect {
                    x0: "-feed_l_mm".into(),
                    y0: "-0.5*feed_w_mm".into(),
                    x1: "inset_mm".into(),
                    y1: "0.5*feed_w_mm".into(),
                },
                PartGeomSpec::CopperRect {
                    x0: "0".into(),
                    y0: "-0.5*patch_w_mm".into(),
                    x1: "patch_l_mm".into(),
                    y1: "-0.5*feed_w_mm - gap_mm".into(),
                },
                PartGeomSpec::CopperRect {
                    x0: "0".into(),
                    y0: "0.5*feed_w_mm + gap_mm".into(),
                    x1: "patch_l_mm".into(),
                    y1: "0.5*patch_w_mm".into(),
                },
                PartGeomSpec::CopperRect {
                    x0: "inset_mm".into(),
                    y0: "-0.5*patch_w_mm".into(),
                    x1: "patch_l_mm".into(),
                    y1: "0.5*patch_w_mm".into(),
                },
            ],
            analytical_model: PartAnalyticalModel::PatchCavity {
                w_expr: "patch_w_mm".into(),
                l_expr: "patch_l_mm".into(),
                inset_expr: "inset_mm".into(),
            },
        }
    }
}

/// Evaluated local 2D preview shapes for rendering a custom part in palette, canvas, or layout.
#[derive(Debug, Clone, Default)]
pub struct EvaluatedPart2D {
    pub copper_rects: Vec<[f64; 4]>,
    pub cutouts: Vec<[f64; 4]>,
    pub vias: Vec<(f64, f64, f64)>,
    pub pins: Vec<(f64, f64)>,
}

/// Evaluate local 2D geometry of a `PartDefinition` for visual preview or layout placement.
pub fn evaluate_part_2d(
    def: &PartDefinition,
    overrides: &BTreeMap<String, f64>,
    sub: &Substrate,
) -> EvaluatedPart2D {
    let vars = def.build_vars(overrides, sub);
    let mut out = EvaluatedPart2D::default();

    for g in &def.geometry {
        match g {
            PartGeomSpec::CopperRect { x0, y0, x1, y1 } => {
                let ax = eval_expr(x0, &vars);
                let ay = eval_expr(y0, &vars);
                let bx = eval_expr(x1, &vars);
                let by = eval_expr(y1, &vars);
                out.copper_rects
                    .push([ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)]);
            }
            PartGeomSpec::CopperCutout { x0, y0, x1, y1 } => {
                let ax = eval_expr(x0, &vars);
                let ay = eval_expr(y0, &vars);
                let bx = eval_expr(x1, &vars);
                let by = eval_expr(y1, &vars);
                out.cutouts
                    .push([ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)]);
            }
            PartGeomSpec::Via { x, y, radius } => {
                out.vias.push((
                    eval_expr(x, &vars),
                    eval_expr(y, &vars),
                    eval_expr(radius, &vars).max(0.05),
                ));
            }
            PartGeomSpec::Box3d { x0, y0, x1, y1, .. } => {
                let ax = eval_expr(x0, &vars);
                let ay = eval_expr(y0, &vars);
                let bx = eval_expr(x1, &vars);
                let by = eval_expr(y1, &vars);
                out.copper_rects
                    .push([ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)]);
            }
            PartGeomSpec::Cylinder3d {
                x0,
                y0,
                x1,
                y1,
                radius,
                ..
            } => {
                let r = eval_expr(radius, &vars).max(0.05);
                let cx = 0.5 * (eval_expr(x0, &vars) + eval_expr(x1, &vars));
                let cy = 0.5 * (eval_expr(y0, &vars) + eval_expr(y1, &vars));
                out.vias.push((cx, cy, r));
            }
        }
    }

    for pin in &def.pins {
        out.pins
            .push((eval_expr(&pin.phys_x, &vars), eval_expr(&pin.phys_y, &vars)));
    }
    out
}

/// Collection of custom `*.part.json` definitions loaded for the active project.
#[derive(Debug, Clone, Default)]
pub struct PartLibrary {
    pub parts: BTreeMap<String, PartDefinition>,
    pub load_errors: Vec<String>,
}

impl PartLibrary {
    pub fn get(&self, id: &str) -> Option<&PartDefinition> {
        self.parts.get(id)
    }

    pub fn insert(&mut self, def: PartDefinition) {
        self.parts.insert(def.id.clone(), def);
    }

    pub fn load_file(&mut self, path: &Path) -> Result<String, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let def: PartDefinition = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid part JSON {}: {e}", path.display()))?;
        if def.schema_version != PART_SCHEMA_VERSION {
            return Err(format!(
                "Unsupported part schema_version {} in {} (expected {})",
                def.schema_version,
                path.display(),
                PART_SCHEMA_VERSION
            ));
        }
        let id = def.id.clone();
        self.parts.insert(id.clone(), def);
        Ok(id)
    }

    /// Scan a directory for `*.part.json` files and load them cleanly.
    pub fn load_from_dir(&mut self, dir: &Path) {
        self.load_errors.clear();
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".part.json"))
            })
            .collect();
        paths.sort();
        for p in paths {
            if let Err(err) = self.load_file(&p) {
                self.load_errors.push(err);
            }
        }
    }
}

/// Safe, zero-dependency recursive-descent arithmetic expression evaluator.
/// Supports `+`, `-`, `*`, `/`, unary `+`/`-`, parentheses, float literals, and named variables.
pub fn eval_expr(input: &str, vars: &BTreeMap<String, f64>) -> f64 {
    let mut parser = ExprParser {
        bytes: input.as_bytes(),
        pos: 0,
        vars,
    };
    let val = parser.parse_add_sub();
    if val.is_finite() { val } else { 0.0 }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    vars: &'a BTreeMap<String, f64>,
}

impl<'a> ExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_add_sub(&mut self) -> f64 {
        let mut lhs = self.parse_mul_div();
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    lhs += self.parse_mul_div();
                }
                Some(b'-') => {
                    self.pos += 1;
                    lhs -= self.parse_mul_div();
                }
                _ => break,
            }
        }
        lhs
    }

    fn parse_mul_div(&mut self) -> f64 {
        let mut lhs = self.parse_unary();
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    lhs *= self.parse_unary();
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary();
                    lhs = if rhs.abs() > 1e-18 { lhs / rhs } else { 0.0 };
                }
                _ => break,
            }
        }
        lhs
    }

    fn parse_unary(&mut self) -> f64 {
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                -self.parse_unary()
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> f64 {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_add_sub();
                if self.peek() == Some(b')') {
                    self.pos += 1;
                }
                v
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let b = self.bytes[self.pos];
                    if b.is_ascii_digit()
                        || b == b'.'
                        || b == b'e'
                        || b == b'E'
                        || ((b == b'+' || b == b'-')
                            && self.pos > start
                            && matches!(self.bytes[self.pos - 1], b'e' | b'E'))
                    {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0)
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let name = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
                self.vars.get(name).copied().unwrap_or(0.0)
            }
            _ => 0.0,
        }
    }
}
