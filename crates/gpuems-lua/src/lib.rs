//! Sandboxed Luau scripting runtime (`mlua` + `luau`) for fast FDTD scene authoring.

pub mod error;
pub mod presets;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpuems_core::{
    Axis, Boundaries, BoundaryType, ExcitationSpec, FieldComponent, Grid3D, LumpedPortSpec,
    MaterialSpec, Nf2ffSpec, PrimitiveKind, PrimitiveSpec, ProbeSpec, SceneSpec, SimSettings,
    SourceSpec,
};
use mlua::{Lua, Result as LuaResult, Table, Value};
use serde::{Deserialize, Serialize};

pub use error::ScriptError;
pub use presets::{PRESETS, ScenePreset};

/// Tunable continuous parameter declared in a Luau script via `ems.param(name, default, opts)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDecl {
    pub name: String,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: Option<f64>,
    #[serde(default)]
    pub log: bool,
    pub unit: String,
}

impl ParamDecl {
    /// Clamp `raw` into `[min, max]` and snap to `step` grid (anchored at `min`) if configured.
    pub fn snap(&self, raw: f64) -> f64 {
        let clamped = raw.clamp(self.min, self.max);
        if let Some(step) = self.step
            && step > 0.0
            && step.is_finite()
        {
            let k = ((clamped - self.min) / step).round();
            (self.min + k * step).clamp(self.min, self.max)
        } else {
            clamped
        }
    }
}

/// Pre-FDTD geometric or DRC constraint recorded via `ems.constraint(name, margin_or_bool)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintEval {
    pub name: String,
    /// `>= 0.0` indicates feasible (safety margin); `< 0.0` indicates violation depth `|margin|`.
    pub margin: f64,
    pub satisfied: bool,
}

/// Output of evaluating a Luau scene script.
#[derive(Debug, Clone)]
pub struct EvalOutput {
    pub scene: SceneSpec,
    pub logs: Vec<String>,
    pub params: Vec<ParamDecl>,
    pub constraints: Vec<ConstraintEval>,
}

impl EvalOutput {
    /// Returns `true` if every declared `ems.constraint(...)` passed (or none were declared).
    pub fn all_constraints_satisfied(&self) -> bool {
        self.constraints.iter().all(|c| c.satisfied)
    }

    /// Total violation magnitude `sum(max(0, -margin))` across all failed constraints.
    pub fn constraint_violation(&self) -> f64 {
        self.constraints
            .iter()
            .filter(|c| !c.satisfied)
            .map(|c| (-c.margin).max(1e-6))
            .sum()
    }
}

/// Result of evaluating a Luau script in optimization/sweep mode, where failed `ems.constraint(...)`
/// checks may return early before calling `ems.grid(...)` without triggering a script error.
#[derive(Debug, Clone)]
pub enum OptEvalOutcome {
    Feasible(Box<EvalOutput>),
    Infeasible {
        constraints: Vec<ConstraintEval>,
        params: Vec<ParamDecl>,
        logs: Vec<String>,
        violation: f64,
    },
}

struct BuilderState {
    name: String,
    unit: f64,
    grid: Option<Grid3D>,
    materials: Vec<MaterialSpec>,
    primitives: Vec<PrimitiveSpec>,
    boundaries: Boundaries,
    excitation: ExcitationSpec,
    sources: Vec<SourceSpec>,
    ports: Vec<LumpedPortSpec>,
    probes: Vec<ProbeSpec>,
    nf2ff: Option<Nf2ffSpec>,
    sim: SimSettings,
    logs: Vec<String>,
    params: Vec<ParamDecl>,
    constraints: Vec<ConstraintEval>,
    overrides: HashMap<String, f64>,
}

impl Default for BuilderState {
    fn default() -> Self {
        Self {
            name: "Untitled Scene".into(),
            unit: 1.0,
            grid: None,
            materials: Vec::new(),
            primitives: Vec::new(),
            boundaries: Boundaries::all_cpml(8),
            excitation: ExcitationSpec::Gaussian {
                f0: 2.4e9,
                fc: 1.2e9,
            },
            sources: Vec::new(),
            ports: Vec::new(),
            probes: Vec::new(),
            nf2ff: None,
            sim: SimSettings::default(),
            logs: Vec::new(),
            params: Vec::new(),
            constraints: Vec::new(),
            overrides: HashMap::new(),
        }
    }
}

/// Evaluate a Luau script in a sandboxed VM and return the declarative `SceneSpec`.
pub fn eval_scene(source: &str) -> Result<EvalOutput, ScriptError> {
    eval_scene_named(source, "scene.luau")
}

/// Evaluate a Luau script with a custom chunk name for line-numbered diagnostics.
pub fn eval_scene_named(source: &str, chunk_name: &str) -> Result<EvalOutput, ScriptError> {
    eval_scene_with_params(source, chunk_name, &HashMap::new())
}

/// Evaluate a Luau script injecting optional parameter overrides for `ems.param(...)`.
pub fn eval_scene_with_params(
    source: &str,
    chunk_name: &str,
    overrides: &HashMap<String, f64>,
) -> Result<EvalOutput, ScriptError> {
    let lua = Lua::new();
    let state = Arc::new(Mutex::new(BuilderState {
        overrides: overrides.clone(),
        ..BuilderState::default()
    }));

    register_print(&lua, Arc::clone(&state)).map_err(ScriptError::from_mlua)?;
    register_ems_api(&lua, Arc::clone(&state)).map_err(ScriptError::from_mlua)?;

    // Enable Luau built-in sandbox mode (read-only globals/metatables, no unsafe OS access).
    lua.sandbox(true).map_err(ScriptError::from_mlua)?;

    lua.load(source)
        .set_name(chunk_name)
        .exec()
        .map_err(ScriptError::from_mlua)?;

    let mut st = state.lock().expect("builder mutex poisoned");
    let grid = st.grid.take().ok_or_else(|| {
        ScriptError::Scene(gpuems_core::CoreError::InvalidScene(
            "script did not define a grid (call ems.grid(...) or ems.uniform_grid(...))".into(),
        ))
    })?;

    let scene = SceneSpec {
        name: st.name.clone(),
        grid,
        materials: std::mem::take(&mut st.materials),
        primitives: std::mem::take(&mut st.primitives),
        boundaries: st.boundaries,
        excitation: st.excitation,
        sources: std::mem::take(&mut st.sources),
        ports: std::mem::take(&mut st.ports),
        probes: std::mem::take(&mut st.probes),
        nf2ff: st.nf2ff.take(),
        sim: st.sim.clone(),
    };
    scene.validate()?;

    Ok(EvalOutput {
        scene,
        logs: std::mem::take(&mut st.logs),
        params: std::mem::take(&mut st.params),
        constraints: std::mem::take(&mut st.constraints),
    })
}

/// Evaluate a Luau script for optimization/sweeps: checks `ems.constraint(...)` immediately
/// before scene validation so scripts can short-circuit infeasible geometries without wasted FDTD.
pub fn eval_scene_for_opt(
    source: &str,
    chunk_name: &str,
    overrides: &HashMap<String, f64>,
) -> Result<OptEvalOutcome, ScriptError> {
    let lua = Lua::new();
    let state = Arc::new(Mutex::new(BuilderState {
        overrides: overrides.clone(),
        ..BuilderState::default()
    }));

    register_print(&lua, Arc::clone(&state)).map_err(ScriptError::from_mlua)?;
    register_ems_api(&lua, Arc::clone(&state)).map_err(ScriptError::from_mlua)?;
    lua.sandbox(true).map_err(ScriptError::from_mlua)?;

    lua.load(source)
        .set_name(chunk_name)
        .exec()
        .map_err(ScriptError::from_mlua)?;

    let mut st = state.lock().expect("builder mutex poisoned");
    let constraints = std::mem::take(&mut st.constraints);
    let any_failed = constraints.iter().any(|c| !c.satisfied);
    if any_failed {
        let violation = constraints
            .iter()
            .filter(|c| !c.satisfied)
            .map(|c| (-c.margin).max(1e-6))
            .sum();
        return Ok(OptEvalOutcome::Infeasible {
            constraints,
            params: std::mem::take(&mut st.params),
            logs: std::mem::take(&mut st.logs),
            violation,
        });
    }

    let grid = st.grid.take().ok_or_else(|| {
        ScriptError::Scene(gpuems_core::CoreError::InvalidScene(
            "script did not define a grid (call ems.grid(...) or ems.uniform_grid(...))".into(),
        ))
    })?;

    let scene = SceneSpec {
        name: st.name.clone(),
        grid,
        materials: std::mem::take(&mut st.materials),
        primitives: std::mem::take(&mut st.primitives),
        boundaries: st.boundaries,
        excitation: st.excitation,
        sources: std::mem::take(&mut st.sources),
        ports: std::mem::take(&mut st.ports),
        probes: std::mem::take(&mut st.probes),
        nf2ff: st.nf2ff.take(),
        sim: st.sim.clone(),
    };
    scene.validate()?;

    Ok(OptEvalOutcome::Feasible(Box::new(EvalOutput {
        scene,
        logs: std::mem::take(&mut st.logs),
        params: std::mem::take(&mut st.params),
        constraints,
    })))
}

/// Rewrite the default numeric literal of matching `ems.param("NAME", <default>, ...)` calls
/// in a Luau source string while preserving comments, formatting, and option tables.
pub fn patch_luau_param_defaults(source: &str, values: &HashMap<String, f64>) -> String {
    if values.is_empty() {
        return source.to_owned();
    }
    let mut out = String::with_capacity(source.len() + 32);
    let bytes = source.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if source[i..].starts_with("ems.param") {
            let after_kw = i + "ems.param".len();
            // Skip whitespace to '('
            let mut j = after_kw;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    let name_start = j + 1;
                    let mut name_end = name_start;
                    while name_end < bytes.len() && bytes[name_end] != quote {
                        name_end += 1;
                    }
                    if name_end < bytes.len() {
                        let name = &source[name_start..name_end];
                        let mut k = name_end + 1;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < bytes.len() && bytes[k] == b',' {
                            k += 1;
                            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                                k += 1;
                            }
                            let num_start = k;
                            if k < bytes.len() && (bytes[k] == b'-' || bytes[k] == b'+') {
                                k += 1;
                            }
                            let mut saw_digit = false;
                            while k < bytes.len()
                                && (bytes[k].is_ascii_digit()
                                    || bytes[k] == b'.'
                                    || bytes[k] == b'e'
                                    || bytes[k] == b'E'
                                    || ((bytes[k] == b'-' || bytes[k] == b'+')
                                        && k > num_start
                                        && (bytes[k - 1] == b'e' || bytes[k - 1] == b'E')))
                            {
                                if bytes[k].is_ascii_digit() {
                                    saw_digit = true;
                                }
                                k += 1;
                            }
                            if saw_digit && let Some(&new_val) = values.get(name) {
                                out.push_str(&source[i..num_start]);
                                out.push_str(&format_clean_f64(new_val));
                                i = k;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn format_clean_f64(v: f64) -> String {
    let s = format!("{v:.4}");
    if s.contains('.') {
        let trimmed = s.trim_end_matches('0');
        if trimmed.ends_with('.') {
            format!("{trimmed}0")
        } else {
            trimmed.to_owned()
        }
    } else {
        s
    }
}

fn register_print(lua: &Lua, state: Arc<Mutex<BuilderState>>) -> LuaResult<()> {
    let print_fn = lua.create_function(move |_, args: mlua::Variadic<Value>| {
        let mut parts = Vec::with_capacity(args.len());
        for v in args {
            parts.push(format_lua_value(&v));
        }
        state.lock().unwrap().logs.push(parts.join("\t"));
        Ok(())
    })?;
    lua.globals().set("print", print_fn)?;
    Ok(())
}

fn register_ems_api(lua: &Lua, state: Arc<Mutex<BuilderState>>) -> LuaResult<()> {
    let ems = lua.create_table()?;

    // ems.name("...")
    {
        let st = Arc::clone(&state);
        ems.set(
            "name",
            lua.create_function(move |_, name: String| {
                st.lock().unwrap().name = name;
                Ok(())
            })?,
        )?;
    }

    // ems.param(name, default, { min = ..., max = ..., step = ..., log = false, unit = "mm" }) -> number
    {
        let st = Arc::clone(&state);
        ems.set(
            "param",
            lua.create_function(
                move |_, (name, default, opts): (String, f64, Option<Table>)| {
                    if !default.is_finite() {
                        return Err(mlua::Error::runtime(format!(
                            "ems.param('{name}'): default must be finite"
                        )));
                    }
                    let (min, max, step, log, unit) = if let Some(t) = opts {
                        let lo = t
                            .get::<Option<f64>>("min")?
                            .unwrap_or_else(|| (default * 0.5).min(default - 1.0));
                        let hi = t
                            .get::<Option<f64>>("max")?
                            .unwrap_or_else(|| (default * 1.5).max(default + 1.0));
                        let step = t.get::<Option<f64>>("step")?;
                        let log = t.get::<Option<bool>>("log")?.unwrap_or(false);
                        let unit = t.get::<Option<String>>("unit")?.unwrap_or_default();
                        (lo, hi, step, log, unit)
                    } else {
                        (
                            (default * 0.5).min(default - 1.0),
                            (default * 1.5).max(default + 1.0),
                            None,
                            false,
                            String::new(),
                        )
                    };
                    if !min.is_finite() || !max.is_finite() || min >= max {
                        return Err(mlua::Error::runtime(format!(
                            "ems.param('{name}'): invalid bounds [{min}, {max}]"
                        )));
                    }
                    if log && min <= 0.0 {
                        return Err(mlua::Error::runtime(format!(
                            "ems.param('{name}'): log = true requires min > 0 (got {min})"
                        )));
                    }
                    if let Some(s) = step
                        && (!s.is_finite() || s <= 0.0)
                    {
                        return Err(mlua::Error::runtime(format!(
                            "ems.param('{name}'): step must be finite and > 0 (got {s})"
                        )));
                    }

                    let mut guard = st.lock().unwrap();
                    if !guard.params.iter().any(|p| p.name == name) {
                        guard.params.push(ParamDecl {
                            name: name.clone(),
                            default,
                            min,
                            max,
                            step,
                            log,
                            unit,
                        });
                    }
                    let val = guard
                        .overrides
                        .get(&name)
                        .copied()
                        .unwrap_or(default)
                        .clamp(min, max);
                    Ok(val)
                },
            )?,
        )?;
    }

    // ems.constraint(name, margin_or_bool) -> bool (true if satisfied)
    {
        let st = Arc::clone(&state);
        ems.set(
            "constraint",
            lua.create_function(move |_, (name, val): (String, Value)| {
                let (margin, satisfied) = match val {
                    Value::Boolean(b) => (if b { 1.0 } else { -1.0 }, b),
                    Value::Integer(i) => {
                        let m = i as f64;
                        (m, m >= 0.0)
                    }
                    Value::Number(n) => {
                        if !n.is_finite() {
                            return Err(mlua::Error::runtime(format!(
                                "ems.constraint('{name}'): margin must be finite"
                            )));
                        }
                        (n, n >= 0.0)
                    }
                    other => {
                        return Err(mlua::Error::runtime(format!(
                            "ems.constraint('{name}'): expected number margin or boolean, got {other:?}"
                        )));
                    }
                };
                st.lock().unwrap().constraints.push(ConstraintEval {
                    name,
                    margin,
                    satisfied,
                });
                Ok(satisfied)
            })?,
        )?;
    }

    // ems.linspace(start, stop, count) -> { ... }
    ems.set(
        "linspace",
        lua.create_function(|lua, (start, stop, count): (f64, f64, usize)| {
            if count < 2 {
                return Err(mlua::Error::runtime("ems.linspace requires count >= 2"));
            }
            let tbl = lua.create_table_with_capacity(count, 0)?;
            let step = (stop - start) / (count - 1) as f64;
            for i in 0..count {
                tbl.raw_set(i + 1, start + step * i as f64)?;
            }
            Ok(tbl)
        })?,
    )?;

    // ems.grid({ x = {...}, y = {...}, z = {...}, unit = 1e-3 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "grid",
            lua.create_function(move |_, cfg: Table| {
                let unit: f64 = cfg.get::<Option<f64>>("unit")?.unwrap_or(1.0);
                if unit <= 0.0 || !unit.is_finite() {
                    return Err(mlua::Error::runtime("ems.grid: unit must be > 0"));
                }
                let x = read_f64_vec(&cfg.get::<Table>("x")?, unit)?;
                let y = read_f64_vec(&cfg.get::<Table>("y")?, unit)?;
                let z = read_f64_vec(&cfg.get::<Table>("z")?, unit)?;
                let grid = Grid3D::from_lines(x, y, z).map_err(mlua::Error::external)?;
                let mut guard = st.lock().unwrap();
                guard.unit = unit;
                guard.grid = Some(grid);
                Ok(())
            })?,
        )?;
    }

    // ems.uniform_grid({ nx = 64, ny = 64, nz = 64, dx = 1, dy = 1, dz = 1, unit = 1e-3 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "uniform_grid",
            lua.create_function(move |_, cfg: Table| {
                let unit: f64 = cfg.get::<Option<f64>>("unit")?.unwrap_or(1.0);
                let nx: usize = cfg.get("nx")?;
                let ny: usize = cfg.get("ny")?;
                let nz: usize = cfg.get("nz")?;
                let dx: f64 = cfg.get::<f64>("dx")? * unit;
                let dy: f64 = cfg.get::<Option<f64>>("dy")?.map_or(dx, |v| v * unit);
                let dz: f64 = cfg.get::<Option<f64>>("dz")?.map_or(dx, |v| v * unit);
                let grid =
                    Grid3D::uniform(nx, ny, nz, dx, dy, dz).map_err(mlua::Error::external)?;
                let mut guard = st.lock().unwrap();
                guard.unit = unit;
                guard.grid = Some(grid);
                Ok(())
            })?,
        )?;
    }

    // ems.material(name, { eps_r = ..., mu_r = ..., sigma = ..., sigma_m = ..., pec = ..., color = ... })
    {
        let st = Arc::clone(&state);
        ems.set(
            "material",
            lua.create_function(move |_, (name, cfg): (String, Table)| {
                let eps_r = cfg.get::<Option<f64>>("eps_r")?.unwrap_or(1.0);
                let mu_r = cfg.get::<Option<f64>>("mu_r")?.unwrap_or(1.0);
                let sigma_e = cfg
                    .get::<Option<f64>>("sigma")?
                    .or(cfg.get::<Option<f64>>("sigma_e")?)
                    .unwrap_or(0.0);
                let sigma_m = cfg.get::<Option<f64>>("sigma_m")?.unwrap_or(0.0);
                let pec = cfg.get::<Option<bool>>("pec")?.unwrap_or(false);
                let color = match cfg.get::<Option<Table>>("color")? {
                    Some(t) => Some([
                        t.get::<f32>(1)?,
                        t.get::<f32>(2)?,
                        t.get::<f32>(3)?,
                        t.get::<Option<f32>>(4)?.unwrap_or(0.85),
                    ]),
                    None => None,
                };
                st.lock().unwrap().materials.push(MaterialSpec {
                    name,
                    eps_r,
                    mu_r,
                    sigma_e,
                    sigma_m,
                    pec,
                    color,
                });
                Ok(())
            })?,
        )?;
    }

    // ems.box(mat, { start = {x,y,z}, stop = {x,y,z}, priority = 0 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "box",
            lua.create_function(move |_, (material, cfg): (String, Table)| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let start = read_vec3(&cfg.get::<Table>("start")?, u)?;
                let stop = read_vec3(&cfg.get::<Table>("stop")?, u)?;
                let priority = cfg.get::<Option<i32>>("priority")?.unwrap_or(0);
                guard.primitives.push(PrimitiveSpec {
                    material,
                    priority,
                    kind: PrimitiveKind::Box3D { start, stop },
                });
                Ok(())
            })?,
        )?;
    }

    // ems.cylinder(mat, { start = {x,y,z}, stop = {x,y,z}, radius = r, priority = 0 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "cylinder",
            lua.create_function(move |_, (material, cfg): (String, Table)| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let start = read_vec3(&cfg.get::<Table>("start")?, u)?;
                let stop = read_vec3(&cfg.get::<Table>("stop")?, u)?;
                let radius = cfg.get::<f64>("radius")? * u;
                let priority = cfg.get::<Option<i32>>("priority")?.unwrap_or(0);
                guard.primitives.push(PrimitiveSpec {
                    material,
                    priority,
                    kind: PrimitiveKind::Cylinder {
                        start,
                        stop,
                        radius,
                    },
                });
                Ok(())
            })?,
        )?;
    }

    // ems.sphere(mat, { center = {x,y,z}, radius = r, priority = 0 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "sphere",
            lua.create_function(move |_, (material, cfg): (String, Table)| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let center = read_vec3(&cfg.get::<Table>("center")?, u)?;
                let radius = cfg.get::<f64>("radius")? * u;
                let priority = cfg.get::<Option<i32>>("priority")?.unwrap_or(0);
                guard.primitives.push(PrimitiveSpec {
                    material,
                    priority,
                    kind: PrimitiveKind::Sphere { center, radius },
                });
                Ok(())
            })?,
        )?;
    }

    // ems.boundaries({ xmin = "cpml", ..., pml_cells = 8 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "boundaries",
            lua.create_function(move |_, cfg: Table| {
                let pml_cells = cfg.get::<Option<usize>>("pml_cells")?.unwrap_or(8);
                let mut guard = st.lock().unwrap();
                let parse_side = |key: &str, default: BoundaryType| -> LuaResult<BoundaryType> {
                    match cfg.get::<Option<String>>(key)? {
                        Some(s) => parse_boundary(&s, pml_cells),
                        None => Ok(default),
                    }
                };
                let b = guard.boundaries;
                guard.boundaries = Boundaries {
                    xmin: parse_side("xmin", b.xmin)?,
                    xmax: parse_side("xmax", b.xmax)?,
                    ymin: parse_side("ymin", b.ymin)?,
                    ymax: parse_side("ymax", b.ymax)?,
                    zmin: parse_side("zmin", b.zmin)?,
                    zmax: parse_side("zmax", b.zmax)?,
                };
                Ok(())
            })?,
        )?;
    }

    // ems.excite_gaussian({ f0 = ..., fc = ... })
    {
        let st = Arc::clone(&state);
        ems.set(
            "excite_gaussian",
            lua.create_function(move |_, cfg: Table| {
                let f0 = cfg.get::<Option<f64>>("f0")?.unwrap_or(0.0);
                let fc = cfg.get::<f64>("fc")?;
                st.lock().unwrap().excitation = ExcitationSpec::Gaussian { f0, fc };
                Ok(())
            })?,
        )?;
    }

    // ems.excite_sinusoid({ f0 = ... })
    {
        let st = Arc::clone(&state);
        ems.set(
            "excite_sinusoid",
            lua.create_function(move |_, cfg: Table| {
                let f0 = cfg.get::<f64>("f0")?;
                st.lock().unwrap().excitation = ExcitationSpec::Sinusoid { f0 };
                Ok(())
            })?,
        )?;
    }

    // ems.excite_dirac()
    {
        let st = Arc::clone(&state);
        ems.set(
            "excite_dirac",
            lua.create_function(move |_, ()| {
                st.lock().unwrap().excitation = ExcitationSpec::Dirac;
                Ok(())
            })?,
        )?;
    }

    // ems.source({ field = "ez", start = {x,y,z}, stop = {x,y,z}, amplitude = 1.0, hard = false })
    {
        let st = Arc::clone(&state);
        ems.set(
            "source",
            lua.create_function(move |_, cfg: Table| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let field_s: String = cfg.get("field")?;
                let field = parse_field(&field_s)?;
                let start = read_vec3(&cfg.get::<Table>("start")?, u)?;
                let stop = match cfg.get::<Option<Table>>("stop")? {
                    Some(t) => read_vec3(&t, u)?,
                    None => start,
                };
                let amplitude = cfg.get::<Option<f32>>("amplitude")?.unwrap_or(1.0);
                let hard = cfg.get::<Option<bool>>("hard")?.unwrap_or(false);
                guard.sources.push(SourceSpec {
                    field,
                    start,
                    stop,
                    amplitude,
                    hard,
                });
                Ok(())
            })?,
        )?;
    }

    // ems.lumped_port({ id = 1, r = 50, axis = "z", start = ..., stop = ..., excite = true, amplitude = 1 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "lumped_port",
            lua.create_function(move |_, cfg: Table| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let id = cfg.get::<Option<u32>>("id")?.unwrap_or(1);
                let resistance = cfg.get::<Option<f64>>("r")?.unwrap_or(50.0);
                let axis_s: String = cfg.get("axis")?;
                let axis = parse_axis(&axis_s)?;
                let start = read_vec3(&cfg.get::<Table>("start")?, u)?;
                let stop = read_vec3(&cfg.get::<Table>("stop")?, u)?;
                let excite = cfg.get::<Option<bool>>("excite")?.unwrap_or(true);
                let amplitude = cfg.get::<Option<f32>>("amplitude")?.unwrap_or(1.0);
                guard.ports.push(LumpedPortSpec {
                    id,
                    resistance,
                    axis,
                    start,
                    stop,
                    excite,
                    amplitude,
                });
                Ok(())
            })?,
        )?;
    }

    // ems.probe({ name = "p1", pos = {x,y,z}, field = "ez" })
    {
        let st = Arc::clone(&state);
        ems.set(
            "probe",
            lua.create_function(move |_, cfg: Table| {
                let mut guard = st.lock().unwrap();
                let u = guard.unit;
                let name: String = cfg.get("name")?;
                let pos = read_vec3(&cfg.get::<Table>("pos")?, u)?;
                let field_s: String = cfg.get("field")?;
                let field = parse_field(&field_s)?;
                guard.probes.push(ProbeSpec { name, pos, field });
                Ok(())
            })?,
        )?;
    }

    // ems.nf2ff({ freqs = { 2.4e9 }, margin = 2 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "nf2ff",
            lua.create_function(move |_, cfg: Table| {
                let freqs_tbl: Table = cfg.get("freqs")?;
                let freqs_hz = read_f64_vec(&freqs_tbl, 1.0)?;
                let margin_cells = cfg.get::<Option<usize>>("margin")?.unwrap_or(2);
                st.lock().unwrap().nf2ff = Some(Nf2ffSpec {
                    freqs_hz,
                    margin_cells,
                });
                Ok(())
            })?,
        )?;
    }

    // ems.sim({ max_steps = 2000, end_energy_db = -50, cfl_safety = 0.98 })
    {
        let st = Arc::clone(&state);
        ems.set(
            "sim",
            lua.create_function(move |_, cfg: Table| {
                let mut guard = st.lock().unwrap();
                if let Some(v) = cfg.get::<Option<usize>>("max_steps")? {
                    guard.sim.max_steps = v;
                }
                if let Some(v) = cfg.get::<Option<f32>>("end_energy_db")? {
                    guard.sim.end_energy_db = v;
                }
                if let Some(v) = cfg.get::<Option<f64>>("cfl_safety")? {
                    guard.sim.cfl_safety = v;
                }
                Ok(())
            })?,
        )?;
    }

    lua.globals().set("ems", ems)?;
    Ok(())
}

fn read_f64_vec(tbl: &Table, scale: f64) -> LuaResult<Vec<f64>> {
    let len = tbl.raw_len();
    let mut out = Vec::with_capacity(len);
    for i in 1..=len {
        let v: f64 = tbl.raw_get(i)?;
        out.push(v * scale);
    }
    Ok(out)
}

fn read_vec3(tbl: &Table, scale: f64) -> LuaResult<[f64; 3]> {
    Ok([
        tbl.get::<f64>(1)? * scale,
        tbl.get::<f64>(2)? * scale,
        tbl.get::<f64>(3)? * scale,
    ])
}

fn parse_boundary(s: &str, pml_cells: usize) -> LuaResult<BoundaryType> {
    match s.to_ascii_lowercase().as_str() {
        "pec" => Ok(BoundaryType::Pec),
        "pmc" => Ok(BoundaryType::Pmc),
        "cpml" | "pml" | "pml_8" => Ok(BoundaryType::Cpml { cells: pml_cells }),
        other => Err(mlua::Error::runtime(format!(
            "unknown boundary condition '{other}' (expected 'pec', 'pmc', or 'cpml')"
        ))),
    }
}

fn parse_axis(s: &str) -> LuaResult<Axis> {
    match s.to_ascii_lowercase().as_str() {
        "x" => Ok(Axis::X),
        "y" => Ok(Axis::Y),
        "z" => Ok(Axis::Z),
        other => Err(mlua::Error::runtime(format!(
            "unknown axis '{other}' (expected 'x', 'y', or 'z')"
        ))),
    }
}

fn parse_field(s: &str) -> LuaResult<FieldComponent> {
    match s.to_ascii_lowercase().as_str() {
        "ex" => Ok(FieldComponent::Ex),
        "ey" => Ok(FieldComponent::Ey),
        "ez" => Ok(FieldComponent::Ez),
        "hx" => Ok(FieldComponent::Hx),
        "hy" => Ok(FieldComponent::Hy),
        "hz" => Ok(FieldComponent::Hz),
        other => Err(mlua::Error::runtime(format!(
            "unknown field component '{other}' (expected ex/ey/ez/hx/hy/hz)"
        ))),
    }
}

fn format_lua_value(v: &Value) -> String {
    match v {
        Value::Nil => "nil".into(),
        Value::Boolean(b) => b.to_string(),
        Value::Integer(i) => i.to_string(),
        Value::Number(n) => format!("{n}"),
        Value::String(s) => s.to_string_lossy(),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_core::CompiledScene;

    #[test]
    fn all_builtin_presets_compile() {
        for preset in PRESETS {
            let out = eval_scene_named(preset.source, preset.id)
                .unwrap_or_else(|e| panic!("preset '{}' failed: {e}", preset.id));
            assert!(
                !out.logs.is_empty(),
                "preset '{}' should log a status message",
                preset.id
            );
            let compiled = CompiledScene::compile(&out.scene)
                .unwrap_or_else(|e| panic!("preset '{}' compile failed: {e}", preset.id));
            assert!(compiled.dt > 0.0);
            assert!(
                !compiled.sources.is_empty(),
                "preset '{}' should have at least one source",
                preset.id
            );
        }
    }

    #[test]
    fn syntax_error_reports_line_number() {
        let bad = "local x = 1\nlocal y = 2\nlocal z = @@@\n";
        let err = eval_scene(bad).unwrap_err();
        assert_eq!(err.line(), Some(3), "raw error: {err:?}");
    }

    #[test]
    fn sandbox_blocks_os_and_io() {
        let script = r#"
ems.uniform_grid({ nx = 8, ny = 8, nz = 8, dx = 1e-3 })
ems.boundaries({ xmin = "pec", xmax = "pec", ymin = "pec", ymax = "pec", zmin = "pec", zmax = "pec" })
assert(io == nil, "io must not exist in Luau sandbox")
assert(os.execute == nil, "os.execute must not exist in Luau sandbox")
"#;
        eval_scene(script).unwrap();
    }

    #[test]
    fn manager_tree_5g8_project_compiles_all_modes() {
        let src = include_str!("../../../examples/manager_tree_5g8/scene.luau");
        for (mode, expected_segs) in [
            ("phase-trim", 125usize),
            ("2d-taper", 93usize),
            ("row-taper", 93usize),
            ("uniform", 61usize),
        ] {
            let mod_src = src.replace(
                "local MODE: string = \"phase-trim\"",
                &format!("local MODE: string = \"{mode}\""),
            );
            // Use coarser mesh in unit test so voxelization stays fast while checking exact geometry/ports
            let fast_src = mod_src.replace(
                "local FEATURE_MM: number = 0.25",
                "local FEATURE_MM: number = 0.80",
            );
            let out = eval_scene_named(&fast_src, mode)
                .unwrap_or_else(|e| panic!("manager_tree mode '{mode}' failed: {e}"));
            assert_eq!(
                out.scene.ports.len(),
                17,
                "mode '{mode}' should have 17 lumped ports"
            );
            // primitives = teflon + ground + copper segments
            assert_eq!(
                out.scene.primitives.len(),
                expected_segs + 2,
                "mode '{mode}' expected {expected_segs} copper segments"
            );
            let compiled = CompiledScene::compile(&out.scene)
                .unwrap_or_else(|e| panic!("manager_tree '{mode}' compile failed: {e}"));
            assert!(compiled.dt > 0.0);
        }
    }

    #[test]
    fn patch_array_4x4_5g8_project_compiles_both_variants() {
        // Full 4x4 single-layer coplanar patch array (coarse test mesh for fast CI voxelization)
        let full_src = include_str!("../../../examples/patch_array_4x4_5g8/scene.luau").replace(
            "local FEATURE_MM: number = 0.35",
            "local FEATURE_MM: number = 1.00",
        );
        let full = eval_scene_named(&full_src, "patch_array_4x4")
            .expect("4x4 patch array Luau should evaluate cleanly");
        assert_eq!(full.scene.ports.len(), 1);
        assert!(full.scene.nf2ff.is_some());
        // teflon + ground + 125 feed segs + 16*4 inset patch boxes = 191 primitives
        assert_eq!(full.scene.primitives.len(), 191);
        let full_compiled = CompiledScene::compile(&full.scene).unwrap();
        assert!(full_compiled.dt > 0.0);

        // Single 5.8 GHz inset-fed patch variant
        let single_src = include_str!("../../../examples/patch_array_4x4_5g8/single_patch.luau");
        let single = eval_scene_named(single_src, "single_patch")
            .expect("single patch Luau should evaluate cleanly");
        assert_eq!(single.scene.ports.len(), 1);
        assert!(single.scene.nf2ff.is_some());
        let single_compiled = CompiledScene::compile(&single.scene).unwrap();
        assert!(single_compiled.dt > 0.0);
    }

    #[test]
    fn ems_param_introspection_override_and_source_patch() {
        let src = r#"
local L = ems.param("PATCH_L", 13.5, { min = 11.0, max = 16.0, unit = "mm" })
local W = ems.param("PATCH_W", 16.5, { min = 12.0, max = 20.0 })
ems.uniform_grid({ nx = 10, ny = 10, nz = 10, dx = 1e-3 })
ems.boundaries({ xmin = "pec", xmax = "pec", ymin = "pec", ymax = "pec", zmin = "pec", zmax = "pec" })
ems.material("cu", { pec = true })
ems.box("cu", { start = { -W * 0.1e-3, -L * 0.1e-3, 0 }, stop = { W * 0.1e-3, L * 0.1e-3, 0 } })
print(string.format("L=%.3f,W=%.3f", L, W))
"#;
        let base = eval_scene(src).expect("base eval");
        assert_eq!(base.params.len(), 2);
        assert_eq!(base.params[0].name, "PATCH_L");
        assert_eq!(base.params[0].unit, "mm");
        assert_eq!(base.logs[0], "L=13.500,W=16.500");

        let mut ov = HashMap::new();
        ov.insert("PATCH_L".to_owned(), 14.25);
        ov.insert("PATCH_W".to_owned(), 999.0); // clamped to max = 20.0
        let overridden = eval_scene_with_params(src, "test.luau", &ov).expect("override eval");
        assert_eq!(overridden.logs[0], "L=14.250,W=20.000");

        let mut patch_vals = HashMap::new();
        patch_vals.insert("PATCH_L".to_owned(), 13.44);
        patch_vals.insert("PATCH_W".to_owned(), 16.5);
        let patched = patch_luau_param_defaults(src, &patch_vals);
        assert!(patched.contains("ems.param(\"PATCH_L\", 13.44, { min = 11.0"));
        assert!(patched.contains("ems.param(\"PATCH_W\", 16.5, { min = 12.0"));
        let re_eval = eval_scene(&patched).expect("patched eval");
        assert_eq!(re_eval.logs[0], "L=13.440,W=16.500");
    }

    #[test]
    fn ems_param_log_step_and_constraints_work() {
        let src = r#"
local L = ems.param("PATCH_L", 13.5, { min = 10.0, max = 16.0, step = 0.05, unit = "mm" })
local G = ems.param("GAP_W", 0.25, { min = 0.08, max = 2.0, log = true, unit = "mm" })
local inset = ems.param("INSET", 4.0, { min = 1.0, max = 9.0, unit = "mm" })

local ok1 = ems.constraint("inset_limit", 0.45 * L - inset)
local ok2 = ems.constraint("min_gap", G >= 0.12)
if not (ok1 and ok2) then
    return
end

ems.uniform_grid({ nx = 8, ny = 8, nz = 8, dx = 1e-3 })
ems.boundaries({ xmin = "pec", xmax = "pec", ymin = "pec", ymax = "pec", zmin = "pec", zmax = "pec" })
"#;
        // Feasible default case
        let feas = eval_scene_for_opt(src, "test.luau", &HashMap::new()).expect("feasible");
        match feas {
            OptEvalOutcome::Feasible(out) => {
                assert_eq!(out.params.len(), 3);
                assert_eq!(out.params[0].step, Some(0.05));
                assert!(!out.params[0].log);
                assert!(out.params[1].log);
                assert!(out.all_constraints_satisfied());
                assert!((out.params[0].snap(13.524) - 13.50).abs() < 1e-9);
                assert!((out.params[0].snap(13.526) - 13.55).abs() < 1e-9);
            }
            OptEvalOutcome::Infeasible { .. } => panic!("expected feasible"),
        }

        // Infeasible override case (early return before grid should NOT error!)
        let mut bad_ov = HashMap::new();
        bad_ov.insert("INSET".into(), 8.0); // 0.45 * 13.5 - 8.0 = -1.925
        bad_ov.insert("GAP_W".into(), 0.10); // < 0.12 -> false (-1.0)
        let infeas = eval_scene_for_opt(src, "test.luau", &bad_ov).expect("infeasible ok");
        match infeas {
            OptEvalOutcome::Infeasible {
                constraints,
                violation,
                ..
            } => {
                assert_eq!(constraints.len(), 2);
                assert!(!constraints[0].satisfied);
                assert!(!constraints[1].satisfied);
                assert!((violation - 2.925).abs() < 1e-6);
            }
            OptEvalOutcome::Feasible(_) => panic!("expected infeasible"),
        }

        // Invalid log param with min <= 0 must error
        let bad_log = r#"local x = ems.param("X", 1.0, { min = 0.0, max = 5.0, log = true })"#;
        assert!(eval_scene(bad_log).is_err());
    }
}
