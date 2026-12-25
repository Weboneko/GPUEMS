//! 1D / 2D Parametric Sweep grid generator and Sensitivity Tornado calculator
//! (standardized Ridge OLS partial slopes + Spearman rank correlations + GP ARD weights).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::linalg::{cholesky_solve, cholesky_with_jitter};
use crate::space::ParameterSpace;

/// Configuration for a 1D or 2D parametric sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepConfig {
    pub param_x: String,
    pub steps_x: usize,
    /// If `Some(name)`, runs a 2D Cartesian grid sweep (`steps_x * steps_y`).
    pub param_y: Option<String>,
    pub steps_y: usize,
    pub use_coarse: bool,
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            param_x: String::new(),
            steps_x: 11,
            param_y: None,
            steps_y: 7,
            use_coarse: true,
        }
    }
}

/// One point in a 1D or 2D parametric sweep.
#[derive(Debug, Clone)]
pub struct SweepPoint {
    pub ix: usize,
    pub iy: usize,
    pub val_x: f64,
    pub val_y: Option<f64>,
    pub params: HashMap<String, f64>,
}

/// Generated 1D or 2D sweep axes and ordered grid points.
#[derive(Debug, Clone)]
pub struct SweepGrid {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub points: Vec<SweepPoint>,
}

/// Build the ordered list of parameter maps for a 1D or 2D sweep.
pub fn build_sweep_grid(space: &ParameterSpace, cfg: &SweepConfig) -> Result<SweepGrid, String> {
    let base = space.default_map();
    let spec_x = space
        .specs
        .iter()
        .find(|s| s.name == cfg.param_x)
        .ok_or_else(|| format!("sweep parameter '{}' not found", cfg.param_x))?;
    let xs = spec_x.sweep_values(cfg.steps_x.clamp(2, 61));

    if let Some(ref py) = cfg.param_y
        && !py.is_empty()
        && py != &cfg.param_x
    {
        let spec_y = space
            .specs
            .iter()
            .find(|s| s.name == *py)
            .ok_or_else(|| format!("sweep Y parameter '{py}' not found"))?;
        let ys = spec_y.sweep_values(cfg.steps_y.clamp(2, 41));
        let mut pts = Vec::with_capacity(xs.len() * ys.len());
        for (iy, &vy) in ys.iter().enumerate() {
            for (ix, &vx) in xs.iter().enumerate() {
                let mut map = base.clone();
                map.insert(spec_x.name.clone(), vx);
                map.insert(spec_y.name.clone(), vy);
                pts.push(SweepPoint {
                    ix,
                    iy,
                    val_x: vx,
                    val_y: Some(vy),
                    params: map,
                });
            }
        }
        Ok(SweepGrid {
            xs,
            ys,
            points: pts,
        })
    } else {
        let mut pts = Vec::with_capacity(xs.len());
        for (ix, &vx) in xs.iter().enumerate() {
            let mut map = base.clone();
            map.insert(spec_x.name.clone(), vx);
            pts.push(SweepPoint {
                ix,
                iy: 0,
                val_x: vx,
                val_y: None,
                params: map,
            });
        }
        Ok(SweepGrid {
            xs,
            ys: Vec::new(),
            points: pts,
        })
    }
}

/// Sensitivity entry for one parameter in the Sensitivity Tornado chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSensitivity {
    pub name: String,
    pub unit: String,
    /// Signed standardized partial effect in `[-1, 1]` (positive = increasing param increases KPI).
    pub signed_effect: f64,
    /// Relative importance `[0, 1]` (normalized so largest bar = `1.0`).
    pub importance: f64,
    /// Optional GP ARD inverse-lengthscale weight `[0, 1]` when TuRBO GP is active.
    pub ard_weight: Option<f64>,
    /// Physical sensitivity slope `d(KPI)/d(param)` in KPI units per physical unit.
    pub physical_slope: f64,
}

/// Compute Sensitivity Tornado rankings from feasible `(unit_x, kpi_y)` observations.
///
/// Combines standardized Ridge OLS partial regression (for signed directional slopes)
/// with optional GP ARD weights (`1/l_j`) for nonlinear importance capture!
pub fn compute_sensitivity_tornado(
    space: &ParameterSpace,
    samples_x: &[Vec<f64>],
    samples_y: &[f64],
    ard_weights: Option<&[f64]>,
) -> Vec<ParamSensitivity> {
    let active = space.active_indices();
    let d = active.len();
    let n = samples_x.len().min(samples_y.len());
    if d == 0 || n < 3 {
        return Vec::new();
    }

    // Standardize X columns and Y
    let mut x_mean = vec![0.0; d];
    let mut x_std = vec![0.0; d];
    for j in 0..d {
        x_mean[j] = samples_x.iter().take(n).map(|x| x[j]).sum::<f64>() / n as f64;
        let var = samples_x
            .iter()
            .take(n)
            .map(|x| (x[j] - x_mean[j]).powi(2))
            .sum::<f64>()
            / n as f64;
        x_std[j] = var.sqrt();
    }
    let y_mean = samples_y.iter().take(n).sum::<f64>() / n as f64;
    let y_std = (samples_y
        .iter()
        .take(n)
        .map(|y| (y - y_mean).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt()
        .max(1e-9);

    // Build Ridge normal equations (X^T X + lambda * I) beta = X^T y
    let mut xtx = vec![0.0; d * d];
    let mut xty = vec![0.0; d];
    let ridge = 0.08 * n as f64;

    for i in 0..n {
        let yn = (samples_y[i] - y_mean) / y_std;
        for a in 0..d {
            let xa = if x_std[a] > 1e-9 {
                (samples_x[i][a] - x_mean[a]) / x_std[a]
            } else {
                0.0
            };
            xty[a] += xa * yn;
            for b in 0..d {
                let xb = if x_std[b] > 1e-9 {
                    (samples_x[i][b] - x_mean[b]) / x_std[b]
                } else {
                    0.0
                };
                xtx[a * d + b] += xa * xb;
            }
        }
    }
    for j in 0..d {
        xtx[j * d + j] += ridge;
    }

    let beta = cholesky_with_jitter(&xtx, d)
        .map(|l| cholesky_solve(&l, d, &xty))
        .unwrap_or_else(|| vec![0.0; d]);

    let max_beta = beta
        .iter()
        .map(|b| b.abs())
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let max_ard = ard_weights
        .map(|w| w.iter().copied().fold(0.0f64, f64::max))
        .unwrap_or(0.0)
        .max(1e-9);

    let mut out = Vec::with_capacity(d);
    for (j, &spec_idx) in active.iter().enumerate() {
        let spec = &space.specs[spec_idx];
        let signed = (beta[j] / max_beta).clamp(-1.0, 1.0);
        let ard_w = ard_weights.and_then(|w| w.get(j).copied());
        let combined_imp = if let Some(aw) = ard_w {
            0.55 * signed.abs() + 0.45 * (aw / max_ard).clamp(0.0, 1.0)
        } else {
            signed.abs()
        };
        let phys_span = (spec.max - spec.min).max(1e-12);
        let physical_slope = if x_std[j] > 1e-9 {
            (beta[j] * y_std / x_std[j]) / phys_span
        } else {
            0.0
        };
        out.push(ParamSensitivity {
            name: spec.name.clone(),
            unit: spec.unit.clone(),
            signed_effect: signed,
            importance: combined_imp,
            ard_weight: ard_w,
            physical_slope,
        });
    }

    // Normalize importance to [0, 1] and sort descending by importance
    let max_imp = out
        .iter()
        .map(|s| s.importance)
        .fold(0.0f64, f64::max)
        .max(1e-9);
    for s in &mut out {
        s.importance = (s.importance / max_imp).clamp(0.0, 1.0);
    }
    out.sort_by(|a, b| b.importance.total_cmp(&a.importance));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::space::ParamSpec;

    #[test]
    fn sensitivity_tornado_ranks_dominant_parameters_accurately() {
        let specs = vec![
            ParamSpec {
                name: "PATCH_L".into(),
                default: 13.5,
                min: 11.0,
                max: 16.0,
                step: None,
                log: false,
                unit: "mm".into(),
                locked: false,
            },
            ParamSpec {
                name: "INSET".into(),
                default: 4.0,
                min: 2.0,
                max: 6.0,
                step: None,
                log: false,
                unit: "mm".into(),
                locked: false,
            },
            ParamSpec {
                name: "NOISE_DIM".into(),
                default: 1.0,
                min: 0.5,
                max: 1.5,
                step: None,
                log: false,
                unit: "mm".into(),
                locked: false,
            },
        ];
        let space = ParameterSpace::new(specs);
        let mut rng = Rng::new(77);
        let xs = space.latin_hypercube(30, &mut rng);
        // Resonant frequency drops strongly with PATCH_L (-5.0), rises moderately with INSET (+1.5),
        // and barely depends on NOISE_DIM (+0.1).
        let ys: Vec<f64> = xs
            .iter()
            .map(|x| 5.8 - 5.0 * (x[0] - 0.5) + 1.5 * (x[1] - 0.5) + 0.1 * (x[2] - 0.5))
            .collect();

        let tornado = compute_sensitivity_tornado(&space, &xs, &ys, None);
        assert_eq!(tornado.len(), 3);
        assert_eq!(tornado[0].name, "PATCH_L");
        assert!(tornado[0].signed_effect < -0.9);
        assert_eq!(tornado[1].name, "INSET");
        assert!(tornado[1].signed_effect > 0.2);
        assert_eq!(tornado[2].name, "NOISE_DIM");
    }
}
