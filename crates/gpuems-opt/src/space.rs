//! Normalized `[0, 1]^d` parameter space codec with log-scaling, discrete step snapping,
//! stratified Latin Hypercube Sampling (LHS), and exact evaluation deduplication keys.

use std::collections::HashMap;

use gpuems_lua::ParamDecl;
use serde::{Deserialize, Serialize};

use crate::rng::Rng;

/// Tunable parameter specification (built from `ems.param(...)` with UI overrides/locks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: Option<f64>,
    #[serde(default)]
    pub log: bool,
    pub unit: String,
    #[serde(default)]
    pub locked: bool,
}

impl From<&ParamDecl> for ParamSpec {
    fn from(d: &ParamDecl) -> Self {
        Self {
            name: d.name.clone(),
            default: d.default,
            min: d.min,
            max: d.max,
            step: d.step,
            log: d.log,
            unit: d.unit.clone(),
            locked: false,
        }
    }
}

impl ParamSpec {
    /// Clamp `raw` to `[min, max]` and snap to `step` grid if specified.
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

    /// Encode physical value into `[0, 1]`.
    pub fn encode(&self, physical: f64) -> f64 {
        let v = physical.clamp(self.min, self.max);
        if self.log && self.min > 0.0 && self.max > self.min {
            let lmin = self.min.ln();
            let lmax = self.max.ln();
            ((v.ln() - lmin) / (lmax - lmin)).clamp(0.0, 1.0)
        } else {
            let span = (self.max - self.min).max(1e-12);
            ((v - self.min) / span).clamp(0.0, 1.0)
        }
    }

    /// Decode `[0, 1]` into physical value (with `log` inverse and `step` snapping).
    pub fn decode(&self, u: f64) -> f64 {
        let uc = u.clamp(0.0, 1.0);
        let raw = if self.log && self.min > 0.0 && self.max > self.min {
            let lmin = self.min.ln();
            let lmax = self.max.ln();
            (lmin + uc * (lmax - lmin)).exp()
        } else {
            self.min + uc * (self.max - self.min)
        };
        self.snap(raw)
    }

    /// Generate `count` evenly spaced values across `[min, max]` (log-spaced if `self.log`,
    /// step-snapped if `self.step` is set, with deduplication if coarse step collapses points).
    pub fn sweep_values(&self, count: usize) -> Vec<f64> {
        let n = count.max(2);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            let v = self.decode(u);
            if vals
                .last()
                .is_none_or(|prev: &f64| (*prev - v).abs() > 1e-11)
            {
                vals.push(v);
            }
        }
        vals
    }
}

/// Complete parameter search space mapping between `[0, 1]^d` (active/unlocked dimensions)
/// and full physical parameter maps passed to `gpuems-lua`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterSpace {
    pub specs: Vec<ParamSpec>,
}

impl ParameterSpace {
    pub fn new(specs: Vec<ParamSpec>) -> Self {
        Self { specs }
    }

    /// Indices into `self.specs` of unlocked, actively optimized parameters.
    pub fn active_indices(&self) -> Vec<usize> {
        self.specs
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.locked && s.max > s.min)
            .map(|(i, _)| i)
            .collect()
    }

    /// Number of active optimization dimensions `d`.
    pub fn dim(&self) -> usize {
        self.active_indices().len()
    }

    /// True if any active parameter uses discrete `step` quantization.
    pub fn has_discrete_steps(&self) -> bool {
        self.active_indices()
            .into_iter()
            .any(|i| self.specs[i].step.is_some_and(|s| s > 0.0))
    }

    /// Names of active parameters in dimension order `0..dim()`.
    pub fn active_names(&self) -> Vec<String> {
        self.active_indices()
            .into_iter()
            .map(|i| self.specs[i].name.clone())
            .collect()
    }

    /// Default (baseline) vector in `[0, 1]^d`.
    pub fn default_unit(&self) -> Vec<f64> {
        self.active_indices()
            .into_iter()
            .map(|i| self.specs[i].encode(self.specs[i].default))
            .collect()
    }

    /// Full physical default parameter map (all parameters, including locked).
    pub fn default_map(&self) -> HashMap<String, f64> {
        self.specs
            .iter()
            .map(|s| (s.name.clone(), s.default.clamp(s.min, s.max)))
            .collect()
    }

    /// Encode a physical parameter map into `[0, 1]^d`.
    pub fn encode_map(&self, map: &HashMap<String, f64>) -> Vec<f64> {
        self.active_indices()
            .into_iter()
            .map(|i| {
                let s = &self.specs[i];
                let v = map.get(&s.name).copied().unwrap_or(s.default);
                s.encode(v)
            })
            .collect()
    }

    /// Decode a `[0, 1]^d` vector into a full physical parameter map (snapped & including locked).
    pub fn decode_to_map(&self, u: &[f64]) -> HashMap<String, f64> {
        let mut map = self.default_map();
        for (dim_idx, spec_idx) in self.active_indices().into_iter().enumerate() {
            let s = &self.specs[spec_idx];
            let ui = u.get(dim_idx).copied().unwrap_or(0.5);
            map.insert(s.name.clone(), s.decode(ui));
        }
        map
    }

    /// Snap a `[0, 1]^d` vector through physical decoding and re-encode it so algorithms observe
    /// the exact discrete/clamped point that was simulated.
    pub fn canonicalize_unit(&self, u: &[f64]) -> Vec<f64> {
        let active = self.active_indices();
        active
            .into_iter()
            .enumerate()
            .map(|(k, idx)| {
                let s = &self.specs[idx];
                let phys = s.decode(u.get(k).copied().unwrap_or(0.5));
                s.encode(phys)
            })
            .collect()
    }

    /// Exact deduplication key for a physical parameter map (quantized to `1e-9` resolution).
    pub fn dedup_key(&self, map: &HashMap<String, f64>) -> Vec<i64> {
        self.specs
            .iter()
            .map(|s| {
                let v = map.get(&s.name).copied().unwrap_or(s.default);
                (v * 1e9).round() as i64
            })
            .collect()
    }

    /// Generate `n` stratified Latin Hypercube samples in `[0, 1]^d`.
    pub fn latin_hypercube(&self, n: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
        let d = self.dim();
        if d == 0 || n == 0 {
            return Vec::new();
        }
        let mut pts = vec![vec![0.0; d]; n];
        let mut perm: Vec<usize> = (0..n).collect();
        for j in 0..d {
            // Fisher-Yates shuffle of strata for dimension j
            for i in (1..n).rev() {
                let k = rng.gen_usize(i + 1);
                perm.swap(i, k);
            }
            for (pt, &stratum) in pts.iter_mut().zip(perm.iter()) {
                let u = (stratum as f64 + rng.next_f64()) / n as f64;
                pt[j] = u.clamp(0.0, 1.0);
            }
        }
        pts
    }
}

/// Reflect a coordinate into `[0, 1]` smoothly (preserves step magnitude near boundaries).
#[inline]
pub fn reflect_unit(mut v: f64) -> f64 {
    if !v.is_finite() {
        return 0.5;
    }
    for _ in 0..4 {
        if v < 0.0 {
            v = -v;
        } else if v > 1.0 {
            v = 2.0 - v;
        } else {
            break;
        }
    }
    v.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_and_step_codec_round_trip() {
        let specs = vec![
            ParamSpec {
                name: "L".into(),
                default: 13.5,
                min: 10.0,
                max: 16.0,
                step: Some(0.05),
                log: false,
                unit: "mm".into(),
                locked: false,
            },
            ParamSpec {
                name: "G".into(),
                default: 0.4,
                min: 0.1,
                max: 10.0,
                step: None,
                log: true,
                unit: "mm".into(),
                locked: false,
            },
            ParamSpec {
                name: "FIXED".into(),
                default: 2.0,
                min: 1.0,
                max: 3.0,
                step: None,
                log: false,
                unit: "mm".into(),
                locked: true,
            },
        ];
        let space = ParameterSpace::new(specs);
        assert_eq!(space.dim(), 2);

        // Log midpoint of [0.1, 10.0] is geometric mean = 1.0!
        let map = space.decode_to_map(&[0.5, 0.5]);
        assert!((map["L"] - 13.0).abs() < 1e-9);
        assert!((map["G"] - 1.0).abs() < 1e-9);
        assert!((map["FIXED"] - 2.0).abs() < 1e-9);

        // Step snap check
        let map2 = space.decode_to_map(&[0.012, 0.0]); // 10.0 + 0.072 -> snaps to 10.05
        assert!((map2["L"] - 10.05).abs() < 1e-9);
    }

    #[test]
    fn latin_hypercube_covers_every_stratum() {
        let specs = vec![
            ParamSpec {
                name: "A".into(),
                default: 0.5,
                min: 0.0,
                max: 1.0,
                step: None,
                log: false,
                unit: "".into(),
                locked: false,
            },
            ParamSpec {
                name: "B".into(),
                default: 0.5,
                min: 0.0,
                max: 1.0,
                step: None,
                log: false,
                unit: "".into(),
                locked: false,
            },
        ];
        let space = ParameterSpace::new(specs);
        let mut rng = Rng::new(42);
        let n = 10;
        let pts = space.latin_hypercube(n, &mut rng);
        assert_eq!(pts.len(), n);
        for d in 0..2 {
            let mut seen = vec![false; n];
            for p in &pts {
                let s = ((p[d] * n as f64).floor() as usize).min(n - 1);
                seen[s] = true;
            }
            assert!(seen.iter().all(|&b| b), "every LHS stratum must be hit");
        }
    }
}
