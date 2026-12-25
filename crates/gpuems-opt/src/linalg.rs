//! Pure-Rust dense linear algebra and normal-distribution primitives for GP-TuRBO,
//! Full-Covariance CMA-ES, and Ridge Sensitivity Analysis.

use std::f64::consts::PI;

/// Dense row-major `n x n` Cholesky factorization `A = L * L^T` with adaptive diagonal jitter.
/// Returns `Some(L)` (lower triangular, row-major) or `None` if matrix remains non-SPD.
pub fn cholesky_with_jitter(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a.len() != n * n {
        return None;
    }
    let jitters = [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2];
    for &jit in &jitters {
        if let Some(l) = try_cholesky(a, n, jit) {
            return Some(l);
        }
    }
    None
}

fn try_cholesky(a: &[f64], n: usize, jitter: f64) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if i == j {
                sum += jitter;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Solve `L * y = b` where `L` is lower-triangular `n x n` (row-major).
pub fn solve_lower(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    y
}

/// Solve `L^T * x = y` where `L` is lower-triangular `n x n` (row-major).
pub fn solve_upper_from_lower(l: &[f64], n: usize, y: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Solve `(L * L^T) * x = b`.
pub fn cholesky_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let y = solve_lower(l, n, b);
    solve_upper_from_lower(l, n, &y)
}

/// Compute `log(det(L * L^T)) = 2 * sum_i log(L[i, i])`.
pub fn cholesky_logdet(l: &[f64], n: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        s += l[i * n + i].ln();
    }
    2.0 * s
}

/// Symmetric Jacobi eigendecomposition `A = V * diag(evals) * V^T`.
///
/// Returns `(eigenvalues, eigenvectors_col_major)` where column `j` of `V`
/// (accessed as `v[row * n + j]`) is the unit eigenvector for `eigenvalues[j]`.
pub fn jacobi_eigen_symmetric(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut m = vec![0.0; n * n];
    // Symmetrize input defensively
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = (n * n * 40).max(60);
    for _ in 0..max_sweeps {
        // Find largest off-diagonal entry
        let mut p = 0usize;
        let mut q = 1usize.min(n - 1);
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = m[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }

        let app = m[p * n + p];
        let aqq = m[q * n + q];
        let apq = m[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        // Update matrix M = J^T * M * J
        m[p * n + p] = app - t * apq;
        m[q * n + q] = aqq + t * apq;
        m[p * n + q] = 0.0;
        m[q * n + p] = 0.0;

        for r in 0..n {
            if r == p || r == q {
                continue;
            }
            let mrp = m[r * n + p];
            let mrq = m[r * n + q];
            let nrp = c * mrp - s * mrq;
            let nrq = s * mrp + c * mrq;
            m[r * n + p] = nrp;
            m[p * n + r] = nrp;
            m[r * n + q] = nrq;
            m[q * n + r] = nrq;
        }

        // Accumulate eigenvectors V = V * J
        for r in 0..n {
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    (evals, v)
}

/// Standard normal probability density function `phi(z)`.
#[inline]
pub fn normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// High-accuracy (`< 1.5e-7` error) Abramowitz-Stegun standard normal CDF `Phi(z)`.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solve_and_logdet_are_exact() {
        // SPD 3x3 matrix
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let b = [1.0, 2.0, 3.0];
        let l = cholesky_with_jitter(&a, 3).expect("SPD cholesky");
        let x = cholesky_solve(&l, 3, &b);
        for i in 0..3 {
            let ax: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
            assert!((ax - b[i]).abs() < 1e-12);
        }
        let det = cholesky_logdet(&l, 3).exp();
        // det = 4*(6 - 0.04) - 1*(2 - 0.1) + 0.5*(0.2 - 1.5) = 23.84 - 1.9 - 0.65 = 21.29
        assert!((det - 21.29).abs() < 1e-10);
    }

    #[test]
    fn jacobi_eigendecomp_reconstructs_symmetric_matrix() {
        let n = 4;
        let a = [
            5.0, 1.2, -0.7, 0.4, //
            1.2, 3.5, 0.9, -0.3, //
            -0.7, 0.9, 2.2, 0.8, //
            0.4, -0.3, 0.8, 1.1,
        ];
        let (evals, v) = jacobi_eigen_symmetric(&a, n);

        // Check orthogonality V^T V = I
        for i in 0..n {
            for j in 0..n {
                let dot: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-11);
            }
        }
        // Check reconstruction V diag(evals) V^T = A
        for i in 0..n {
            for j in 0..n {
                let rec: f64 = (0..n).map(|k| v[i * n + k] * evals[k] * v[j * n + k]).sum();
                assert!((rec - a[i * n + j]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn normal_cdf_matches_known_quantiles() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((normal_cdf(1.95996398454) - 0.975).abs() < 1e-6);
        assert!((normal_cdf(-1.95996398454) - 0.025).abs() < 1e-6);
    }
}
