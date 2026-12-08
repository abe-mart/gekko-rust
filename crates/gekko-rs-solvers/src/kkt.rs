//! The primal-dual KKT matrix of the filter method and its factorization (dense or sparse).
//!
//! ```text
//! [ H + Σ + δw I    Jᵀ   ]
//! [ J             −δc I ]
//! ```
//!
//! held as coordinate entries of the lower triangle in a fixed order: Hessian structure,
//! `n` diagonal entries, Jacobian structure (rows shifted by `n`), `m` diagonal entries.
//!
//! Backends (ADR-0007): dense Bunch–Kaufman ([`gekko_rs_linalg::Ldlt`], by default for `n + m ≤ 50`, at most 2000) and sparse
//! `LDLᵀ` without numerical pivoting ([`gekko_rs_linalg::SparseLdlt`]). Both report the inertia
//! the inertia correction needs.
//!
//! Deviation (filter-line-search.md §3): a pivot is judged zero relative to `max|K|`, and barrier
//! terms `Σ = v/s` near a bound reach 1e10 and more, so valid pivots elsewhere look singular.
//! When the unscaled matrix shows zero pivots it is refactored after symmetric Ruiz equilibration
//! `D K D`; a positive diagonal congruence leaves the inertia unchanged (Sylvester's law).

use gekko_rs_linalg::{DenseMatrix, Inertia, Ldlt, LinalgError, SparseLdlt, MAX_DENSE_N};

use crate::ipm::LinearSolver;

/// Iterative refinement steps after a sparse solve.
const REFINE: usize = 3;
/// Ruiz passes when zero pivots appear.
const PASSES: usize = 6;

enum Backend {
    Dense { a: DenseMatrix, f: Option<Ldlt> },
    Sparse(Box<SparseLdlt>),
}

/// KKT matrix with its current factorization.
pub(crate) struct Kkt {
    n: usize,
    m: usize,
    coords: Vec<(usize, usize)>,
    values: Vec<f64>,
    n_hess: usize,
    d: Vec<f64>,
    backend: Backend,
    /// Numeric factorizations so far (each `factor` call does one or two; for diagnostics).
    pub(crate) factorizations: usize,
}

/// Whether a symmetric system of dimension `dim` is factored by the sparse `LDLᵀ` under
/// `choice`. `Auto` is dense only up to `n + m = AUTO_DENSE_MAX`.
pub(crate) fn use_sparse(choice: LinearSolver, dim: usize) -> bool {
    match choice {
        LinearSolver::Dense => false,
        LinearSolver::Sparse => true,
        LinearSolver::Auto => dim > AUTO_DENSE_MAX,
    }
}

/// Largest `n + m` that `LinearSolver::Auto` factors densely. Measured on every reference-corpus
/// model with n + m <= 2000 (ADR-0007 amendment, 2026-12-06): the sparse `LDLᵀ` is as fast as
/// the dense code from n + m of about 25, 3x faster at 100-200 and 15-100x faster above 200,
/// with the same solve status on all 266 models. The dense Bunch–Kaufman code (with pivoting)
/// is kept for the small systems where it costs nothing.
pub(crate) const AUTO_DENSE_MAX: usize = 50;

impl Kkt {
    /// Choose the backend and analyze the pattern.
    pub(crate) fn new(
        n: usize,
        m: usize,
        hess: &[(usize, usize)],
        jac: &[(usize, usize)],
        choice: LinearSolver,
    ) -> Result<Self, LinalgError> {
        let mut coords: Vec<(usize, usize)> =
            hess.iter().map(|&(i, j)| (i.max(j), i.min(j))).collect();
        coords.extend((0..n).map(|k| (k, k)));
        coords.extend(jac.iter().map(|&(r, c)| (n + r, c)));
        coords.extend((0..m).map(|r| (n + r, n + r)));
        let dim = n + m;
        let sparse = use_sparse(choice, dim);
        let backend = if sparse {
            Backend::Sparse(Box::new(SparseLdlt::analyze(dim, &coords)?))
        } else {
            if dim > MAX_DENSE_N {
                return Err(LinalgError::ProblemTooLarge {
                    n: dim,
                    limit: MAX_DENSE_N,
                });
            }
            Backend::Dense {
                a: DenseMatrix::zeros(dim),
                f: None,
            }
        };
        Ok(Self {
            n,
            m,
            values: vec![0.0; coords.len()],
            n_hess: hess.len(),
            coords,
            d: vec![1.0; dim],
            backend,
            factorizations: 0,
        })
    }

    /// Short backend name for logs and reports.
    pub(crate) fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Dense { .. } => "dense Bunch-Kaufman LDLt",
            Backend::Sparse(_) => "sparse LDLt (minimum degree, no pivoting)",
        }
    }

    /// Set the values for Hessian `hv`, barrier diagonal `sigma`, Jacobian `jv` and the
    /// regularizations, then factor. Returns the inertia.
    pub(crate) fn factor(
        &mut self,
        hv: &[f64],
        sigma: &[f64],
        jv: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        let (n, m, nh) = (self.n, self.m, self.n_hess);
        let nj = self.coords.len() - nh - n - m;
        self.values[..nh].copy_from_slice(hv);
        for (v, s) in self.values[nh..nh + n].iter_mut().zip(sigma) {
            *v = s + dw;
        }
        self.values[nh + n..nh + n + nj].copy_from_slice(jv);
        self.values[nh + n + nj..].iter_mut().for_each(|v| *v = -dc);
        self.d.iter_mut().for_each(|v| *v = 1.0);
        // Unscaled first: for the dense code scaling changes Bunch–Kaufman's pivot order and
        // can destroy band structure (measured 25× slower on chained Rosenbrock n = 1000).
        let inr = self.factor_values(&self.values.clone())?;
        if inr.zero == 0 {
            return Ok(inr);
        }
        // Review R-01: on the sparse backend, zero pivots with δc = 0 and constraints present are
        // almost always structural (a zero constraint diagonal met before the rows that fill it,
        // as there is no pivoting), and scaling cannot fix a structural zero. Report them now and
        // let the caller add δc instead of spending a second factorization.
        if dc == 0.0 && m > 0 && matches!(self.backend, Backend::Sparse(_)) {
            return Ok(inr);
        }
        let dim = n + m;
        let mut vals = self.values.clone();
        let mut r = vec![0.0f64; dim];
        for _ in 0..PASSES {
            r.iter_mut().for_each(|v| *v = 0.0);
            for (&(i, j), v) in self.coords.iter().zip(&vals) {
                r[i] = r[i].max(v.abs());
                r[j] = r[j].max(v.abs());
            }
            let s: Vec<f64> = r
                .iter()
                .map(|&v| {
                    if v > 0.0 && v.is_finite() {
                        1.0 / v.sqrt()
                    } else {
                        1.0
                    }
                })
                .collect();
            for (&(i, j), v) in self.coords.iter().zip(vals.iter_mut()) {
                *v *= s[i] * s[j];
            }
            for (d, s) in self.d.iter_mut().zip(&s) {
                *d *= s;
            }
        }
        self.factor_values(&vals)
    }

    fn factor_values(&mut self, vals: &[f64]) -> Result<Inertia, LinalgError> {
        self.factorizations += 1;
        match &mut self.backend {
            Backend::Dense { a, f } => {
                a.fill_zero();
                for (&(i, j), v) in self.coords.iter().zip(vals) {
                    a.add(i, j, *v);
                }
                let fac = Ldlt::factor(a)?;
                let inr = fac.inertia();
                *f = Some(fac);
                Ok(inr)
            }
            Backend::Sparse(s) => s.factor(vals),
        }
    }

    /// Solve with the last factorization (requires zero zero-pivots).
    pub(crate) fn solve(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        for (v, d) in b.iter_mut().zip(&self.d) {
            *v *= d;
        }
        match &self.backend {
            Backend::Dense { f, .. } => f
                .as_ref()
                .ok_or(LinalgError::Singular { step: 0 })?
                .solve(b)?,
            Backend::Sparse(s) => s.solve(b, REFINE)?,
        }
        for (v, d) in b.iter_mut().zip(&self.d) {
            *v *= d;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_choice_follows_linear_solver_and_auto_cutoff() {
        // Regression (2026-12-06): `ls_multipliers` built a dense matrix for n + m <= 2000 even
        // with `LinearSolver::Sparse`; it now shares this function with `Kkt::new`.
        for dim in [
            1,
            AUTO_DENSE_MAX,
            AUTO_DENSE_MAX + 1,
            MAX_DENSE_N,
            MAX_DENSE_N + 1,
        ] {
            assert!(use_sparse(LinearSolver::Sparse, dim));
            assert!(!use_sparse(LinearSolver::Dense, dim));
            assert_eq!(use_sparse(LinearSolver::Auto, dim), dim > AUTO_DENSE_MAX);
        }
        let k = Kkt::new(60, 0, &[], &[], LinearSolver::Auto).unwrap();
        assert!(k.backend_name().starts_with("sparse"));
        let k = Kkt::new(10, 0, &[], &[], LinearSolver::Auto).unwrap();
        assert!(k.backend_name().starts_with("dense"));
    }

    /// Review R-01: with two identical constraint rows the KKT matrix is singular for δc = 0.
    /// The sparse backend reports the zero pivot after one factorization (no rescaled retry,
    /// which cannot fix a rank-deficient Jacobian), and δc > 0 gives the right inertia.
    #[test]
    fn sparse_zero_pivot_with_dc_zero_costs_one_factorization() {
        let (n, m) = (2, 2);
        let mut k = Kkt::new(n, m, &[], &[(0, 0), (1, 0)], LinearSolver::Sparse).unwrap();
        let inr = k.factor(&[], &[1.0, 1.0], &[1.0, 1.0], 0.0, 0.0).unwrap();
        assert!(inr.zero > 0, "{inr:?}");
        assert_eq!(k.factorizations, 1);
        let inr = k.factor(&[], &[1.0, 1.0], &[1.0, 1.0], 0.0, 1e-8).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (n, m, 0));
    }
}
