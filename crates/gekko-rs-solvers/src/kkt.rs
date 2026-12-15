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
//! `LDLᵀ` in a static minimum-degree order ([`gekko_rs_linalg::SparseLdlt`]), with an opt-in
//! threshold-pivoting fallback (ADR-0016; `LinearSolver::SparseStatic` turns it off). Both report the inertia
//! the inertia correction needs.
//!
//! Deviation (filter-line-search.md §3): a pivot is judged zero relative to `max|K|`, and barrier
//! terms `Σ = v/s` near a bound reach 1e10 and more, so valid pivots elsewhere look singular.
//! When the unscaled matrix shows zero pivots it is refactored after symmetric Ruiz equilibration
//! `D K D`; a positive diagonal congruence leaves the inertia unchanged (Sylvester's law).

use gekko_rs_linalg::{
    DenseMatrix, Inertia, Ldlt, LinalgError, PivotPolicy, SparseLdlt, MAX_DENSE_N, PIVOT_TOLERANCE,
};

use crate::ipm::LinearSolver;

/// Iterative refinement steps inside a sparse solve (on the scaled matrix). None: [`Kkt::solve`]
/// refines against the unscaled matrix itself, from one to [`MAX_REFINE`] steps as needed, and
/// the nested inner loop doubled the triangular solves of every KKT solve (review O-08).
const REFINE: usize = 0;
/// Largest residual ratio of a solve accepted as accurate (IPOPT `residual_ratio_max`; review
/// R-02, S-01). The ratio is IPOPT's (`PDFullSpaceSolver::ComputeResidualRatio`):
/// `‖b − K x‖∞ / (min(‖x‖∞, 1e6 ‖b‖∞) + ‖b‖∞)`, with no matrix-norm factor, so the barrier
/// terms `Σ` (1e8–1e12 near convergence) cannot hide an inaccurate step.
pub(crate) const RESIDUAL_RATIO_MAX: f64 = 1e-10;
/// A solve whose ratio stays above [`RESIDUAL_RATIO_MAX`] after refinement but below this is
/// accepted as it is (IPOPT `residual_ratio_singular`); above it the caller treats the matrix
/// as singular once.
pub(crate) const RESIDUAL_RATIO_SINGULAR: f64 = 1e-5;
/// Refinement steps always taken (IPOPT `min_refinement_steps`).
const MIN_REFINE: usize = 1;
/// Most refinement steps (IPOPT `max_refinement_steps`).
const MAX_REFINE: usize = 10;
/// Cap on `‖x‖∞ / ‖b‖∞` in the ratio's denominator (IPOPT's `max_cond`).
const RATIO_MAX_COND: f64 = 1e6;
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
    /// The values of the last factorization, when it was of the Ruiz-scaled `D K D` (for
    /// [`Kkt::increase_quality`]); empty when it was of `K` itself.
    scaled_values: Vec<f64>,
}

/// Whether a symmetric system of dimension `dim` is factored by the sparse `LDLᵀ` under
/// `choice`. `Auto` is dense only up to `n + m = AUTO_DENSE_MAX`.
pub(crate) fn use_sparse(choice: LinearSolver, dim: usize) -> bool {
    match choice {
        LinearSolver::Dense => false,
        LinearSolver::Sparse | LinearSolver::SparseStatic => true,
        LinearSolver::Auto => dim > AUTO_DENSE_MAX,
    }
}

/// Largest `n + m` that `LinearSolver::Auto` factors densely. Measured on every reference-corpus
/// model with n + m <= 2000 (ADR-0007 amendment, 2026-12-06): the sparse `LDLᵀ` is as fast as
/// the dense code from n + m of about 25, 3x faster at 100-200 and 15-100x faster above 200,
/// with the same solve status on all 266 models. The dense Bunch–Kaufman code (with pivoting)
/// is kept for the small systems where it costs nothing.
pub(crate) const AUTO_DENSE_MAX: usize = 50;

/// Factor the matrix with entries `vals` at `coords` with `backend`.
fn factor_values(
    backend: &mut Backend,
    coords: &[(usize, usize)],
    vals: &[f64],
) -> Result<Inertia, LinalgError> {
    match backend {
        Backend::Dense { a, f } => {
            a.fill_zero();
            for (&(i, j), v) in coords.iter().zip(vals) {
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
            let mut ldlt = SparseLdlt::analyze(dim, &coords)?;
            if choice != LinearSolver::SparseStatic {
                ldlt.set_pivot_tolerance(PIVOT_TOLERANCE);
                // Pivot only on zero pivots, with backoff after give-ups (ADR-0016): about 40%
                // less corpus solve time than pivoting on every large multiplier.
                ldlt.set_pivot_policy(PivotPolicy::ZeroPivotsWithBackoff);
            }
            Backend::Sparse(Box::new(ldlt))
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
            scaled_values: Vec::new(),
        })
    }

    /// Short backend name for logs and reports.
    /// The sparse backend's elimination order (`perm[new] = old`).
    pub(crate) fn ordering(&self) -> Option<&[usize]> {
        match &self.backend {
            Backend::Sparse(s) => Some(s.permutation()),
            Backend::Dense { .. } => None,
        }
    }

    pub(crate) fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Dense { .. } => "dense Bunch-Kaufman LDLt",
            Backend::Sparse(_) => "sparse LDLt (minimum degree, threshold pivoting fallback)",
        }
    }

    /// Pivoting counters of the last sparse factorization, when it needed pivoting.
    pub(crate) fn pivot_stats(&self) -> Option<gekko_rs_linalg::PivotStats> {
        match &self.backend {
            Backend::Sparse(s) => s.pivot_stats(),
            Backend::Dense { .. } => None,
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
        self.scaled_values.clear();
        // Unscaled first: for the dense code scaling changes Bunch–Kaufman's pivot order and
        // can destroy band structure (measured 25× slower on chained Rosenbrock n = 1000).
        self.factorizations += 1;
        let inr = factor_values(&mut self.backend, &self.coords, &self.values)?;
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
        self.factorizations += 1;
        let r = factor_values(&mut self.backend, &self.coords, &vals);
        self.scaled_values = vals;
        r
    }

    /// Refactor the same matrix with threshold pivoting on every unstable pivot, when the last
    /// sparse factorization kept a static factor with a multiplier above `1/u` (IPOPT's
    /// `IncreaseQuality` before it perturbs the matrix; review O-03). Returns the new inertia,
    /// or `None` when there is nothing to improve (dense backend, pivoting off, a stable or
    /// already pivoted factor) or the pivoted elimination gave up and the static factor stays.
    pub(crate) fn increase_quality(&mut self) -> Result<Option<Inertia>, LinalgError> {
        let Backend::Sparse(s) = &mut self.backend else {
            return Ok(None);
        };
        if !s.static_unstable() {
            return Ok(None);
        }
        let policy = s.pivot_policy();
        s.set_pivot_policy(PivotPolicy::Always);
        let vals = if self.scaled_values.is_empty() {
            &self.values
        } else {
            &self.scaled_values
        };
        self.factorizations += 1;
        let r = s.factor(vals);
        s.set_pivot_policy(policy);
        let inr = r?;
        Ok(s.pivot_stats().is_some().then_some(inr))
    }

    /// One solve with the last factorization (of `D K D` when it was rescaled).
    fn solve_once(&self, b: &mut [f64]) -> Result<(), LinalgError> {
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

    /// `K x` with the unscaled values of the last factorization.
    fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; x.len()];
        for (&(i, j), &v) in self.coords.iter().zip(&self.values) {
            y[i] += v * x[j];
            if i != j {
                y[j] += v * x[i];
            }
        }
        y
    }

    /// IPOPT's residual ratio `‖b − K x‖∞ / (min(‖x‖∞, 1e6 ‖b‖∞) + ‖b‖∞)` (see
    /// [`RESIDUAL_RATIO_MAX`]) and the residual `b − K x`, with the unscaled `K`.
    fn residual_ratio(&self, b: &[f64], x: &[f64]) -> (f64, Vec<f64>) {
        let inf = |v: &[f64]| v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let kx = self.mul(x);
        let r: Vec<f64> = b.iter().zip(&kx).map(|(a, c)| a - c).collect();
        let (nb, nx, nr) = (inf(b), inf(x), inf(&r));
        let e = if nb + nx == 0.0 {
            nr
        } else {
            nr / (nx.min(RATIO_MAX_COND * nb) + nb)
        };
        (if e.is_nan() { f64::INFINITY } else { e }, r)
    }

    /// Solve `K x = b` in place with the last factorization (requires zero zero-pivots) and
    /// return the residual ratio reached, so the caller can reject an inaccurate step (review
    /// R-02, S-01): a factorization without pivoting can lose accuracy silently. As IPOPT does,
    /// at least [`MIN_REFINE`] refinement step against the **unscaled** `K` is always taken, and
    /// refinement continues up to [`MAX_REFINE`] steps while the ratio is above
    /// [`RESIDUAL_RATIO_MAX`] and still improving.
    pub(crate) fn solve(&self, b: &mut [f64]) -> Result<f64, LinalgError> {
        let rhs = b.to_vec();
        self.solve_once(b)?;
        if b.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        let (mut ratio, mut r) = self.residual_ratio(&rhs, b);
        let mut steps = 0;
        while ratio > 0.0
            && (steps < MIN_REFINE || ratio > RESIDUAL_RATIO_MAX)
            && steps < MAX_REFINE
        {
            self.solve_once(&mut r)?;
            let trial: Vec<f64> = b.iter().zip(&r).map(|(x, d)| x + d).collect();
            let (r2, res2) = self.residual_ratio(&rhs, &trial);
            steps += 1;
            if r2 >= ratio {
                // No improvement: keep the better solution and stop.
                break;
            }
            b.copy_from_slice(&trial);
            ratio = r2;
            r = res2;
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(ratio)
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
            assert!(use_sparse(LinearSolver::SparseStatic, dim));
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

    /// Review R-02/S-01: `solve` reports IPOPT's residual ratio against the unscaled matrix,
    /// and an accurate solve satisfies `K x = b` to that ratio.
    #[test]
    fn solve_reports_its_backward_error() {
        for choice in [
            LinearSolver::Dense,
            LinearSolver::Sparse,
            LinearSolver::SparseStatic,
        ] {
            let (n, m) = (3, 1);
            let mut k = Kkt::new(n, m, &[(1, 0)], &[(0, 0), (0, 2)], choice).unwrap();
            let inr = k
                .factor(&[0.5], &[2.0, 3.0, 1.0], &[1.0, -1.0], 0.0, 0.0)
                .unwrap();
            assert_eq!((inr.positive, inr.negative, inr.zero), (n, m, 0));
            let b = [1.0, -2.0, 0.5, 3.0];
            let mut x = b.to_vec();
            let err = k.solve(&mut x).unwrap();
            assert!(err <= RESIDUAL_RATIO_MAX, "{err:e}");
            let (again, _) = k.residual_ratio(&b, &x);
            assert_eq!(err, again);
            let r: f64 = k
                .mul(&x)
                .iter()
                .zip(&b)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0, f64::max);
            assert!(r <= 1e-14, "{r:e}");
        }
    }

    /// Review O-03: a static factor that kept a multiplier above `1/u` (the zero-pivot policy
    /// pivots only on zero pivots) is refactored with threshold pivoting on request. With
    /// `K = [[1e-7, 1], [1, 0]]` the static order takes the pivot 1e-7 first, so `l = 1e7 > 1e5`;
    /// the pivoted factorization takes a 2×2 pivot instead. Inertia (1, 1) either way.
    #[test]
    fn increase_quality_refactors_an_unstable_static_factor() {
        let mut k = Kkt::new(1, 1, &[(0, 0)], &[(0, 0)], LinearSolver::Sparse).unwrap();
        let inr = k.factor(&[1e-7], &[0.0], &[1.0], 0.0, 0.0).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (1, 1, 0));
        assert!(k.pivot_stats().is_none(), "static factor kept");
        let again = k
            .increase_quality()
            .unwrap()
            .expect("refactored with pivoting");
        assert_eq!((again.positive, again.negative, again.zero), (1, 1, 0));
        assert!(k.pivot_stats().is_some());
        // Nothing more to improve now, and the policy is back to zero pivots only.
        assert!(k.increase_quality().unwrap().is_none());
        let mut x = vec![1.0, 2.0];
        let ratio = k.solve(&mut x).unwrap();
        assert!(ratio <= RESIDUAL_RATIO_MAX, "{ratio:e}");
        // K x = b: the second row gives x0 = 2, the first x1 = 1 − 1e-7·x0 = 1 − 2e-7.
        assert!(
            (x[0] - 2.0).abs() < 1e-12 && (x[1] - (1.0 - 2e-7)).abs() < 1e-12,
            "{x:?}"
        );
        // A dense backend has nothing to increase.
        let mut d = Kkt::new(1, 1, &[(0, 0)], &[(0, 0)], LinearSolver::Dense).unwrap();
        d.factor(&[1e-7], &[0.0], &[1.0], 0.0, 0.0).unwrap();
        assert!(d.increase_quality().unwrap().is_none());
    }

    /// Review S-01: a large barrier term must not hide an inaccurate solution. With
    /// `K = diag(1e10, 1)`, `b = (1, 1)` and `x = (1e-10, 0)` the residual is `(0, 1)`: the old
    /// normwise backward error `‖r‖/(‖K‖‖x‖ + ‖b‖)` was 0.5 here, but it falls to 1e-10 as soon
    /// as `‖x‖` reaches 1 with `‖K‖ = 1e10`; IPOPT's ratio has no `‖K‖` and reports 0.5.
    #[test]
    fn residual_ratio_has_no_matrix_norm_factor() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1e10, 1.0], &[], 0.0, 0.0).unwrap();
        let b = [1.0, 1.0];
        let (ratio, _) = k.residual_ratio(&b, &[1e-10, 0.0]);
        assert!(ratio >= 0.5, "{ratio:e}");
        // A solve reaches the target and refines at least once.
        let mut x = b.to_vec();
        let ratio = k.solve(&mut x).unwrap();
        assert!(ratio <= RESIDUAL_RATIO_MAX, "{ratio:e}");
    }

    /// The dense backend refuses more than `MAX_DENSE_N` unknowns, naming the size and limit
    /// (checked before any factorization, so it is cheap).
    #[test]
    fn dense_backend_rejects_more_than_the_dense_limit() {
        let e = Kkt::new(MAX_DENSE_N + 1, 0, &[], &[], LinearSolver::Dense)
            .err()
            .expect("dense limit");
        assert!(
            matches!(e, LinalgError::ProblemTooLarge { n, limit }
                if n == MAX_DENSE_N + 1 && limit == MAX_DENSE_N),
            "{e:?}"
        );
        // The limit itself, and any size with the sparse backend, is accepted.
        assert!(Kkt::new(MAX_DENSE_N, 0, &[], &[], LinearSolver::Dense).is_ok());
        assert!(Kkt::new(MAX_DENSE_N + 1, 0, &[], &[], LinearSolver::Sparse).is_ok());
    }

    /// The dense backend has no pivoting counters.
    #[test]
    fn dense_backend_has_no_pivot_stats() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1.0, 1.0], &[], 0.0, 0.0).unwrap();
        assert!(k.pivot_stats().is_none());
    }

    /// A non-finite right-hand side gives a non-finite solution (K = I here), reported as an
    /// error instead of a step.
    #[test]
    fn non_finite_solution_is_an_error() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1.0, 1.0], &[], 0.0, 0.0).unwrap();
        let mut b = [f64::NAN, 1.0];
        assert!(matches!(k.solve(&mut b), Err(LinalgError::NonFinite)));
    }
}
