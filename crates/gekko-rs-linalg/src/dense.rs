//! Dense matrices, LU with partial pivoting, and Bunch–Kaufman `LDLᵀ` with inertia.

use crate::{LinalgError, MAX_DENSE_N};

/// Row-major dense square matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMatrix {
    n: usize,
    a: Vec<f64>,
}

impl DenseMatrix {
    /// `n × n` zero matrix.
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            a: vec![0.0; n * n],
        }
    }

    /// Dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Entry `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    /// Set entry `(i, j)`.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }

    /// Add to entry `(i, j)`.
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }

    /// Reset all entries to zero, keeping the allocation.
    pub fn fill_zero(&mut self) {
        self.a.iter_mut().for_each(|x| *x = 0.0);
    }

    /// `y = A x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n)
            .map(|i| (0..self.n).map(|j| self.get(i, j) * x[j]).sum())
            .collect()
    }

    /// Largest absolute entry.
    pub fn max_abs(&self) -> f64 {
        self.a.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    }

    fn check(&self) -> Result<(), LinalgError> {
        if self.n > MAX_DENSE_N {
            return Err(LinalgError::ProblemTooLarge {
                n: self.n,
                limit: MAX_DENSE_N,
            });
        }
        if self.a.iter().any(|x| !x.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(())
    }
}

/// Pivots below `REL_PIVOT_TOL · max|A|` are treated as zero.
const REL_PIVOT_TOL: f64 = 1e-14;

/// LU factorization `P A = L U` with partial (row) pivoting (Golub & Van Loan Alg. 3.4.1).
#[derive(Clone, Debug)]
pub struct DenseLu {
    lu: DenseMatrix,
    perm: Vec<usize>,
}

impl DenseLu {
    /// Factor a general square matrix. Errors on singular matrices instead of producing
    /// a factorization with a zero pivot.
    pub fn factor(a: &DenseMatrix) -> Result<Self, LinalgError> {
        a.check()?;
        let n = a.n;
        let mut lu = a.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let tol = REL_PIVOT_TOL * a.max_abs().max(f64::MIN_POSITIVE);
        for k in 0..n {
            let (p, pv) = (k..n)
                .map(|i| (i, lu.get(i, k).abs()))
                .fold((k, -1.0), |b, c| if c.1 > b.1 { c } else { b });
            if pv <= tol {
                return Err(LinalgError::Singular { step: k });
            }
            if p != k {
                for j in 0..n {
                    lu.a.swap(k * n + j, p * n + j);
                }
                perm.swap(k, p);
            }
            let d = lu.get(k, k);
            for i in k + 1..n {
                let l = lu.get(i, k) / d;
                lu.set(i, k, l);
                if l != 0.0 {
                    for j in k + 1..n {
                        let v = lu.get(k, j);
                        lu.add(i, j, -l * v);
                    }
                }
            }
        }
        Ok(Self { lu, perm })
    }

    /// Solve `A x = b` in place.
    pub fn solve(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        let n = self.lu.n;
        if b.len() != n {
            return Err(LinalgError::Dimension(format!("rhs {} vs {n}", b.len())));
        }
        let mut y: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            let s: f64 = (0..i).map(|j| self.lu.get(i, j) * y[j]).sum();
            y[i] -= s;
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| self.lu.get(i, j) * y[j]).sum();
            y[i] = (y[i] - s) / self.lu.get(i, i);
        }
        b.copy_from_slice(&y);
        Ok(())
    }

    /// Solve `Aᵀ x = b` in place (`P A = L U`, so `Aᵀ = Uᵀ Lᵀ P`).
    pub fn solve_transpose(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        let n = self.lu.n;
        if b.len() != n {
            return Err(LinalgError::Dimension(format!("rhs {} vs {n}", b.len())));
        }
        let mut w = b.to_vec();
        for i in 0..n {
            let s: f64 = (0..i).map(|j| self.lu.get(j, i) * w[j]).sum();
            w[i] = (w[i] - s) / self.lu.get(i, i);
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|j| self.lu.get(j, i) * w[j]).sum();
            w[i] -= s;
        }
        for (i, &p) in self.perm.iter().enumerate() {
            b[p] = w[i];
        }
        Ok(())
    }

    /// Estimate of `‖A⁻¹‖₁` from a few solves with `A` and `Aᵀ` (Hager's method with Higham's
    /// extra test vector, as in LAPACK `xLACON`: N. J. Higham, *Accuracy and Stability of
    /// Numerical Algorithms*, 2nd ed., Algorithm 15.4). A lower bound, usually exact; O(n²) per
    /// solve instead of the O(n³) explicit inverse.
    pub fn inverse_norm1_estimate(&self) -> Result<f64, LinalgError> {
        let n = self.lu.n;
        if n == 0 {
            return Ok(0.0);
        }
        let norm1 = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
        let mut x = vec![1.0 / n as f64; n];
        let mut est = 0.0f64;
        let mut last_j = usize::MAX;
        for it in 0..5 {
            let mut y = x.clone();
            self.solve(&mut y)?;
            let ny = norm1(&y);
            if it > 0 && ny <= est {
                break;
            }
            est = ny;
            let mut z: Vec<f64> = y
                .iter()
                .map(|v| if *v >= 0.0 { 1.0 } else { -1.0 })
                .collect();
            self.solve_transpose(&mut z)?;
            let (j, zj) =
                z.iter().enumerate().fold(
                    (0, -1.0),
                    |b, (i, v)| if v.abs() > b.1 { (i, v.abs()) } else { b },
                );
            let ztx: f64 = z.iter().zip(&x).map(|(a, b)| a * b).sum();
            if it > 0 && (zj <= ztx || j == last_j) {
                break;
            }
            last_j = j;
            x.iter_mut().for_each(|v| *v = 0.0);
            x[j] = 1.0;
        }
        // Higham's alternating test vector guards against the method's known failure cases.
        let mut t: Vec<f64> = (0..n)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                s * (1.0 + i as f64 / (n.max(2) - 1) as f64)
            })
            .collect();
        self.solve(&mut t)?;
        let alt = 2.0 * norm1(&t) / (3.0 * n as f64);
        let e = est.max(alt);
        Ok(if e.is_nan() { f64::INFINITY } else { e })
    }
}

/// Inertia of a symmetric matrix: numbers of positive, negative and zero eigenvalues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Inertia {
    /// Positive eigenvalues.
    pub positive: usize,
    /// Negative eigenvalues.
    pub negative: usize,
    /// Zero eigenvalues (pivots below the relative tolerance).
    pub zero: usize,
}

/// Bunch–Kaufman factorization `Pᵀ A P = L D Lᵀ` of a symmetric matrix (lower triangle read),
/// with `D` block diagonal (1×1 and 2×2 blocks) and its inertia (Sylvester's law).
#[derive(Clone, Debug)]
pub struct Ldlt {
    n: usize,
    /// Lower triangle: L below the diagonal (unit diagonal implied), D on the diagonal and the
    /// sub-diagonal entry of each 2×2 block.
    f: Vec<f64>,
    perm: Vec<usize>,
    /// `true` at k if a 2×2 block starts at k.
    block2: Vec<bool>,
    inertia: Inertia,
}

impl Ldlt {
    /// Factor; only the lower triangle of `a` is read. Zero pivots are allowed (counted in the
    /// inertia's `zero`); use [`Ldlt::solve`] only when `inertia().zero == 0`.
    pub fn factor(a: &DenseMatrix) -> Result<Self, LinalgError> {
        a.check()?;
        let n = a.n;
        let alpha = (1.0 + 17f64.sqrt()) / 8.0;
        let mut scale = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                scale = scale.max(a.get(i, j).abs());
            }
        }
        let tol = REL_PIVOT_TOL * scale.max(f64::MIN_POSITIVE);
        let mut f = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                f[i * n + j] = a.get(i, j);
            }
        }
        let at = |f: &Vec<f64>, i: usize, j: usize| {
            if i >= j {
                f[i * n + j]
            } else {
                f[j * n + i]
            }
        };
        let mut perm: Vec<usize> = (0..n).collect();
        let mut block2 = vec![false; n];
        let mut inertia = Inertia::default();
        let mut k = 0;
        while k < n {
            let akk = f[k * n + k].abs();
            let (r, lambda) = (k + 1..n)
                .map(|i| (i, f[i * n + k].abs()))
                .fold((k, 0.0), |b, c| if c.1 > b.1 { c } else { b });
            let size;
            if akk.max(lambda) <= tol {
                // Entire column negligible: zero pivot.
                inertia.zero += 1;
                f[k * n + k] = 0.0;
                for i in k + 1..n {
                    f[i * n + k] = 0.0;
                }
                k += 1;
                continue;
            } else if akk >= alpha * lambda {
                size = 1;
            } else {
                let sigma = (k..n)
                    .filter(|&j| j != r)
                    .map(|j| at(&f, r, j).abs())
                    .fold(0.0f64, f64::max);
                if akk * sigma >= alpha * lambda * lambda {
                    size = 1;
                } else if f[r * n + r].abs() >= alpha * sigma {
                    sym_swap(&mut f, n, k, r);
                    perm.swap(k, r);
                    size = 1;
                } else {
                    if r != k + 1 {
                        sym_swap(&mut f, n, k + 1, r);
                        perm.swap(k + 1, r);
                    }
                    size = 2;
                }
            }
            if size == 1 {
                let d = f[k * n + k];
                if d.abs() <= tol {
                    inertia.zero += 1;
                } else if d > 0.0 {
                    inertia.positive += 1;
                } else {
                    inertia.negative += 1;
                }
                if d.abs() > tol {
                    for i in k + 1..n {
                        f[i * n + k] /= d;
                    }
                    for j in k + 1..n {
                        let ljd = f[j * n + k] * d;
                        if ljd == 0.0 {
                            continue;
                        }
                        for i in j..n {
                            f[i * n + j] -= f[i * n + k] * ljd;
                        }
                    }
                }
                k += 1;
            } else {
                let (a11, a21, a22) = (f[k * n + k], f[(k + 1) * n + k], f[(k + 1) * n + k + 1]);
                let det = a11 * a22 - a21 * a21;
                // det < 0 always holds for a Bunch–Kaufman 2×2 pivot in exact arithmetic.
                if det.abs() <= tol * tol {
                    inertia.zero += 2;
                } else if det < 0.0 {
                    inertia.positive += 1;
                    inertia.negative += 1;
                } else if a11 + a22 > 0.0 {
                    inertia.positive += 2;
                } else {
                    inertia.negative += 2;
                }
                block2[k] = true;
                // Schur complement A' = A - C D⁻¹ Cᵀ, with L = C D⁻¹; C read before overwrite.
                let c: Vec<(f64, f64)> = (k + 2..n)
                    .map(|i| (f[i * n + k], f[i * n + k + 1]))
                    .collect();
                let l: Vec<(f64, f64)> = c
                    .iter()
                    .map(|&(c1, c2)| ((c1 * a22 - c2 * a21) / det, (c2 * a11 - c1 * a21) / det))
                    .collect();
                for (ii, i) in (k + 2..n).enumerate() {
                    let (l1, l2) = l[ii];
                    for (jj, j) in (k + 2..=i).enumerate() {
                        f[i * n + j] -= l1 * c[jj].0 + l2 * c[jj].1;
                    }
                    f[i * n + k] = l1;
                    f[i * n + k + 1] = l2;
                }
                k += 2;
            }
        }
        Ok(Self {
            n,
            f,
            perm,
            block2,
            inertia,
        })
    }

    /// Inertia of the factored matrix.
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Solve `A x = b` in place. Errors if the matrix has zero pivots.
    pub fn solve(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        let n = self.n;
        if b.len() != n {
            return Err(LinalgError::Dimension(format!("rhs {} vs {n}", b.len())));
        }
        if self.inertia.zero > 0 {
            return Err(LinalgError::Singular { step: 0 });
        }
        let f = &self.f;
        let mut y: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        // Forward: L y = Pᵀ b (L unit lower; within a 2x2 block the (k+1,k) entry belongs to D).
        let mut k = 0;
        while k < n {
            let w = if self.block2[k] { 2 } else { 1 };
            for c in k..k + w {
                let yc = y[c];
                if yc != 0.0 {
                    for i in k + w..n {
                        y[i] -= f[i * n + c] * yc;
                    }
                }
            }
            k += w;
        }
        // Diagonal blocks.
        let mut k = 0;
        while k < n {
            if self.block2[k] {
                let (a11, a21, a22) = (f[k * n + k], f[(k + 1) * n + k], f[(k + 1) * n + k + 1]);
                let det = a11 * a22 - a21 * a21;
                let (y1, y2) = (y[k], y[k + 1]);
                y[k] = (a22 * y1 - a21 * y2) / det;
                y[k + 1] = (a11 * y2 - a21 * y1) / det;
                k += 2;
            } else {
                y[k] /= f[k * n + k];
                k += 1;
            }
        }
        // Backward: Lᵀ z = y.
        let mut starts = Vec::new();
        let mut k = 0;
        while k < n {
            starts.push(k);
            k += if self.block2[k] { 2 } else { 1 };
        }
        for &k in starts.iter().rev() {
            let w = if self.block2[k] { 2 } else { 1 };
            for c in k..k + w {
                let s: f64 = (k + w..n).map(|i| f[i * n + c] * y[i]).sum();
                y[c] -= s;
            }
        }
        for (i, &p) in self.perm.iter().enumerate() {
            b[p] = y[i];
        }
        Ok(())
    }
}

/// Symmetric interchange of rows/columns `p < q` in the lower-triangle storage `f`, including
/// the already computed columns of `L` (columns `< p`).
fn sym_swap(f: &mut [f64], n: usize, p: usize, q: usize) {
    debug_assert!(p < q);
    f.swap(p * n + p, q * n + q);
    for j in 0..p {
        f.swap(p * n + j, q * n + j);
    }
    for i in p + 1..q {
        f.swap(i * n + p, q * n + i);
    }
    for i in q + 1..n {
        f.swap(i * n + p, i * n + q);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// A = M D Mᵀ with M random (invertible a.s.) and D diagonal with chosen signs: by
    /// Sylvester's law of inertia, inertia(A) = signs of D.
    fn with_inertia(r: &mut Rng, pos: usize, neg: usize, zero: usize) -> DenseMatrix {
        let n = pos + neg + zero;
        let d: Vec<f64> = (0..n)
            .map(|i| {
                let mag = 0.5 + r.unit().abs();
                if i < pos {
                    mag
                } else if i < pos + neg {
                    -mag
                } else {
                    0.0
                }
            })
            .collect();
        let m: Vec<f64> = (0..n * n).map(|_| r.unit()).collect();
        let mut a = DenseMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let v: f64 = (0..n).map(|k| m[i * n + k] * d[k] * m[j * n + k]).sum();
                a.set(i, j, v);
            }
        }
        a
    }

    fn residual(a: &DenseMatrix, x: &[f64], b: &[f64]) -> f64 {
        let ax = a.mul_vec(x);
        let num = ax
            .iter()
            .zip(b)
            .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        let xn = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        num / (a.max_abs() * a.n() as f64 * xn + b.iter().fold(0.0f64, |m, v| m.max(v.abs())))
    }

    #[test]
    fn ldlt_inertia_and_residual_on_random_indefinite() {
        let mut r = Rng(42);
        for (pos, neg) in [(1, 0), (0, 1), (5, 3), (3, 5), (20, 20), (37, 4), (2, 50)] {
            let a = with_inertia(&mut r, pos, neg, 0);
            let f = Ldlt::factor(&a).unwrap();
            assert_eq!(
                f.inertia(),
                Inertia {
                    positive: pos,
                    negative: neg,
                    zero: 0
                },
                "pos {pos} neg {neg}"
            );
            let b: Vec<f64> = (0..a.n()).map(|_| r.unit()).collect();
            let mut x = b.clone();
            f.solve(&mut x).unwrap();
            let res = residual(&a, &x, &b);
            assert!(res < 1e-12, "scaled residual {res}");
        }
    }

    #[test]
    fn ldlt_needs_2x2_pivots() {
        // Zero diagonal: every 1x1 pivot fails, Bunch–Kaufman must use 2x2 blocks.
        let mut a = DenseMatrix::zeros(4);
        for (i, j, v) in [(1, 0, 1.0), (3, 2, 2.0), (2, 0, 0.5), (3, 1, -0.3)] {
            a.set(i, j, v);
            a.set(j, i, v);
        }
        let f = Ldlt::factor(&a).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 2,
                negative: 2,
                zero: 0
            }
        );
        let b = [1.0, -2.0, 0.5, 3.0];
        let mut x = b;
        f.solve(&mut x).unwrap();
        assert!(residual(&a, &x, &b) < 1e-14);
    }

    #[test]
    fn ldlt_kkt_inertia() {
        // [[H, Jᵀ], [J, 0]] with H SPD (n=6) and J full row rank (m=3): inertia (6, 3, 0).
        let mut r = Rng(7);
        let (n, m) = (6, 3);
        let h = with_inertia(&mut r, n, 0, 0);
        let mut k = DenseMatrix::zeros(n + m);
        for i in 0..n {
            for j in 0..n {
                k.set(i, j, h.get(i, j));
            }
        }
        for i in 0..m {
            for j in 0..n {
                let v = r.unit();
                k.set(n + i, j, v);
                k.set(j, n + i, v);
            }
        }
        let f = Ldlt::factor(&k).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: n,
                negative: m,
                zero: 0
            }
        );
        // Rank-deficient J (duplicate row): one zero eigenvalue appears.
        for j in 0..n {
            let v = k.get(n, j);
            k.set(n + 1, j, v);
            k.set(j, n + 1, v);
        }
        let f = Ldlt::factor(&k).unwrap();
        assert_eq!(f.inertia().zero, 1, "{:?}", f.inertia());
        assert!(f.solve(&mut vec![0.0; n + m]).is_err());
    }

    #[test]
    fn ldlt_singular_detected() {
        let mut r = Rng(3);
        let a = with_inertia(&mut r, 3, 2, 2);
        let f = Ldlt::factor(&a).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 3,
                negative: 2,
                zero: 2
            }
        );
    }

    #[test]
    fn lu_transpose_solve_and_inverse_norm_estimate() {
        let mut r = Rng(7);
        for n in [1usize, 2, 5, 12, 30] {
            let mut a = DenseMatrix::zeros(n);
            for i in 0..n {
                for j in 0..n {
                    a.set(i, j, r.unit() + if i == j { 0.5 } else { 0.0 });
                }
            }
            let lu = DenseLu::factor(&a).unwrap();
            // Transpose solve: Aᵀ x = b.
            let b: Vec<f64> = (0..n).map(|i| i as f64 - 1.5).collect();
            let mut x = b.clone();
            lu.solve_transpose(&mut x).unwrap();
            for (j, bj) in b.iter().enumerate() {
                let s: f64 = (0..n).map(|i| a.get(i, j) * x[i]).sum();
                assert!((s - bj).abs() <= 1e-9 * (1.0 + bj.abs()), "n {n}");
            }
            // Exact ‖A⁻¹‖₁ from the columns of the inverse.
            let mut exact = 0.0f64;
            for c in 0..n {
                let mut e = vec![0.0; n];
                e[c] = 1.0;
                lu.solve(&mut e).unwrap();
                exact = exact.max(e.iter().map(|v| v.abs()).sum());
            }
            let est = lu.inverse_norm1_estimate().unwrap();
            assert!(est <= exact * (1.0 + 1e-12), "n {n}: {est} > {exact}");
            assert!(est >= 0.3 * exact, "n {n}: {est} vs {exact}");
        }
    }

    #[test]
    fn lu_residual_and_singularity() {
        let mut r = Rng(11);
        for n in [1, 2, 7, 40] {
            let mut a = DenseMatrix::zeros(n);
            for i in 0..n {
                for j in 0..n {
                    a.set(i, j, r.unit());
                }
            }
            let f = DenseLu::factor(&a).unwrap();
            let b: Vec<f64> = (0..n).map(|_| r.unit()).collect();
            let mut x = b.clone();
            f.solve(&mut x).unwrap();
            assert!(residual(&a, &x, &b) < 1e-13);
        }
        let mut s = DenseMatrix::zeros(3);
        for (i, j, v) in [
            (0, 0, 1.0),
            (0, 1, 2.0),
            (1, 0, 2.0),
            (1, 1, 4.0),
            (2, 2, 1.0),
        ] {
            s.set(i, j, v);
        }
        assert!(matches!(
            DenseLu::factor(&s),
            Err(LinalgError::Singular { .. })
        ));
    }

    #[test]
    fn size_limit_and_non_finite() {
        let big = DenseMatrix::zeros(MAX_DENSE_N + 1);
        assert!(matches!(
            Ldlt::factor(&big),
            Err(LinalgError::ProblemTooLarge { .. })
        ));
        let mut a = DenseMatrix::zeros(2);
        a.set(0, 0, f64::NAN);
        assert_eq!(DenseLu::factor(&a).unwrap_err(), LinalgError::NonFinite);
    }

    #[test]
    fn solve_rejects_a_right_hand_side_of_the_wrong_length() {
        let mut a = DenseMatrix::zeros(3);
        for k in 0..3 {
            a.set(k, k, 2.0);
        }
        let lu = DenseLu::factor(&a).unwrap();
        assert!(matches!(
            lu.solve(&mut [0.0; 2]),
            Err(LinalgError::Dimension(_))
        ));
        let ld = Ldlt::factor(&a).unwrap();
        assert!(matches!(
            ld.solve(&mut [0.0; 2]),
            Err(LinalgError::Dimension(_))
        ));
    }

    /// Column 0 has diagonal 0.9e-14 and off-diagonal 1.1e-14, all within the pivot tolerance
    /// (1e-14 times the largest entry, 1) of zero. The leading 2x2 block [[0.9, 1.1], [1.1, 0]]e-14
    /// has det = -1.21e-28, so both eigenvalues are of order 1e-14, numerically zero; the last
    /// entry 1 is positive.
    #[test]
    fn near_tolerance_size_one_pivot_counts_as_zero() {
        let mut a = DenseMatrix::zeros(3);
        a.set(0, 0, 0.9e-14);
        a.set(1, 0, 1.1e-14);
        a.set(0, 1, 1.1e-14);
        a.set(2, 2, 1.0);
        let f = Ldlt::factor(&a).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 1,
                negative: 0,
                zero: 2
            }
        );
    }

    /// A 2x2 Bunch-Kaufman pivot [[a, l], [l, a]] with a = 0.693e-14 < alpha*l (alpha = 0.6404,
    /// l = 1.1e-14) has |det| = 0.73e-28 <= tol^2 = 1e-28, so the block counts as two zeros.
    #[test]
    fn near_tolerance_two_by_two_pivot_counts_as_two_zeros() {
        let (d, l) = (0.693e-14, 1.1e-14);
        let mut m = DenseMatrix::zeros(3);
        m.set(0, 0, d);
        m.set(1, 1, d);
        m.set(1, 0, l);
        m.set(0, 1, l);
        m.set(2, 2, 1.0);
        let f = Ldlt::factor(&m).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 1,
                negative: 0,
                zero: 2
            }
        );
    }

    #[test]
    fn fill_zero_clears_every_entry_and_keeps_the_dimension() {
        let mut a = DenseMatrix::zeros(2);
        a.set(0, 0, 1.0);
        a.set(1, 0, -2.0);
        a.add(1, 1, 3.0);
        a.fill_zero();
        assert_eq!(a.n(), 2);
        assert_eq!(a.max_abs(), 0.0);
    }
}
