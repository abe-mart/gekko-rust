#![allow(clippy::needless_range_loop)] // index loops mirror the published algorithms

//! Sparse symmetric `LDLᵀ` with a fill-reducing ordering and inertia (Phase 5 candidate,
//! ADR-0007; spec §7.3 subset).
//!
//! * **Ordering:** minimum degree on the explicit elimination graph (ties broken by index, so
//!   the result is deterministic). Exact degrees, no approximation; adequate for the KKT systems
//!   of transcribed dynamic models, whose fill is small.
//! * **Factorization:** up-looking `L D Lᵀ` with an elimination tree, after T. A. Davis,
//!   "Algorithm 849: a concise sparse Cholesky factorization package", *ACM TOMS* 31 (2005)
//!   587–591, and *Direct Methods for Sparse Linear Systems*, SIAM 2006, §4. No code was copied.
//! * **No numerical pivoting.** `D` is diagonal. A pivot with `|d| ≤ 1e-14 · max|A|` is counted
//!   as zero (same rule as the dense Bunch–Kaufman code) and the factorization is then only good
//!   for its inertia. This is the setting of interior-point methods with inertia correction: the
//!   caller adds `δw I` to the Hessian block and `−δc I` to the constraint block until the inertia
//!   is right, and a matrix of that form with `H + δw I ≻ 0` and `δc > 0` is quasi-definite, so it
//!   has an `L D Lᵀ` factorization for every symmetric ordering (R. J. Vanderbei,
//!   "Symmetric quasidefinite matrices", *SIAM J. Optim.* 5 (1995) 100–113). Inertia follows
//!   from the signs of `D` by Sylvester's law. Accuracy is recovered with iterative refinement.

use crate::dense::Inertia;
use crate::LinalgError;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

/// Relative zero-pivot threshold (as in the dense factorization).
const ZERO_PIVOT: f64 = 1e-14;

/// Minimum-degree ordering of the symmetric pattern given by `coords` (either triangle; the
/// diagonal is ignored). Returns `perm` with `perm[new] = old`.
pub fn minimum_degree(n: usize, coords: &[(usize, usize)]) -> Vec<usize> {
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for &(i, j) in coords {
        if i != j {
            adj[i].insert(j);
            adj[j].insert(i);
        }
    }
    let mut done = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|v| Reverse((adj[v].len(), v))).collect();
    let mut perm = Vec::with_capacity(n);
    while let Some(Reverse((deg, v))) = heap.pop() {
        if done[v] || deg != adj[v].len() {
            continue; // stale entry
        }
        done[v] = true;
        perm.push(v);
        let nbrs: Vec<usize> = std::mem::take(&mut adj[v]).into_iter().collect();
        for &a in &nbrs {
            adj[a].remove(&v);
        }
        for (x, &a) in nbrs.iter().enumerate() {
            for &b in &nbrs[x + 1..] {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
        for &a in &nbrs {
            heap.push(Reverse((adj[a].len(), a)));
        }
    }
    perm
}

/// Symbolic analysis and numeric factorization of a sparse symmetric matrix given as coordinate
/// entries of its lower triangle (`row ≥ col`; duplicates are summed).
#[derive(Clone, Debug)]
pub struct SparseLdlt {
    n: usize,
    coords: Vec<(usize, usize)>,
    /// `perm[new] = old`, `iperm[old] = new`.
    perm: Vec<usize>,
    iperm: Vec<usize>,
    /// Upper triangle of `P A Pᵀ` in compressed columns; `slot[e]` is where entry `e` goes.
    ap: Vec<usize>,
    ai: Vec<usize>,
    slot: Vec<usize>,
    parent: Vec<usize>,
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<f64>,
    d: Vec<f64>,
    values: Vec<f64>,
    inertia: Inertia,
}

const NONE: usize = usize::MAX;

impl SparseLdlt {
    /// Analyze the pattern: ordering, elimination tree and column counts.
    pub fn analyze(n: usize, coords: &[(usize, usize)]) -> Result<Self, LinalgError> {
        if let Some(&(i, j)) = coords.iter().find(|&&(i, j)| i >= n || j >= n || i < j) {
            return Err(LinalgError::Dimension(format!(
                "entry ({i}, {j}) is not in the lower triangle of a {n}×{n} matrix"
            )));
        }
        let perm = minimum_degree(n, coords);
        let mut iperm = vec![0; n];
        for (new, &old) in perm.iter().enumerate() {
            iperm[old] = new;
        }
        // Upper triangle of P A Pᵀ: entry (i, j) lands in column max(pi, pj), row min(pi, pj).
        let mut cols: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // (row, entry index)
        for (e, &(i, j)) in coords.iter().enumerate() {
            let (pi, pj) = (iperm[i], iperm[j]);
            cols[pi.max(pj)].push((pi.min(pj), e));
        }
        let mut ap = vec![0usize; n + 1];
        let mut ai = Vec::new();
        let mut slot = vec![0usize; coords.len()];
        for (k, col) in cols.iter_mut().enumerate() {
            col.sort_unstable();
            let mut last = NONE;
            for &(r, e) in col.iter() {
                if r != last {
                    ai.push(r);
                    last = r;
                }
                slot[e] = ai.len() - 1;
            }
            ap[k + 1] = ai.len();
        }
        // Elimination tree and nonzero counts per column of L (Davis, ldl_symbolic).
        let mut parent = vec![NONE; n];
        let mut flag = vec![NONE; n];
        let mut lnz = vec![0usize; n];
        for k in 0..n {
            flag[k] = k;
            for &r in &ai[ap[k]..ap[k + 1]] {
                let mut i = r;
                while i < k && flag[i] != k {
                    if parent[i] == NONE {
                        parent[i] = k;
                    }
                    lnz[i] += 1;
                    flag[i] = k;
                    i = parent[i];
                }
            }
        }
        let mut lp = vec![0usize; n + 1];
        for k in 0..n {
            lp[k + 1] = lp[k] + lnz[k];
        }
        let nnz = lp[n];
        Ok(Self {
            n,
            coords: coords.to_vec(),
            perm,
            iperm,
            ap,
            ai,
            slot,
            parent,
            lp,
            li: vec![0; nnz],
            lx: vec![0.0; nnz],
            d: vec![0.0; n],
            values: vec![0.0; coords.len()],
            inertia: Inertia::default(),
        })
    }

    /// Dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Nonzeros in `L` (strictly below the diagonal).
    pub fn factor_nnz(&self) -> usize {
        self.lp[self.n]
    }

    /// Numeric factorization with `values` aligned to the analyzed coordinates. Zero pivots are
    /// counted in the inertia (then use the factorization only for its inertia).
    pub fn factor(&mut self, values: &[f64]) -> Result<Inertia, LinalgError> {
        if values.len() != self.coords.len() {
            return Err(LinalgError::Dimension(format!(
                "{} values for {} entries",
                values.len(),
                self.coords.len()
            )));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        self.values.copy_from_slice(values);
        let n = self.n;
        let mut ax = vec![0.0; self.ai.len()];
        for (e, &v) in values.iter().enumerate() {
            ax[self.slot[e]] += v;
        }
        let scale = ax.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        let tiny = ZERO_PIVOT * scale.max(f64::MIN_POSITIVE);
        let mut y = vec![0.0; n];
        let mut flag = vec![NONE; n];
        let mut lnz = vec![0usize; n];
        let mut pattern = vec![0usize; n];
        let mut inertia = Inertia::default();
        for k in 0..n {
            let mut top = n;
            flag[k] = k;
            for p in self.ap[k]..self.ap[k + 1] {
                let mut i = self.ai[p];
                y[i] += ax[p];
                let mut len = 0;
                while i < k && flag[i] != k {
                    pattern[len] = i;
                    len += 1;
                    flag[i] = k;
                    i = self.parent[i];
                }
                while len > 0 {
                    top -= 1;
                    len -= 1;
                    pattern[top] = pattern[len];
                }
            }
            let mut dk = y[k];
            y[k] = 0.0;
            for &i in &pattern[top..n] {
                let yi = y[i];
                y[i] = 0.0;
                let p2 = self.lp[i] + lnz[i];
                for p in self.lp[i]..p2 {
                    y[self.li[p]] -= self.lx[p] * yi;
                }
                let lki = yi / self.d[i];
                dk -= lki * yi;
                self.li[p2] = k;
                self.lx[p2] = lki;
                lnz[i] += 1;
            }
            if !dk.is_finite() {
                return Err(LinalgError::NonFinite);
            }
            if dk.abs() <= tiny {
                inertia.zero += 1;
                // Keep going for the inertia count; the factor is not used for solves.
                dk = if dk < 0.0 { -tiny } else { tiny };
            } else if dk > 0.0 {
                inertia.positive += 1;
            } else {
                inertia.negative += 1;
            }
            self.d[k] = dk;
        }
        self.inertia = inertia;
        Ok(inertia)
    }

    /// Inertia of the last factorization.
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    fn solve_once(&self, b: &mut [f64]) {
        let n = self.n;
        let mut x: Vec<f64> = (0..n).map(|k| b[self.perm[k]]).collect();
        for j in 0..n {
            let xj = x[j];
            for p in self.lp[j]..self.lp[j + 1] {
                x[self.li[p]] -= self.lx[p] * xj;
            }
        }
        for j in 0..n {
            x[j] /= self.d[j];
        }
        for j in (0..n).rev() {
            let mut s = x[j];
            for p in self.lp[j]..self.lp[j + 1] {
                s -= self.lx[p] * x[self.li[p]];
            }
            x[j] = s;
        }
        for k in 0..n {
            b[self.perm[k]] = x[k];
        }
    }

    /// `y = A x` with the values of the last factorization.
    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for (&(i, j), &v) in self.coords.iter().zip(&self.values) {
            y[i] += v * x[j];
            if i != j {
                y[j] += v * x[i];
            }
        }
        y
    }

    /// Solve `A x = b` in place, with up to `refine` steps of iterative refinement (stopping
    /// when the residual no longer drops). Requires `inertia().zero == 0`.
    pub fn solve(&self, b: &mut [f64], refine: usize) -> Result<(), LinalgError> {
        if b.len() != self.n {
            return Err(LinalgError::Dimension(format!(
                "rhs of length {} for n = {}",
                b.len(),
                self.n
            )));
        }
        if self.inertia.zero > 0 {
            return Err(LinalgError::Singular { step: 0 });
        }
        let rhs = b.to_vec();
        self.solve_once(b);
        let norm = |v: &[f64]| v.iter().fold(0.0f64, |s, x| s.max(x.abs()));
        let mut prev = f64::INFINITY;
        for _ in 0..refine {
            let ax = self.mul(b);
            let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(a, c)| a - c).collect();
            let rn = norm(&r);
            if rn == 0.0 || rn >= 0.5 * prev {
                break;
            }
            prev = rn;
            self.solve_once(&mut r);
            for (x, d) in b.iter_mut().zip(&r) {
                *x += d;
            }
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(())
    }

    /// `iperm[old] = new` (for diagnostics and tests).
    pub fn inverse_permutation(&self) -> &[usize] {
        &self.iperm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{DenseMatrix, Ldlt};

    /// Deterministic pseudo-random numbers (xorshift64*), seed fixed.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / (1u64 << 53) as f64
        }
    }

    /// Random sparse KKT matrix [H + Σ, Jᵀ; J, −δc] in lower-triangle coordinates.
    fn kkt(
        n: usize,
        m: usize,
        seed: u64,
        dc: f64,
        indefinite: bool,
    ) -> (usize, Vec<(usize, usize)>, Vec<f64>) {
        let mut rng = Rng(seed);
        let mut c = Vec::new();
        let mut v = Vec::new();
        for i in 0..n {
            c.push((i, i));
            v.push(if indefinite && i % 3 == 0 {
                -0.5 - rng.next()
            } else {
                1.0 + rng.next()
            });
            if i + 1 < n {
                c.push((i + 1, i));
                v.push(0.3 * (rng.next() - 0.5));
            }
        }
        for r in 0..m {
            for _ in 0..3 {
                let col = ((rng.next() * n as f64) as usize).min(n - 1);
                c.push((n + r, col));
                v.push(rng.next() - 0.5);
            }
            c.push((n + r, n + r));
            v.push(-dc);
        }
        (n + m, c, v)
    }

    fn dense(n: usize, c: &[(usize, usize)], v: &[f64]) -> DenseMatrix {
        let mut a = DenseMatrix::zeros(n);
        for (&(i, j), &x) in c.iter().zip(v) {
            a.add(i, j, x);
        }
        a
    }

    #[test]
    fn matches_dense_solution_and_inertia() {
        for (seed, indefinite) in [(1u64, false), (7, true), (42, true)] {
            let (n, c, v) = kkt(60, 25, seed, 1e-8, indefinite);
            let mut s = SparseLdlt::analyze(n, &c).unwrap();
            let inr = s.factor(&v).unwrap();
            let d = Ldlt::factor(&dense(n, &c, &v)).unwrap();
            assert_eq!(inr, d.inertia(), "seed {seed}");
            if inr.zero > 0 {
                continue;
            }
            let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
            let mut x1 = b.clone();
            s.solve(&mut x1, 3).unwrap();
            let mut x2 = b.clone();
            d.solve(&mut x2).unwrap();
            let r = s.mul(&x1);
            let res = r
                .iter()
                .zip(&b)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0, f64::max);
            assert!(res < 1e-10, "seed {seed} residual {res}");
            let diff = x1
                .iter()
                .zip(&x2)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0, f64::max);
            assert!(diff < 1e-7, "seed {seed} diff {diff}");
        }
    }

    #[test]
    fn zero_constraint_block_reports_zero_pivots_or_correct_inertia() {
        // With δc = 0 the factorization may meet a zero pivot (ordering-dependent); with δc > 0
        // and a positive definite Hessian block the matrix is quasi-definite and always factors.
        let (n, c, v) = kkt(40, 15, 3, 0.0, false);
        let mut s = SparseLdlt::analyze(n, &c).unwrap();
        let inr = s.factor(&v).unwrap();
        assert!(inr.zero > 0 || (inr.positive == 40 && inr.negative == 15));
        let (n, c, v) = kkt(40, 15, 3, 1e-6, false);
        let mut s = SparseLdlt::analyze(n, &c).unwrap();
        let inr = s.factor(&v).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (40, 15, 0));
    }

    #[test]
    fn duplicates_are_summed_and_refactor_reuses_analysis() {
        let c = vec![(0, 0), (0, 0), (1, 0), (1, 1), (2, 1), (2, 2)];
        let mut s = SparseLdlt::analyze(3, &c).unwrap();
        s.factor(&[1.0, 1.0, 1.0, 3.0, 1.0, 4.0]).unwrap();
        let mut b = vec![3.0, 5.0, 5.0]; // A = [[2,1,0],[1,3,1],[0,1,4]], x = (1,1,1)
        s.solve(&mut b, 2).unwrap();
        assert!(b.iter().all(|x| (x - 1.0).abs() < 1e-14), "{b:?}");
        let inr = s.factor(&[-1.0, -1.0, 1.0, 3.0, 1.0, 4.0]).unwrap();
        assert_eq!(inr.negative, 1);
        assert!(SparseLdlt::analyze(3, &[(0, 1)]).is_err());
    }

    #[test]
    fn minimum_degree_keeps_a_path_fill_free() {
        // A path graph eliminated from its ends has no fill.
        let n = 50;
        let c: Vec<(usize, usize)> = (0..n)
            .map(|i| (i, i))
            .chain((1..n).map(|i| (i, i - 1)))
            .collect();
        let s = SparseLdlt::analyze(n, &c).unwrap();
        assert_eq!(s.factor_nnz(), n - 1);
        let p = minimum_degree(n, &c);
        let mut q = p.clone();
        q.sort_unstable();
        assert_eq!(q, (0..n).collect::<Vec<_>>());
    }
}
