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
//! * **Static order.** `D` is diagonal. A pivot with `|d| ≤ 1e-14 · max|A|` is counted
//!   as zero (same rule as the dense Bunch–Kaufman code) and the factorization is then only good
//!   for its inertia. This is the setting of interior-point methods with inertia correction: the
//!   caller adds `δw I` to the Hessian block and `−δc I` to the constraint block until the inertia
//!   is right, and a matrix of that form with `H + δw I ≻ 0` and `δc > 0` is quasi-definite, so it
//!   has an `L D Lᵀ` factorization for every symmetric ordering (R. J. Vanderbei,
//!   "Symmetric quasidefinite matrices", *SIAM J. Optim.* 5 (1995) 100–113). Inertia follows
//!   from the signs of `D` by Sylvester's law. Accuracy is recovered with iterative refinement.
//! * **Threshold-pivoting fallback (opt-in, ADR-0016).** With a pivot tolerance `u > 0`
//!   ([`SparseLdlt::set_pivot_tolerance`]), a static factorization that meets a zero pivot or a
//!   multiplier larger than `1/u` is redone by a right-looking elimination that takes candidates
//!   in the same order but accepts a 1×1 pivot only if `|d| ≥ u·max|column|`, otherwise tries a
//!   2×2 pivot with a neighbour that passes the Duff–Reid test and adds no structure, and
//!   otherwise delays the candidate (I. S. Duff and J. K. Reid, "The multifrontal solution of
//!   indefinite sparse symmetric linear equations", *ACM TOMS* 9 (1983) 302–325; Duff, Erisman and
//!   Reid, *Direct Methods for Sparse Matrices*, 2nd ed., OUP 2017, §11). The fallback gives up and
//!   keeps the static result when every remaining candidate is delayed or when fill or work exceed
//!   a fixed multiple of the static factorization's.

use crate::dense::Inertia;
use crate::LinalgError;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

/// Relative zero-pivot threshold (as in the dense factorization).
const ZERO_PIVOT: f64 = 1e-14;

/// Minimum-degree ordering of the symmetric pattern given by `coords` (either triangle; the
/// diagonal is ignored). Returns `perm` with `perm[new] = old`.
pub fn minimum_degree(n: usize, coords: &[(usize, usize)]) -> Vec<usize> {
    if n <= BITSET_MD_MAX {
        return minimum_degree_bitset(n, coords);
    }
    minimum_degree_sets(n, coords)
}

/// Largest order for which [`minimum_degree`] keeps the graph as an `n × n` bit matrix
/// (`n² / 8` bytes: 32 MB at the limit).
const BITSET_MD_MAX: usize = 16384;

/// [`minimum_degree`] with ordered sets: memory proportional to the graph, but forming each
/// clique costs `d²` set insertions, which dominates on dense patterns.
fn minimum_degree_sets(n: usize, coords: &[(usize, usize)]) -> Vec<usize> {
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

/// [`minimum_degree`] on a bit matrix: the same graph, degrees and heap, so the same ordering as
/// [`minimum_degree_sets`], but a clique is formed by `d` row unions of `n / 64` words instead of
/// `d²` set insertions. Single-shooting KKT systems, whose Hessian block is dense, took seconds
/// to order with sets.
fn minimum_degree_bitset(n: usize, coords: &[(usize, usize)]) -> Vec<usize> {
    let words = n.div_ceil(64);
    let mut bits = vec![0u64; n * words];
    let set = |bits: &mut [u64], i: usize, j: usize| bits[i * words + j / 64] |= 1 << (j % 64);
    for &(i, j) in coords {
        if i != j {
            set(&mut bits, i, j);
            set(&mut bits, j, i);
        }
    }
    let row_degree = |bits: &[u64], i: usize| -> usize {
        bits[i * words..(i + 1) * words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    };
    let mut degree: Vec<usize> = (0..n).map(|v| row_degree(&bits, v)).collect();
    let mut done = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|v| Reverse((degree[v], v))).collect();
    let mut perm = Vec::with_capacity(n);
    let mut nbr_row = vec![0u64; words];
    while let Some(Reverse((deg, v))) = heap.pop() {
        if done[v] || deg != degree[v] {
            continue; // stale entry
        }
        done[v] = true;
        perm.push(v);
        nbr_row.copy_from_slice(&bits[v * words..(v + 1) * words]);
        bits[v * words..(v + 1) * words]
            .iter_mut()
            .for_each(|w| *w = 0);
        degree[v] = 0;
        // Neighbours in increasing order (as the ordered sets give them).
        let mut nbrs = Vec::new();
        for (wi, &w) in nbr_row.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                nbrs.push(wi * 64 + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
        // Each neighbour loses v and gains the other neighbours: row |= nbr_row, minus itself
        // and v.
        for &a in &nbrs {
            let row = &mut bits[a * words..(a + 1) * words];
            for (r, &m) in row.iter_mut().zip(&nbr_row) {
                *r |= m;
            }
            row[a / 64] &= !(1 << (a % 64));
            row[v / 64] &= !(1 << (v % 64));
            degree[a] = row.iter().map(|w| w.count_ones() as usize).sum();
        }
        for &a in &nbrs {
            heap.push(Reverse((degree[a], a)));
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
    /// Threshold `u` of the pivot test (0 disables the pivoting fallback).
    pivot_tolerance: f64,
    /// The pivoted factorization (used for solves when `use_pivoted`) and its work arrays,
    /// kept between factorizations so that their storage is reused.
    pivoted: Pivoted,
    use_pivoted: bool,
    /// The last static factorization had a multiplier above `1/u` (kept under
    /// [`PivotPolicy::ZeroPivotsWithBackoff`]; see [`SparseLdlt::static_unstable`]).
    unstable: bool,
    pivot_work: PivotWork,
    /// When the fallback runs, and its backoff state under [`PivotPolicy::ZeroPivotsWithBackoff`].
    pivot_policy: PivotPolicy,
    pivot_skip: usize,
    pivot_misses: u32,
    /// Operation count of the static factorization (for the pivoting work budget).
    static_work: usize,
    /// Work arrays of the static factorization, kept between factorizations.
    scratch: Scratch,
}

/// Work arrays of [`SparseLdlt::factor`].
#[derive(Clone, Debug, Default)]
struct Scratch {
    ax: Vec<f64>,
    y: Vec<f64>,
    flag: Vec<usize>,
    lnz: Vec<usize>,
    pattern: Vec<usize>,
}

const NONE: usize = usize::MAX;

/// When the threshold-pivoting fallback runs (ADR-0016).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PivotPolicy {
    /// Whenever the static factorization meets a zero pivot or a multiplier above `1/u`.
    #[default]
    Always,
    /// Only when the static factorization meets a zero pivot (a large multiplier alone keeps
    /// the static factor), and after an attempt gives up the next `2^g − 1` candidates are
    /// skipped, `g` being the number of consecutive give-ups capped at [`BACKOFF_MAX`] (so 1,
    /// then 3); a successful attempt resets `g`. Measured on the reference corpus: about 40%
    /// less solve time (ADR-0016).
    ZeroPivotsWithBackoff,
}

/// Cap on the backoff exponent of [`PivotPolicy::ZeroPivotsWithBackoff`].
const BACKOFF_MAX: u32 = 2;

/// Threshold of the pivot test used by the filter method. It lies inside IPOPT's MA27 range
/// (`ma27_pivtol` 1e-8 raised up to `ma27_pivtolmax` 1e-4) and is the one value measured on the
/// frozen reference corpus (1e-8, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1) that lost no
/// converged solve (ADR-0016).
pub const PIVOT_TOLERANCE: f64 = 1e-5;

/// The pivoted factorization is abandoned (and the static one kept) once `L` would hold more
/// than this multiple of the static factor's nonzeros (plus `n`) ...
const FILL_BUDGET: usize = 4;
/// ... or once its work (row entries scanned or updated) exceeds this multiple of the static
/// factorization's (plus the entries of `A`), so an attempt that fails costs at most a few
/// static factorizations.
const WORK_BUDGET: usize = 8;

/// A pivot of the threshold-pivoted factorization (indices in the analyzed order).
#[derive(Clone, Copy, Debug)]
enum Piv {
    One(usize, f64),
    /// `(k, r, [d_kk, d_rk, d_rr])`.
    Two(usize, usize, [f64; 3]),
}

/// Counters of a pivoted factorization (diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PivotStats {
    /// 2×2 pivots used.
    pub two_by_two: usize,
    /// Candidates delayed at least once.
    pub delayed: usize,
    /// Nonzeros in `L`.
    pub l_nnz: usize,
}

/// `L D Lᵀ` with 1×1 and 2×2 threshold pivots and delayed pivots, by right-looking elimination
/// of the active submatrix (see the module docs).
#[derive(Clone, Debug, Default)]
struct Pivoted {
    piv: Vec<Piv>,
    /// Columns of `L` in elimination order (one for a 1×1 pivot, two for a 2×2 pivot, `k` then
    /// `r`), stored flat: column `c` is `cols[colptr[c]..colptr[c + 1]]`, entries `(row, l)` with
    /// rows eliminated later.
    colptr: Vec<usize>,
    cols: Vec<(usize, f64)>,
    stats: PivotStats,
}

/// Work arrays of [`Pivoted::factor`], kept by [`SparseLdlt`] between factorizations so that a
/// refactorization allocates nothing once the rows have grown to their size.
#[derive(Clone, Debug, Default)]
struct PivotWork {
    /// Active submatrix: off-diagonal entries `(column, value)` of each remaining row.
    rows: Vec<Vec<(usize, f64)>>,
    diag: Vec<f64>,
    done: Vec<bool>,
    delayed: Vec<bool>,
    was_delayed: Vec<bool>,
    loc: Vec<usize>,
    ready: std::collections::VecDeque<usize>,
    /// Neighbourhood of the current pivot: `(i, a_ik, a_ir)` (`a_ir = 0` for a 1×1 pivot).
    un: Vec<(usize, f64, f64)>,
    /// Multipliers of the current pivot, aligned with `un`.
    ls: Vec<(f64, f64)>,
}

impl PivotWork {
    fn reset(&mut self, n: usize) {
        self.rows.resize_with(n, Vec::new);
        self.rows.iter_mut().for_each(Vec::clear);
        for v in [&mut self.done, &mut self.delayed, &mut self.was_delayed] {
            v.clear();
            v.resize(n, false);
        }
        self.diag.clear();
        self.diag.resize(n, 0.0);
        self.loc.clear();
        self.loc.resize(n, NONE);
        self.ready.clear();
    }
}

impl Pivoted {
    /// Factor the symmetric matrix whose upper triangle (analyzed order) is `(ap, ai, ax)` into
    /// `self` (its previous contents are discarded, its storage reused). Candidates are taken in
    /// index order (the fill-reducing order); `tiny` is the zero-pivot threshold and `u` the
    /// threshold of the pivot test. `Ok(None)` when `L` would exceed `max_l_nnz` nonzeros or the
    /// work `max_work`, or when every remaining candidate is delayed.
    #[allow(clippy::too_many_arguments)]
    fn factor(
        &mut self,
        w: &mut PivotWork,
        n: usize,
        ap: &[usize],
        ai: &[usize],
        ax: &[f64],
        tiny: f64,
        u: f64,
        max_l_nnz: usize,
        max_work: usize,
    ) -> Result<Option<Inertia>, LinalgError> {
        w.reset(n);
        let PivotWork {
            rows,
            diag,
            done,
            delayed,
            was_delayed,
            loc,
            ready,
            un,
            ls,
        } = w;
        self.piv.clear();
        self.colptr.clear();
        self.colptr.push(0);
        self.cols.clear();
        self.stats = PivotStats::default();
        let mut l_nnz = 0usize;
        let mut work = 0usize;
        for k in 0..n {
            for p in ap[k]..ap[k + 1] {
                let (r, v) = (ai[p], ax[p]);
                if r == k {
                    diag[k] += v;
                } else {
                    rows[k].push((r, v));
                    rows[r].push((k, v));
                }
            }
        }
        let mut inertia = Inertia::default();
        let mut next = 0usize;
        let mut left = n;
        while left > 0 {
            // Candidate: a delayed node whose neighbourhood changed, else the next fresh node.
            // When every remaining node is delayed, no acceptable pivot is left: give up (a
            // pivot taken without passing the test was measured to give steps worse than the
            // regularized static factorization: pend0/pend1 IMODE 4 diverged).
            let k = if let Some(k) = ready.pop_front() {
                if done[k] {
                    continue;
                }
                k
            } else {
                while next < n && (done[next] || delayed[next]) {
                    next += 1;
                }
                if next == n {
                    return Ok(None);
                }
                next
            };
            work += rows[k].len();
            if work > max_work {
                return Ok(None);
            }
            let (mut gk, mut r) = (0.0f64, NONE);
            for &(j, v) in &rows[k] {
                if v.abs() > gk {
                    gk = v.abs();
                    r = j;
                }
            }
            let dk = diag[k];
            let one = dk.abs() > tiny && dk.abs() >= u * gk;
            // 2×2 partner: a neighbour j that passes the Duff–Reid test
            // |D⁻¹| (γ_k, γ_j)ᵀ ≤ (1/u, 1/u)ᵀ and whose row adds no structure outside row k, so
            // the pair costs no more fill than eliminating k alone (the analogue of pairing only
            // fully summed variables of one front in a multifrontal code). Without such a
            // partner, k is delayed until a neighbour has been eliminated. Measured on oc_luus
            // 401 (n = 6800): pairing with any passing neighbour gave 2.6e6 nonzeros in L,
            // pairing also with the elimination-tree parent 2.4e6, this rule 2.8e4 (the static
            // order: 2.2e4).
            let mut two = None;
            if !one && r != NONE {
                for &(j, _) in &rows[k] {
                    loc[j] = 0;
                }
                for &(j, akj) in &rows[k] {
                    work += rows[j].len();
                    // The pair may add no structure: no entry of row j outside row k.
                    if two.is_some() || rows[j].iter().any(|e| e.0 != k && loc[e.0] == NONE) {
                        continue;
                    }
                    let djj = diag[j];
                    let det = dk * djj - akj * akj;
                    if det.abs() <= tiny * gk {
                        continue;
                    }
                    let gk2 = rows[k]
                        .iter()
                        .filter(|e| e.0 != j)
                        .fold(0.0f64, |a, e| a.max(e.1.abs()));
                    let gj2 = rows[j]
                        .iter()
                        .filter(|e| e.0 != k)
                        .fold(0.0f64, |a, e| a.max(e.1.abs()));
                    let ok = (djj.abs() * gk2 + akj.abs() * gj2) * u <= det.abs()
                        && (akj.abs() * gk2 + dk.abs() * gj2) * u <= det.abs();
                    if ok {
                        two = Some((j, [dk, akj, djj], det));
                    }
                }
                for &(j, _) in &rows[k] {
                    loc[j] = NONE;
                }
            }
            if !one && two.is_none() {
                delayed[k] = true;
                if !was_delayed[k] {
                    was_delayed[k] = true;
                    self.stats.delayed += 1;
                }
                continue;
            }
            un.clear();
            ls.clear();
            match two {
                None => {
                    // 1×1 pivot (|d| > tiny by the test).
                    let d = dk;
                    if d > 0.0 {
                        inertia.positive += 1;
                    } else {
                        inertia.negative += 1;
                    }
                    un.extend(rows[k].iter().map(|&(i, a)| (i, a, 0.0)));
                    rows[k].clear();
                    ls.extend(un.iter().map(|&(_, a, _)| (a / d, 0.0)));
                    for (x, &(i, a_ik, _)) in un.iter().enumerate() {
                        work += rows[i].len() + un.len();
                        let li = ls[x].0;
                        remove(&mut rows[i], k);
                        diag[i] -= li * a_ik;
                        for (pos, &(j, _)) in rows[i].iter().enumerate() {
                            loc[j] = pos;
                        }
                        for &(j, a_jk, _) in un.iter() {
                            if j == i {
                                continue;
                            }
                            if loc[j] != NONE {
                                rows[i][loc[j]].1 -= li * a_jk;
                            } else {
                                loc[j] = rows[i].len();
                                rows[i].push((j, -li * a_jk));
                            }
                        }
                        for &(j, _) in rows[i].iter() {
                            loc[j] = NONE;
                        }
                    }
                    self.cols
                        .extend(un.iter().zip(ls.iter()).map(|(e, l)| (e.0, l.0)));
                    self.colptr.push(self.cols.len());
                    self.piv.push(Piv::One(k, d));
                    done[k] = true;
                    left -= 1;
                    l_nnz += un.len();
                }
                Some((r, dd, det)) => {
                    if det < 0.0 {
                        inertia.positive += 1;
                        inertia.negative += 1;
                    } else if dd[0] + dd[2] > 0.0 {
                        inertia.positive += 2;
                    } else {
                        inertia.negative += 2;
                    }
                    self.stats.two_by_two += 1;
                    // Union of the neighbourhoods: (i, a_ik, a_ir).
                    for &(i, a) in &rows[k] {
                        if i != r {
                            loc[i] = un.len();
                            un.push((i, a, 0.0));
                        }
                    }
                    for &(i, a) in &rows[r] {
                        if i == k {
                            continue;
                        }
                        if loc[i] != NONE {
                            un[loc[i]].2 = a;
                        } else {
                            loc[i] = un.len();
                            un.push((i, 0.0, a));
                        }
                    }
                    rows[k].clear();
                    rows[r].clear();
                    for &(i, _, _) in un.iter() {
                        loc[i] = NONE;
                    }
                    // [l_ik, l_ir] = [a_ik, a_ir] D⁻¹, D = [[d_kk, d_rk], [d_rk, d_rr]].
                    ls.extend(un.iter().map(|&(_, a, b)| {
                        ((a * dd[2] - b * dd[1]) / det, (b * dd[0] - a * dd[1]) / det)
                    }));
                    for (x, &(i, a_ik, a_ir)) in un.iter().enumerate() {
                        work += rows[i].len() + un.len();
                        let (lk, lr) = ls[x];
                        remove(&mut rows[i], k);
                        remove(&mut rows[i], r);
                        diag[i] -= lk * a_ik + lr * a_ir;
                        for (pos, &(j, _)) in rows[i].iter().enumerate() {
                            loc[j] = pos;
                        }
                        for &(j, a_jk, a_jr) in un.iter() {
                            if j == i {
                                continue;
                            }
                            let dv = lk * a_jk + lr * a_jr;
                            if loc[j] != NONE {
                                rows[i][loc[j]].1 -= dv;
                            } else {
                                loc[j] = rows[i].len();
                                rows[i].push((j, -dv));
                            }
                        }
                        for &(j, _) in rows[i].iter() {
                            loc[j] = NONE;
                        }
                    }
                    self.cols
                        .extend(un.iter().zip(ls.iter()).map(|(e, l)| (e.0, l.0)));
                    self.colptr.push(self.cols.len());
                    self.cols
                        .extend(un.iter().zip(ls.iter()).map(|(e, l)| (e.0, l.1)));
                    self.colptr.push(self.cols.len());
                    self.piv.push(Piv::Two(k, r, dd));
                    done[k] = true;
                    done[r] = true;
                    left -= 2;
                    l_nnz += 2 * un.len();
                }
            }
            if un.iter().any(|e| !diag[e.0].is_finite()) {
                return Err(LinalgError::NonFinite);
            }
            if l_nnz > max_l_nnz || work > max_work {
                return Ok(None);
            }
            // Delayed neighbours have new values: try them again.
            for &(i, _, _) in un.iter() {
                if delayed[i] {
                    delayed[i] = false;
                    ready.push_back(i);
                }
            }
        }
        self.stats.l_nnz = l_nnz;
        Ok(Some(inertia))
    }

    /// Solve in place (analyzed order).
    fn solve(&self, x: &mut [f64]) {
        let mut c = 0;
        for p in &self.piv {
            let ks: &[usize] = match p {
                Piv::One(k, _) => std::slice::from_ref(k),
                Piv::Two(k, r, _) => &[*k, *r],
            };
            for &k in ks {
                let xk = x[k];
                for &(i, l) in &self.cols[self.colptr[c]..self.colptr[c + 1]] {
                    x[i] -= l * xk;
                }
                c += 1;
            }
        }
        for p in &self.piv {
            match *p {
                Piv::One(k, d) => x[k] /= d,
                Piv::Two(k, r, [a, b, c]) => {
                    let det = a * c - b * b;
                    let (xk, xr) = (x[k], x[r]);
                    x[k] = (c * xk - b * xr) / det;
                    x[r] = (a * xr - b * xk) / det;
                }
            }
        }
        for p in self.piv.iter().rev() {
            let ks: &[usize] = match p {
                Piv::One(k, _) => std::slice::from_ref(k),
                Piv::Two(k, r, _) => &[*r, *k],
            };
            for &k in ks {
                c -= 1;
                let mut s = x[k];
                for &(i, l) in &self.cols[self.colptr[c]..self.colptr[c + 1]] {
                    s -= l * x[i];
                }
                x[k] = s;
            }
        }
    }
}

/// Remove the entry in column `j` from `row`, if present.
fn remove(row: &mut Vec<(usize, f64)>, j: usize) {
    if let Some(p) = row.iter().position(|e| e.0 == j) {
        row.swap_remove(p);
    }
}

/// Entries must lie in the lower triangle of an `n × n` matrix.
fn check_lower(n: usize, coords: &[(usize, usize)]) -> Result<(), LinalgError> {
    match coords.iter().find(|&&(i, j)| i >= n || j >= n || i < j) {
        Some(&(i, j)) => Err(LinalgError::Dimension(format!(
            "entry ({i}, {j}) is not in the lower triangle of a {n}×{n} matrix"
        ))),
        None => Ok(()),
    }
}

impl SparseLdlt {
    /// Analyze the pattern: ordering, elimination tree and column counts.
    pub fn analyze(n: usize, coords: &[(usize, usize)]) -> Result<Self, LinalgError> {
        check_lower(n, coords)?;
        Self::analyze_ordered(n, coords, minimum_degree(n, coords))
    }

    /// [`SparseLdlt::analyze`] with a given elimination order (`perm[new] = old`), such as the
    /// [`SparseLdlt::permutation`] of a matrix whose pattern contains this one. Ordering is the
    /// costly part of the analysis on large patterns.
    pub fn analyze_ordered(
        n: usize,
        coords: &[(usize, usize)],
        perm: Vec<usize>,
    ) -> Result<Self, LinalgError> {
        check_lower(n, coords)?;
        let mut seen = vec![false; n];
        if perm.len() != n
            || perm
                .iter()
                .any(|&k| k >= n || std::mem::replace(&mut seen[k], true))
        {
            return Err(LinalgError::Dimension(format!(
                "the elimination order is not a permutation of 0..{n}"
            )));
        }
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
        // Work of the up-looking factorization: each column's entries times its length.
        let static_work = lnz.iter().map(|&c| c * (c + 1)).sum::<usize>() + coords.len();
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
            pivot_tolerance: 0.0,
            pivoted: Pivoted::default(),
            use_pivoted: false,
            unstable: false,
            pivot_work: PivotWork::default(),
            pivot_policy: PivotPolicy::default(),
            pivot_skip: 0,
            pivot_misses: 0,
            static_work,
            scratch: Scratch::default(),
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
        let mut w = std::mem::take(&mut self.scratch);
        let r = self.factor_with(values, &mut w);
        self.scratch = w;
        r
    }

    fn factor_with(&mut self, values: &[f64], w: &mut Scratch) -> Result<Inertia, LinalgError> {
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
        let Scratch {
            ax,
            y,
            flag,
            lnz,
            pattern,
        } = w;
        ax.clear();
        ax.resize(self.ai.len(), 0.0);
        for (e, &v) in values.iter().enumerate() {
            ax[self.slot[e]] += v;
        }
        let scale = ax.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        let tiny = ZERO_PIVOT * scale.max(f64::MIN_POSITIVE);
        y.clear();
        y.resize(n, 0.0);
        flag.clear();
        flag.resize(n, NONE);
        lnz.clear();
        lnz.resize(n, 0);
        pattern.clear();
        pattern.resize(n, 0);
        let mut inertia = Inertia::default();
        // Largest multiplier allowed by the pivot test |d_i| ≥ u·max_k |a'_ki|.
        let l_max = if self.pivot_tolerance > 0.0 {
            1.0 / self.pivot_tolerance
        } else {
            f64::INFINITY
        };
        let mut unstable = false;
        self.use_pivoted = false;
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
                unstable |= lki.abs() > l_max;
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
        self.unstable = unstable;
        let wanted = self.pivot_tolerance > 0.0
            && match self.pivot_policy {
                PivotPolicy::Always => unstable || inertia.zero > 0,
                PivotPolicy::ZeroPivotsWithBackoff => inertia.zero > 0,
            };
        let skip = wanted
            && self.pivot_policy == PivotPolicy::ZeroPivotsWithBackoff
            && self.pivot_skip > 0;
        if skip {
            self.pivot_skip -= 1;
        }
        if wanted && !skip {
            // The static order met a pivot that fails the threshold test, or a zero pivot:
            // refactor with 1×1/2×2 threshold pivots and delayed pivots. If that needs much more
            // fill than the static order (measured: 1.4e6 nonzeros in L on a docs/gekko_examples
            // IMODE 6 model, n = 11501), keep the static result: zero pivots then go to the
            // caller's regularization as before (δc makes a KKT matrix quasi-definite, and then
            // every order is safe).
            let budget = FILL_BUDGET * self.lp[n] + n;
            if let Some(inr) = self
                .pivoted
                .factor(
                    &mut self.pivot_work,
                    n,
                    &self.ap,
                    &self.ai,
                    ax,
                    tiny,
                    self.pivot_tolerance,
                    budget,
                    WORK_BUDGET * self.static_work,
                )
                // An elimination that overflows is abandoned like one over budget: the static
                // factorization above is complete and finite.
                .unwrap_or(None)
            {
                self.use_pivoted = true;
                self.pivot_misses = 0;
                inertia = inr;
            } else {
                self.pivot_misses = (self.pivot_misses + 1).min(BACKOFF_MAX);
                self.pivot_skip = (1usize << self.pivot_misses) - 1;
            }
        }
        self.inertia = inertia;
        Ok(inertia)
    }

    /// Set the threshold `u` of the pivot test ([`PIVOT_TOLERANCE`] is recommended). The default
    /// `0` disables the pivoting fallback: every pivot is taken in the static order.
    pub fn set_pivot_tolerance(&mut self, u: f64) {
        self.pivot_tolerance = u.clamp(0.0, 0.5);
    }

    /// Choose when the pivoting fallback runs (default [`PivotPolicy::Always`]); resets the
    /// backoff state.
    /// The pivot policy in force.
    pub fn pivot_policy(&self) -> PivotPolicy {
        self.pivot_policy
    }

    /// True when the last factorization is the static one and it took a multiplier above
    /// `1/u` (possible only under [`PivotPolicy::ZeroPivotsWithBackoff`]): refactoring under
    /// [`PivotPolicy::Always`] may then give a more accurate factor (IPOPT's
    /// `IncreaseQuality`).
    pub fn static_unstable(&self) -> bool {
        self.unstable && !self.use_pivoted && self.pivot_tolerance > 0.0
    }

    pub fn set_pivot_policy(&mut self, policy: PivotPolicy) {
        self.pivot_policy = policy;
        self.pivot_skip = 0;
        self.pivot_misses = 0;
    }

    /// Counters of the last factorization when it needed pivoting (`None` when the static
    /// order passed the pivot test).
    pub fn pivot_stats(&self) -> Option<PivotStats> {
        self.use_pivoted.then_some(self.pivoted.stats)
    }

    /// Inertia of the last factorization.
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    fn solve_once(&self, b: &mut [f64]) {
        let n = self.n;
        let mut x: Vec<f64> = (0..n).map(|k| b[self.perm[k]]).collect();
        if self.use_pivoted {
            self.pivoted.solve(&mut x);
            for k in 0..n {
                b[self.perm[k]] = x[k];
            }
            return;
        }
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
        // The iterate before the last correction, returned if that correction made the
        // residual worse (refinement with an unstable factor can diverge; review O-08).
        let mut before: Option<Vec<f64>> = None;
        for _ in 0..refine {
            let ax = self.mul(b);
            let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(a, c)| a - c).collect();
            let rn = norm(&r);
            if rn > prev || !rn.is_finite() {
                if let Some(x) = before.take() {
                    b.copy_from_slice(&x);
                }
                break;
            }
            if rn == 0.0 || rn >= 0.5 * prev {
                break;
            }
            prev = rn;
            before = Some(b.to_vec());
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

    /// The elimination order, `perm[new] = old`.
    pub fn permutation(&self) -> &[usize] {
        &self.perm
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
    fn a_given_order_is_used_and_a_bad_one_rejected() {
        let (n, c, v) = kkt(60, 25, 7, 1e-8, true);
        let mut s = SparseLdlt::analyze(n, &c).unwrap();
        let inr = s.factor(&v).unwrap();
        // The same order gives the same factor; a superset pattern's order (the KKT's, reused
        // for the least-squares multiplier system) serves the sub-pattern.
        let mut t = SparseLdlt::analyze_ordered(n, &c, s.permutation().to_vec()).unwrap();
        assert_eq!(t.factor(&v).unwrap(), inr);
        assert_eq!(t.inverse_permutation(), s.inverse_permutation());
        let sub: Vec<usize> = (0..c.len())
            .filter(|&e| c[e].0 >= 60 || c[e].0 == c[e].1)
            .collect();
        let cs: Vec<(usize, usize)> = sub.iter().map(|&e| c[e]).collect();
        let vs: Vec<f64> = sub
            .iter()
            .map(|&e| if c[e].0 < 60 { 1.0 } else { v[e] })
            .collect();
        let mut u = SparseLdlt::analyze_ordered(n, &cs, s.permutation().to_vec()).unwrap();
        let iu = u.factor(&vs).unwrap();
        assert_eq!(iu, Ldlt::factor(&dense(n, &cs, &vs)).unwrap().inertia());
        let b: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
        let mut x = b.clone();
        u.solve(&mut x, 3).unwrap();
        let res = u
            .mul(&x)
            .iter()
            .zip(&b)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0, f64::max);
        let xn = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(res < 1e-8 * (1.0 + xn), "residual {res}, |x| {xn}");
        let mut bad = s.permutation().to_vec();
        bad[1] = bad[0];
        assert!(SparseLdlt::analyze_ordered(n, &c, bad).is_err());
        assert!(SparseLdlt::analyze_ordered(n, &c, vec![0; 3]).is_err());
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
    fn minimum_degree_bitset_equals_the_set_version() {
        // Random sparse and dense-ish patterns, including the bitset's word boundaries.
        let mut seed = 12345u64;
        let mut rnd = |m: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % m
        };
        for &(n, edges) in &[
            (1, 0),
            (2, 1),
            (63, 80),
            (64, 200),
            (65, 300),
            (130, 2000),
            (300, 900),
        ] {
            let mut c: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
            for _ in 0..edges {
                let (i, j) = (rnd(n), rnd(n));
                c.push((i.max(j), i.min(j)));
            }
            assert_eq!(
                minimum_degree_bitset(n, &c),
                minimum_degree_sets(n, &c),
                "n = {n}"
            );
        }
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

    fn residual(s: &SparseLdlt, x: &[f64], b: &[f64]) -> f64 {
        s.mul(x)
            .iter()
            .zip(b)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0, f64::max)
    }

    /// With a tiny δc the static order meets tiny pivots; the pivoting fallback must give the
    /// inertia of the dense Bunch–Kaufman factorization (an independent reference) and an
    /// accurate solve.
    #[test]
    fn pivoting_matches_dense_inertia_with_tiny_constraint_block() {
        let mut pivoted = 0;
        for seed in 1u64..40 {
            for indefinite in [false, true] {
                let (n, c, v) = kkt(50, 20, seed, 1e-11, indefinite);
                let d = Ldlt::factor(&dense(n, &c, &v)).unwrap();
                let mut s = SparseLdlt::analyze(n, &c).unwrap();
                s.set_pivot_tolerance(PIVOT_TOLERANCE);
                let inr = s.factor(&v).unwrap();
                assert_eq!(inr, d.inertia(), "seed {seed} indefinite {indefinite}");
                pivoted += s.pivot_stats().is_some() as usize;
                if inr.zero > 0 {
                    continue;
                }
                let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
                let mut x = b.clone();
                s.solve(&mut x, 3).unwrap();
                let r = residual(&s, &x, &b);
                assert!(r < 1e-9, "seed {seed} residual {r:e}");
            }
        }
        assert!(pivoted > 10, "only {pivoted} matrices needed pivoting");
    }

    #[test]
    fn two_by_two_pivot_and_zero_pivots() {
        // [[ε, 1], [1, ε]], ε = 1e-12: no acceptable 1×1 pivot; inertia (1, 1, 0).
        let c = vec![(0, 0), (1, 0), (1, 1)];
        let mut s = SparseLdlt::analyze(2, &c).unwrap();
        // The fallback is off by default: the static code takes ε as a pivot.
        s.factor(&[1e-12, 1.0, 1e-12]).unwrap();
        assert!(s.pivot_stats().is_none());
        s.set_pivot_tolerance(PIVOT_TOLERANCE);
        let inr = s.factor(&[1e-12, 1.0, 1e-12]).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (1, 1, 0));
        assert_eq!(s.pivot_stats().unwrap().two_by_two, 1);
        let b = [2.0, 3.0];
        let mut x = b.to_vec();
        s.solve(&mut x, 0).unwrap();
        assert!(residual(&s, &x, &b) < 1e-14);
        // With pivoting disabled the static code takes ε as a pivot (no fallback).
        s.set_pivot_tolerance(0.0);
        s.factor(&[1e-12, 1.0, 1e-12]).unwrap();
        assert!(s.pivot_stats().is_none());
        // An exact zero pivot of the static order is pivoted around too (within the fill
        // budget): [[0, 1], [1, 0]] has inertia (1, 1, 0).
        s.set_pivot_tolerance(PIVOT_TOLERANCE);
        let inr = s.factor(&[0.0, 1.0, 0.0]).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (1, 1, 0));
        // With pivoting disabled it is reported as a zero pivot, as before.
        s.set_pivot_tolerance(0.0);
        let inr = s.factor(&[0.0, 1.0, 0.0]).unwrap();
        assert!(inr.zero > 0);
        assert!(s.pivot_stats().is_none());
    }

    /// A tiny (not zero) pivot met in the static order: the static code gives a wrong inertia
    /// or an inaccurate solve, the pivoted one matches the dense reference.
    #[test]
    fn zero_pivot_policy_keeps_large_multipliers_and_backs_off() {
        // A tiny but nonzero static pivot: the default policy repairs it, the zero-pivot policy
        // keeps the static factor (its inertia is still exact here, Sylvester's law).
        let c = vec![(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)];
        let v = [1e-12, 1.0, 1.0, 1.0, 2.0];
        let d = Ldlt::factor(&dense(3, &c, &v)).unwrap();
        let mut s = SparseLdlt::analyze(3, &c).unwrap();
        s.set_pivot_tolerance(PIVOT_TOLERANCE);
        s.set_pivot_policy(PivotPolicy::ZeroPivotsWithBackoff);
        assert_eq!(s.factor(&v).unwrap(), d.inertia());
        assert!(s.pivot_stats().is_none());
        // [[0, 1], [1, 0]] in the static order has a zero first pivot; a 2×2 pivot fixes it.
        // [[0, 0], [0, 0]] has no acceptable pivot at all: the attempt gives up.
        let c = vec![(0, 0), (1, 0), (1, 1)];
        let mut s = SparseLdlt::analyze(2, &c).unwrap();
        s.set_pivot_tolerance(PIVOT_TOLERANCE);
        s.set_pivot_policy(PivotPolicy::ZeroPivotsWithBackoff);
        let good = [0.0, 1.0, 0.0];
        let bad = [0.0, 0.0, 0.0];
        assert_eq!(s.factor(&good).unwrap().zero, 0);
        // One give-up skips the next attempt, two in a row skip the next three.
        assert!(s.factor(&bad).unwrap().zero > 0);
        assert!(s.factor(&good).unwrap().zero > 0, "skipped: static result");
        assert!(s.factor(&bad).unwrap().zero > 0);
        for _ in 0..3 {
            assert!(s.factor(&good).unwrap().zero > 0, "skipped: static result");
        }
        // The next attempt runs and succeeds, which resets the backoff.
        assert_eq!(s.factor(&good).unwrap().zero, 0);
        assert!(s.factor(&bad).unwrap().zero > 0);
        assert!(s.factor(&good).unwrap().zero > 0, "skipped once");
        assert_eq!(s.factor(&good).unwrap().zero, 0);
    }

    #[test]
    fn tiny_static_pivot_is_repaired() {
        // [[1e-12, 1, 0], [1, 1, 1], [0, 1, 2]] is indefinite with inertia (2, 1, 0).
        let c = vec![(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)];
        let v = [1e-12, 1.0, 1.0, 1.0, 2.0];
        let d = Ldlt::factor(&dense(3, &c, &v)).unwrap();
        let mut s = SparseLdlt::analyze(3, &c).unwrap();
        s.set_pivot_tolerance(PIVOT_TOLERANCE);
        let inr = s.factor(&v).unwrap();
        assert_eq!(inr, d.inertia());
        assert!(s.pivot_stats().is_some());
        let b = [1.0, 2.0, 3.0];
        let mut x = b.to_vec();
        s.solve(&mut x, 0).unwrap();
        assert!(residual(&s, &x, &b) < 1e-12);
    }

    #[test]
    fn factor_rejects_wrong_value_count_and_non_finite_values() {
        let c = vec![(0, 0), (1, 0), (1, 1)];
        let mut s = SparseLdlt::analyze(2, &c).unwrap();
        match s.factor(&[1.0, 2.0]).unwrap_err() {
            LinalgError::Dimension(m) => assert!(m.contains("2 values for 3 entries"), "{m}"),
            e => panic!("expected Dimension, got {e:?}"),
        }
        assert_eq!(
            s.factor(&[1.0, f64::NAN, 1.0]).unwrap_err(),
            LinalgError::NonFinite
        );
        assert_eq!(
            s.factor(&[1.0, f64::INFINITY, 1.0]).unwrap_err(),
            LinalgError::NonFinite
        );
    }

    /// A = [[1e290, 1e300], [1e300, 1e290]] has finite entries and both diagonals exceed the
    /// zero-pivot threshold (1e-14 * 1e300), but the Schur complement 1e290 - 1e300 * 1e300 / 1e290
    /// = 1e290 - 1e310 overflows to -inf whichever variable is eliminated first.
    #[test]
    fn overflowing_pivot_update_is_reported_as_non_finite() {
        let mut s = SparseLdlt::analyze(2, &[(0, 0), (1, 0), (1, 1)]).unwrap();
        assert_eq!(
            s.factor(&[1e290, 1e300, 1e290]).unwrap_err(),
            LinalgError::NonFinite
        );
    }

    #[test]
    fn solve_reports_dimension_singular_and_non_finite_solution() {
        let c = vec![(0, 0), (1, 0), (1, 1)];
        let mut s = SparseLdlt::analyze(2, &c).unwrap();
        s.factor(&[1.0, 0.0, 1.0]).unwrap();
        match s.solve(&mut [0.0; 3], 0).unwrap_err() {
            LinalgError::Dimension(m) => assert!(m.contains("rhs of length 3 for n = 2"), "{m}"),
            e => panic!("expected Dimension, got {e:?}"),
        }
        // A = I: a NaN right-hand side propagates to a non-finite solution.
        let mut b = [f64::NAN, 1.0];
        assert_eq!(s.solve(&mut b, 0).unwrap_err(), LinalgError::NonFinite);
        // All-zero matrix: zero pivots, so solving is refused.
        let inr = s.factor(&[0.0, 0.0, 0.0]).unwrap();
        assert_eq!(inr.zero, 2);
        assert_eq!(
            s.solve(&mut [1.0, 1.0], 0).unwrap_err(),
            LinalgError::Singular { step: 0 }
        );
    }

    #[test]
    fn accessors_report_dimension_inertia_and_a_valid_inverse_permutation() {
        let c = vec![(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)];
        let mut s = SparseLdlt::analyze(3, &c).unwrap();
        assert_eq!(s.n(), 3);
        // A = [[1,1,0],[1,-3,1],[0,1,2]]: leading pivot 1 > 0, then -3 - 1 < 0, then 2 + 1/4 > 0.
        let inr = s.factor(&[1.0, 1.0, -3.0, 1.0, 2.0]).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (2, 1, 0));
        assert_eq!(s.inertia(), inr);
        let mut seen = s.inverse_permutation().to_vec();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2]);
    }
}
