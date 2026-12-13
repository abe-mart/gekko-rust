//! Smoothing tensor-product spline through data on a rectangular grid (`m.bspline(...,
//! data=True)`; contracts A-40).
//!
//! The method is Dierckx's (P. Dierckx, "A fast algorithm for smoothing data on a rectangular
//! grid while using spline functions", SIAM J. Numer. Anal. 19 (1982) 1286–1304; *Curve and
//! Surface Fitting with Splines*, Oxford 1993, ch. 10), the one behind FITPACK's `regrid` and
//! scipy's `RectBivariateSpline`, written here from the published description; it is checked
//! against scipy (tests in `tests/python/test_splines.py`).
//!
//! Given data `z[i][j]` at `(x_i, y_j)`, degrees `kx`, `ky` and a smoothing factor `s ≥ 0`:
//!
//! * `s = 0`: the interpolating spline, with interior knots at the data points (odd degree:
//!   `x_{(k+1)/2+1} …`, even degree: midpoints), so `fp = Σ (z − S)² = 0`.
//! * `s > 0`: knots are added, starting from none (one polynomial patch), until the least-squares
//!   spline has `fp ≤ s`. If the polynomial already has `fp₀ ≤ s` it is the answer. Each round
//!   adds knots in one direction (the one that asks for fewer, alternating on ties), each at the
//!   middle data point of the knot interval with the largest residual sum; how many follows the
//!   last round's reduction of `fp`. Then the smoothing spline on those knots
//!   minimizes the jumps of the k-th derivatives at the interior knots subject to `fp = s`
//!   (within `0.001 s`): the jump rows enter the least-squares problem with weight `1/p`, and `p`
//!   is found by rational interpolation between the polynomial (`p = 0`) and the least-squares
//!   spline (`p = ∞`).
//!
//! The least-squares problems keep the tensor structure: with `Ax = [Bx(x); Jx/p]` and
//! `Ay = [By(y); Jy/p]`, the coefficients are `C = Ax⁺ [Z 0; 0 0] (Ay⁺)ᵀ`, solved here by dense
//! Householder QR (Golub & Van Loan, *Matrix Computations*, §5.2) one direction at a time.

use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::table::basis_values;

/// Relative tolerance on `fp = s` (FITPACK's `tol`).
const TOL: f64 = 1e-3;
/// Iterations of the search for the smoothing parameter.
const MAX_P_ITER: usize = 20;

/// A fitted surface in the FITPACK `bispev` convention: `c[a * (ty.len() - ky - 1) + b]`
/// multiplies `B_a(x) B_b(y)`.
#[derive(Clone, Debug, PartialEq)]
pub struct GridSpline {
    /// Knots in x.
    pub tx: Vec<f64>,
    /// Knots in y.
    pub ty: Vec<f64>,
    /// Coefficients.
    pub c: Vec<f64>,
    /// Sum of squared residuals at the data.
    pub fp: f64,
    /// How the fit ended.
    pub kind: GridFitKind,
}

/// Which spline [`smoothing_grid_spline`] returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridFitKind {
    /// `s = 0`, or as many knots as data: the interpolating spline.
    Interpolating,
    /// One polynomial patch (no interior knots) has `fp ≤ s`.
    Polynomial,
    /// The least-squares spline on the knots found has `|fp − s| ≤ 0.001 s`.
    LeastSquares,
    /// The smoothing spline with `|fp − s| ≤ 0.001 s` for this `p`.
    Smoothing {
        /// Smoothing parameter (weight `1/p` on the jump rows).
        p: f64,
    },
}

fn invalid(msg: String) -> ModelError {
    Diagnostic::new(ErrorKind::InvalidModel, msg).into()
}

/// Fit the smoothing spline of degrees `kx`, `ky` (1 to 5) to `z` (row `i` holds the values at
/// `x_i`, `z[i * y.len() + j]`), with smoothing factor `s ≥ 0`.
pub fn smoothing_grid_spline(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    kx: usize,
    ky: usize,
    s: f64,
) -> Result<GridSpline, ModelError> {
    let (mx, my) = (x.len(), y.len());
    for (d, k, axis) in [(x, kx, "x"), (y, ky, "y")] {
        if !(1..=5).contains(&k) {
            return Err(invalid(format!(
                "spline degree in {axis} must be 1 to 5, got {k}"
            )));
        }
        if d.len() <= k {
            return Err(invalid(format!(
                "a spline of degree {k} needs more than {k} data points in {axis}, got {}",
                d.len()
            )));
        }
        if d.iter().any(|v| !v.is_finite()) || d.windows(2).any(|w| w[1] <= w[0]) {
            return Err(invalid(format!(
                "{axis} data must be finite and strictly increasing"
            )));
        }
    }
    if z.len() != mx * my || z.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!(
            "z data must be {mx} x {my} finite numbers, got {}",
            z.len()
        )));
    }
    if !(s >= 0.0 && s.is_finite()) {
        return Err(invalid(format!(
            "the smoothing factor must be a finite number >= 0, got {s}"
        )));
    }
    let mut ax = Axis::new(x, kx);
    let mut ay = Axis::new(y, ky);
    if s == 0.0 {
        ax.interpolation_knots();
        ay.interpolation_knots();
        let f = fit(&ax, &ay, z, None)?;
        return Ok(f.into_spline(&ax, &ay, GridFitKind::Interpolating));
    }
    let acc = TOL * s;
    let (nmaxx, nmaxy) = (mx + kx + 1, my + ky + 1);
    // Knot search: least-squares splines on growing knot sets.
    let mut lastdi = 0i32;
    let (mut nplusx, mut nplusy) = (0usize, 0usize);
    let (mut fpold, mut reducx, mut reducy) = (0.0, 0.0, 0.0);
    let mut fp0 = 0.0;
    let mut f;
    let mut rounds = 0;
    loop {
        rounds += 1;
        if rounds > mx + my {
            return Err(invalid(format!(
                "the smoothing spline did not reach sf = {s} while adding knots"
            )));
        }
        let poly = ax.interior() == 0 && ay.interior() == 0;
        f = fit(&ax, &ay, z, None)?;
        if poly {
            fp0 = f.fp;
        }
        let fpms = f.fp - s;
        if fpms.abs() < acc {
            let kind = if poly {
                GridFitKind::Polynomial
            } else {
                GridFitKind::LeastSquares
            };
            return Ok(f.into_spline(&ax, &ay, kind));
        }
        if fpms < 0.0 {
            if poly {
                return Ok(f.into_spline(&ax, &ay, GridFitKind::Polynomial));
            }
            break;
        }
        if ax.t.len() == nmaxx && ay.t.len() == nmaxy {
            return Ok(f.into_spline(&ax, &ay, GridFitKind::Interpolating));
        }
        if lastdi < 0 {
            reducx = fpold - f.fp;
        } else if lastdi > 0 {
            reducy = fpold - f.fp;
        }
        fpold = f.fp;
        let count = |n_interior: usize, nplus: usize, reduc: f64| -> usize {
            if n_interior == 0 {
                return 1;
            }
            let mut npl1 = 2 * nplus as i64;
            if reduc > acc {
                npl1 = (nplus as f64 * fpms / reduc) as i64;
            }
            (2 * nplus as i64).min(npl1.max((nplus / 2) as i64).max(1)) as usize
        };
        let nplx = count(ax.interior(), nplusx, reducx);
        let nply = count(ay.interior(), nplusy, reducy);
        let mut in_x = match nplx.cmp(&nply) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Greater => false,
            std::cmp::Ordering::Equal => lastdi >= 0,
        };
        if in_x && ax.t.len() == nmaxx {
            in_x = false;
        } else if !in_x && ay.t.len() == nmaxy {
            in_x = true;
        }
        ax.fpint = f.fpx.clone();
        ay.fpint = f.fpy.clone();
        // A direction with no knot interval that holds data points and residuals cannot take a
        // knot; the other one is tried (FITPACK's fpknot then counts a knot it never sets).
        let mut added = 0;
        for dir in [in_x, !in_x] {
            if dir {
                lastdi = -1;
                nplusx = nplx;
                for _ in 0..nplusx {
                    if ax.t.len() == nmaxx || !ax.add_knot() {
                        break;
                    }
                    added += 1;
                }
            } else {
                lastdi = 1;
                nplusy = nply;
                for _ in 0..nplusy {
                    if ay.t.len() == nmaxy || !ay.add_knot() {
                        break;
                    }
                    added += 1;
                }
            }
            if added > 0 {
                break;
            }
        }
        if added == 0 {
            return Err(invalid(format!(
                "the smoothing spline cannot reach sf = {s}: no knot interval left to split \
                 (sf is probably too small for the data)"
            )));
        }
    }
    // Smoothing: find p with fp(p) = s; fp(0) = fp0 (polynomial), fp(∞) = f.fp < s.
    let (mut p1, mut f1) = (0.0, fp0 - s);
    let (mut p3, mut f3) = (-1.0, f.fp - s);
    let mut p = 1.0;
    let (mut ich1, mut ich3) = (false, false);
    for iter in 1..=MAX_P_ITER {
        let g = fit(&ax, &ay, z, Some(p))?;
        let fpms = g.fp - s;
        if fpms.abs() < acc {
            return Ok(g.into_spline(&ax, &ay, GridFitKind::Smoothing { p }));
        }
        if iter == MAX_P_ITER {
            break;
        }
        let (p2, f2) = (p, fpms);
        if !ich3 {
            if f2 - f3 <= acc {
                // p too large.
                p3 = p2;
                f3 = f2;
                p *= 0.04;
                if p <= p1 {
                    p = 0.9 * p1 + 0.1 * p2;
                }
                continue;
            }
            if f2 < 0.0 {
                ich3 = true;
            }
        }
        if !ich1 {
            if f1 - f2 <= acc {
                // p too small.
                p1 = p2;
                f1 = f2;
                p /= 0.04;
                if p3 >= 0.0 && p >= p3 {
                    p = 0.1 * p2 + 0.9 * p3;
                }
                continue;
            }
            if f2 > 0.0 {
                ich1 = true;
            }
        }
        if f2 >= f1 || f2 <= f3 {
            return Err(invalid(format!(
                "the smoothing spline could not reach sf = {s}: the smoothing factor is \
                 probably too small for the data"
            )));
        }
        p = rational_root(&mut p1, &mut f1, p2, f2, &mut p3, &mut f3);
    }
    Err(invalid(format!(
        "the smoothing spline did not reach sf = {s} within {MAX_P_ITER} iterations"
    )))
}

/// Root of the rational function `(u p + v)/(p + w)` through `(p1, f1)`, `(p2, f2)`, `(p3, f3)`
/// (`p3 < 0` stands for ∞), and the bracket update (Dierckx 1993, §4.1.3).
fn rational_root(p1: &mut f64, f1: &mut f64, p2: f64, f2: f64, p3: &mut f64, f3: &mut f64) -> f64 {
    let p = if *p3 > 0.0 {
        let h1 = *f1 * (f2 - *f3);
        let h2 = f2 * (*f3 - *f1);
        let h3 = *f3 * (*f1 - f2);
        -(*p1 * p2 * h3 + p2 * *p3 * h1 + *p3 * *p1 * h2) / (*p1 * h1 + p2 * h2 + *p3 * h3)
    } else {
        (*p1 * (*f1 - *f3) * f2 - p2 * (f2 - *f3) * *f1) / ((*f1 - f2) * *f3)
    };
    if f2 < 0.0 {
        *p3 = p2;
        *f3 = f2;
    } else {
        *p1 = p2;
        *f1 = f2;
    }
    p
}

/// One direction: data, degree, knots, and the knot search's bookkeeping.
struct Axis<'a> {
    d: &'a [f64],
    k: usize,
    t: Vec<f64>,
    /// Interior data points (the first and last excluded) in each knot interval.
    nrdata: Vec<usize>,
    /// Residual sum of the last least-squares fit in each knot interval.
    fpint: Vec<f64>,
}

impl<'a> Axis<'a> {
    fn new(d: &'a [f64], k: usize) -> Self {
        let (a, b) = (d[0], d[d.len() - 1]);
        let mut t = vec![a; k + 1];
        t.extend(std::iter::repeat(b).take(k + 1));
        Axis {
            d,
            k,
            t,
            nrdata: vec![d.len() - 2],
            fpint: vec![0.0],
        }
    }

    fn interior(&self) -> usize {
        self.t.len() - 2 * self.k - 2
    }

    fn coefficients(&self) -> usize {
        self.t.len() - self.k - 1
    }

    /// Knots of the interpolating spline: at data points for odd degree, midway between them
    /// for even degree.
    fn interpolation_knots(&mut self) {
        let (m, k) = (self.d.len(), self.k);
        let (a, b) = (self.d[0], self.d[m - 1]);
        let mut t = vec![a; k + 1];
        for l in 1..=m - k - 1 {
            // 0-based data index of the 1-based FITPACK rule.
            if k % 2 == 1 {
                t.push(self.d[k.div_ceil(2) + l - 1]);
            } else {
                let j = k / 2 + l;
                t.push(0.5 * (self.d[j] + self.d[j - 1]));
            }
        }
        t.extend(std::iter::repeat(b).take(k + 1));
        self.t = t;
    }

    /// Add one knot at the middle data point of the interval with the largest residual sum
    /// among those holding data points.
    fn add_knot(&mut self) -> bool {
        let mut fpmax = 0.0;
        let mut pick: Option<(usize, usize, usize)> = None; // (interval, points, first index)
        let mut begin = 1usize; // 0-based index of the first interior data point
        for (j, (&np, &fpi)) in self.nrdata.iter().zip(&self.fpint).enumerate() {
            if fpi > fpmax && np > 0 {
                fpmax = fpi;
                pick = Some((j, np, begin));
            }
            begin += np + 1;
        }
        let Some((j, maxpt, first)) = pick else {
            return false;
        };
        let ihalf = maxpt / 2 + 1;
        let at = first + ihalf - 1;
        let (left, right) = (ihalf - 1, maxpt - ihalf);
        self.nrdata[j] = left;
        self.nrdata.insert(j + 1, right);
        self.fpint[j] = fpmax * left as f64 / maxpt as f64;
        self.fpint
            .insert(j + 1, fpmax * right as f64 / maxpt as f64);
        self.t.insert(j + self.k + 1, self.d[at]);
        true
    }

    /// Non-zero B-splines at each data point: (first basis index, values).
    fn observations(&self) -> Vec<(usize, Vec<f64>)> {
        self.d
            .iter()
            .map(|&u| {
                let (l, b) = basis_values(&self.t, self.k, u);
                (l - self.k, b)
            })
            .collect()
    }

    /// Jumps of the k-th derivative of the B-splines at the interior knots (Dierckx 1993,
    /// §5.2.2), scaled by `((n − 2k − 1)/(b − a))^k`: row `r` (knot `t[r + k + 1]`) holds the
    /// `k + 2` values for basis functions `r ..= r + k + 1`.
    fn jumps(&self) -> Vec<Vec<f64>> {
        let (t, k) = (&self.t, self.k);
        let n = t.len();
        let fac = (n - 2 * k - 1) as f64 / (t[n - k - 1] - t[k]);
        (k + 1..=n - k - 2)
            .map(|l| {
                let mut h = vec![0.0; 2 * k + 2];
                for j in 0..=k {
                    h[j] = t[l] - t[l + j - k - 1];
                    h[k + 1 + j] = t[l] - t[l + j + 1];
                }
                (0..k + 2)
                    .map(|j| {
                        let mut prod = h[j];
                        for i in 1..=k {
                            prod *= h[j + i] * fac;
                        }
                        let b = l - k - 1 + j;
                        (t[b + k + 1] - t[b]) / prod
                    })
                    .collect()
            })
            .collect()
    }
}

/// A least-squares or smoothing fit on fixed knots.
struct Fit {
    c: Vec<f64>,
    fp: f64,
    fpx: Vec<f64>,
    fpy: Vec<f64>,
}

impl Fit {
    fn into_spline(self, ax: &Axis, ay: &Axis, kind: GridFitKind) -> GridSpline {
        GridSpline {
            tx: ax.t.clone(),
            ty: ay.t.clone(),
            c: self.c,
            fp: self.fp,
            kind,
        }
    }
}

/// Design matrix of one direction: observation rows, then (smoothing) the jump rows over `p`.
fn design(a: &Axis, obs: &[(usize, Vec<f64>)], p: Option<f64>) -> Vec<Vec<f64>> {
    let nc = a.coefficients();
    let mut rows: Vec<Vec<f64>> = obs
        .iter()
        .map(|(f, v)| {
            let mut r = vec![0.0; nc];
            r[*f..*f + v.len()].copy_from_slice(v);
            r
        })
        .collect();
    if let Some(p) = p {
        for (r, jump) in a.jumps().into_iter().enumerate() {
            let mut row = vec![0.0; nc];
            for (j, v) in jump.into_iter().enumerate() {
                row[r + j] = v / p;
            }
            rows.push(row);
        }
    }
    rows
}

fn fit(ax: &Axis, ay: &Axis, z: &[f64], p: Option<f64>) -> Result<Fit, ModelError> {
    let (mx, my) = (ax.d.len(), ay.d.len());
    let (ncx, ncy) = (ax.coefficients(), ay.coefficients());
    let (ox, oy) = (ax.observations(), ay.observations());
    // Stage x: W (ncx × my) = Ax⁺ [Z; 0].
    let dx = design(ax, &ox, p);
    let mut rhs = vec![vec![0.0; my]; dx.len()];
    for i in 0..mx {
        rhs[i].copy_from_slice(&z[i * my..(i + 1) * my]);
    }
    let w = least_squares(dx, rhs)?;
    // Stage y: Cᵀ (ncy × ncx) = Ay⁺ [Wᵀ; 0].
    let dy = design(ay, &oy, p);
    let mut rhs = vec![vec![0.0; ncx]; dy.len()];
    for (j, r) in rhs.iter_mut().enumerate().take(my) {
        for (a, v) in r.iter_mut().enumerate() {
            *v = w[a][j];
        }
    }
    let ct = least_squares(dy, rhs)?;
    let mut c = vec![0.0; ncx * ncy];
    for a in 0..ncx {
        for b in 0..ncy {
            c[a * ncy + b] = ct[b][a];
        }
    }
    // Residuals, with each interval's sum; a point on a knot counts half to each side.
    let mut fp = 0.0;
    let mut fpx = vec![0.0; ax.interior() + 1];
    let mut fpy = vec![0.0; ay.interior() + 1];
    let mut prev_a = 0usize;
    for (i, (fa, bx)) in ox.iter().enumerate() {
        let a = *fa;
        let mut prev_b = 0usize;
        for (j, (fb, by)) in oy.iter().enumerate() {
            let b = *fb;
            let mut sh = 0.0;
            for (l1, vx) in bx.iter().enumerate() {
                for (l2, vy) in by.iter().enumerate() {
                    sh += vx * vy * c[(a + l1) * ncy + b + l2];
                }
            }
            let r2 = (z[i * my + j] - sh).powi(2);
            fp += r2;
            fpx[a] += r2;
            fpy[b] += r2;
            let half = 0.5 * r2;
            if b != prev_b {
                fpy[b] -= half;
                fpy[b - 1] += half;
            }
            prev_b = b;
            if a != prev_a {
                fpx[a] -= half;
                fpx[a - 1] += half;
            }
        }
        prev_a = a;
    }
    Ok(Fit { c, fp, fpx, fpy })
}

/// Solve `min ‖A X − B‖_F` for full-column-rank `A` (rows) by Householder QR.
#[allow(clippy::needless_range_loop)] // index form mirrors the textbook algorithm
fn least_squares(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, ModelError> {
    let m = a.len();
    let n = a.first().map_or(0, Vec::len);
    let r = b.first().map_or(0, Vec::len);
    let scale = a
        .iter()
        .flatten()
        .fold(0.0f64, |s, v| s.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    for j in 0..n {
        let norm = (j..m).map(|i| a[i][j] * a[i][j]).sum::<f64>().sqrt();
        if norm <= 1e-13 * scale {
            return Err(invalid(
                "the spline fit is rank deficient (too few data points between knots)".into(),
            ));
        }
        let alpha = if a[j][j] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (j..m).map(|i| a[i][j]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv > 0.0 {
            for col in j..n {
                let d: f64 = (j..m).map(|i| v[i - j] * a[i][col]).sum::<f64>() * 2.0 / vv;
                for i in j..m {
                    a[i][col] -= d * v[i - j];
                }
            }
            for col in 0..r {
                let d: f64 = (j..m).map(|i| v[i - j] * b[i][col]).sum::<f64>() * 2.0 / vv;
                for i in j..m {
                    b[i][col] -= d * v[i - j];
                }
            }
        }
    }
    let mut x = vec![vec![0.0; r]; n];
    for col in 0..r {
        for j in (0..n).rev() {
            let s: f64 = (j + 1..n).map(|l| a[j][l] * x[l][col]).sum();
            x[j][col] = (b[j][col] - s) / a[j][j];
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::Table;

    fn grid(f: impl Fn(f64, f64) -> f64, x: &[f64], y: &[f64]) -> Vec<f64> {
        x.iter()
            .flat_map(|&a| y.iter().map(move |&b| (a, b)))
            .map(|(a, b)| f(a, b))
            .collect()
    }

    fn lin(a: f64, b: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()
    }

    #[test]
    fn interpolation_reproduces_the_data() {
        let (x, y) = (lin(0.0, 2.0, 9), lin(-1.0, 1.0, 7));
        let z = grid(|a, b| (a * 1.3).sin() * (2.0 * b).cos() + a * b, &x, &y);
        for (kx, ky) in [(3, 3), (1, 1), (2, 3), (5, 4)] {
            let g = smoothing_grid_spline(&x, &y, &z, kx, ky, 0.0).unwrap();
            assert_eq!(g.kind, GridFitKind::Interpolating);
            let t = Table::bspline2(g.tx, g.ty, g.c, kx, ky).unwrap();
            for (i, &a) in x.iter().enumerate() {
                for (j, &b) in y.iter().enumerate() {
                    let v = t.eval2(a, b).v;
                    assert!((v - z[i * y.len() + j]).abs() < 1e-10, "{kx}{ky}");
                }
            }
        }
    }

    #[test]
    fn a_polynomial_of_the_degree_is_one_patch() {
        let (x, y) = (lin(0.0, 1.0, 8), lin(0.0, 3.0, 6));
        let z = grid(|a, b| 1.0 + a * a * a - 2.0 * a * b * b + b * b * b, &x, &y);
        let g = smoothing_grid_spline(&x, &y, &z, 3, 3, 0.1).unwrap();
        assert_eq!(g.kind, GridFitKind::Polynomial);
        assert!(g.fp < 1e-20);
        assert_eq!((g.tx.len(), g.ty.len()), (8, 8));
    }

    #[test]
    fn smoothing_meets_the_factor() {
        let (x, y) = (lin(-1.0, 1.0, 15), lin(0.0, 1.0, 11));
        let z = grid(|a, b| 10.0 * (5.0 * a).tanh() + (3.0 * b).sin(), &x, &y);
        for s in [0.5, 2.0, 10.0] {
            let g = smoothing_grid_spline(&x, &y, &z, 3, 3, s).unwrap();
            assert!(
                (g.fp - s).abs() <= 1e-3 * s,
                "s = {s}: fp = {} {:?}",
                g.fp,
                g.kind
            );
        }
    }

    #[test]
    fn bad_input_is_rejected() {
        let x = [0.0, 1.0, 2.0];
        assert!(smoothing_grid_spline(&x, &x, &[0.0; 9], 3, 1, 0.0).is_err());
        assert!(smoothing_grid_spline(&x, &x, &[0.0; 8], 1, 1, 0.0).is_err());
        assert!(smoothing_grid_spline(&x, &x, &[0.0; 9], 1, 1, -1.0).is_err());
        assert!(smoothing_grid_spline(&[0.0, 0.0, 1.0], &x, &[0.0; 9], 1, 1, 0.0).is_err());
    }

    /// Deterministic pseudo-noise in [-0.5, 0.5).
    fn pseudo(i: usize, j: usize) -> f64 {
        let v = ((i as f64) * 12.9898 + (j as f64) * 78.233).sin() * 43758.5453;
        v - v.floor() - 0.5
    }

    /// Data on `[0,1] x [0,2]`: kind 0 sin(3a) cos(2b), 1 sin(4b) (independent of x), 2 sin(4a),
    /// 3 a b, plus `noise` times the pseudo-noise.
    fn data(mx: usize, my: usize, kind: u8, noise: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (x, y) = (lin(0.0, 1.0, mx), lin(0.0, 2.0, my));
        let z = (0..mx * my)
            .map(|idx| {
                let (i, j) = (idx / my, idx % my);
                let (a, b) = (x[i], y[j]);
                let base = match kind {
                    0 => (3.0 * a).sin() * (2.0 * b).cos(),
                    1 => (4.0 * b).sin(),
                    2 => (4.0 * a).sin(),
                    _ => a * b,
                };
                base + noise * pseudo(i, j)
            })
            .collect();
        (x, y, z)
    }

    /// Sum of squared residuals of the returned surface at the data, evaluated independently
    /// through the B-spline table.
    fn residual_sum(g: &GridSpline, kx: usize, ky: usize, x: &[f64], y: &[f64], z: &[f64]) -> f64 {
        let t = Table::bspline2(g.tx.clone(), g.ty.clone(), g.c.clone(), kx, ky).unwrap();
        let mut sum = 0.0;
        for (i, &a) in x.iter().enumerate() {
            for (j, &b) in y.iter().enumerate() {
                let r = t.eval2(a, b).v - z[i * y.len() + j];
                sum += r * r;
            }
        }
        sum
    }

    #[test]
    fn degrees_outside_one_to_five_are_rejected() {
        let x = lin(0.0, 1.0, 9);
        for (kx, ky) in [(0, 1), (1, 6)] {
            let e = smoothing_grid_spline(&x, &x, &[0.0; 81], kx, ky, 0.0).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::InvalidModel);
            let bad = if kx == 0 { ("x", 0) } else { ("y", 6) };
            assert!(
                e.to_string().contains(&format!(
                    "spline degree in {} must be 1 to 5, got {}",
                    bad.0, bad.1
                )),
                "{e}"
            );
        }
    }

    /// A smoothing factor equal to the single-patch fit's own residual sum is met by the
    /// polynomial, and one below the data's rounding noise ends as the interpolating spline.
    #[test]
    fn the_polynomial_fit_is_returned_when_it_already_meets_the_factor() {
        let (x, y, z) = data(15, 11, 0, 0.0);
        let g0 = smoothing_grid_spline(&x, &y, &z, 3, 3, 1e12).unwrap();
        assert_eq!(g0.kind, GridFitKind::Polynomial);
        assert!(g0.fp > 1e-3, "the data is not a cubic: fp = {}", g0.fp);
        let g1 = smoothing_grid_spline(&x, &y, &z, 3, 3, g0.fp).unwrap();
        assert_eq!(g1.kind, GridFitKind::Polynomial);
        assert_eq!(g1.fp, g0.fp);
        let check = residual_sum(&g1, 3, 3, &x, &y, &z);
        assert!(
            (check - g1.fp).abs() <= 1e-9 * g1.fp,
            "{check} vs {}",
            g1.fp
        );
    }

    #[test]
    fn a_factor_below_the_rounding_noise_gives_the_interpolating_spline() {
        let (x, y, z) = data(3, 20, 1, 0.0);
        let g = smoothing_grid_spline(&x, &y, &z, 2, 2, 1e-30).unwrap();
        assert_eq!(g.kind, GridFitKind::Interpolating);
        let check = residual_sum(&g, 2, 2, &x, &y, &z);
        assert!(check < 1e-20, "{check}");
    }

    /// Least-squares ending: fp of the spline on the knots found is within 0.1 % of s.
    #[test]
    fn a_least_squares_fit_on_the_knots_found_meets_the_factor() {
        let (x, y, z) = data(3, 20, 2, 1e-9);
        let s = 10f64.powf(-17.5);
        let g = smoothing_grid_spline(&x, &y, &z, 1, 3, s).unwrap();
        assert_eq!(g.kind, GridFitKind::LeastSquares);
        assert!((g.fp - s).abs() <= 1e-3 * s, "fp {} s {s}", g.fp);
        let check = residual_sum(&g, 1, 3, &x, &y, &z);
        assert!((check - g.fp).abs() <= 1e-3 * s, "{check} vs {}", g.fp);
    }

    /// Factors far below what the data can reach in floating point are reported, not returned
    /// with a wrong fp (the search for p loses its bracket, or runs out of iterations).
    #[test]
    fn unreachable_factors_are_reported_as_errors() {
        let (x, y, z) = data(3, 20, 0, 0.0);
        let e = smoothing_grid_spline(&x, &y, &z, 1, 1, 10f64.powf(-22.5)).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(e.to_string().contains("could not reach sf"), "{e}");
        let e = smoothing_grid_spline(&x, &y, &z, 1, 1, 1e-30).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(e.to_string().contains("within 20 iterations"), "{e}");
    }

    /// Current behaviour, recorded as a suspected defect in the coverage report: exact bilinear
    /// data with s = 1e-30 on a 5 x 30 grid, degrees (1, 3), fails with a rank-deficiency
    /// error although the interpolating spline exists (s = 0 succeeds).
    #[test]
    fn rank_deficient_collocation_is_reported() {
        let (x, y, z) = data(5, 30, 3, 0.0);
        assert!(smoothing_grid_spline(&x, &y, &z, 1, 3, 0.0).is_ok());
        let e = smoothing_grid_spline(&x, &y, &z, 1, 3, 1e-30).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(e.to_string().contains("rank deficient"), "{e}");
    }

    /// The smoothing contract (FITPACK `fpgrre`): fp within 0.1 % of s, and the fp reported is
    /// the residual sum of the returned surface at the data.
    fn assert_meets_factor(
        kx: usize,
        ky: usize,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        s: f64,
    ) -> GridSpline {
        let g = smoothing_grid_spline(x, y, z, kx, ky, s).unwrap();
        assert!(
            matches!(g.kind, GridFitKind::Smoothing { .. }),
            "{:?}",
            g.kind
        );
        assert!((g.fp - s).abs() <= 1e-3 * s, "fp {} vs s {s}", g.fp);
        let check = residual_sum(&g, kx, ky, x, y, z);
        assert!((check - g.fp).abs() <= 1e-3 * s, "{check} vs {}", g.fp);
        g
    }

    /// z = sin(3a) cos(2b) + 1e-9 noise on 3 x 20 points, bilinear: the smoothing search needs the
    /// parameter p to be shrunk below the bracket start.
    #[test]
    fn a_nearly_noise_free_surface_is_smoothed_to_the_factor() {
        let (x, y, z) = data(3, 20, 0, 1e-9);
        assert_meets_factor(1, 1, &x, &y, &z, 1e-6);
    }

    /// x has 4 points, bilinear: its knot set fills up (nmax = 4 + 1 + 1 = 6) before the factor
    /// 1e-7 is reached, so further knots must go to the y axis.
    #[test]
    fn a_full_axis_hands_the_remaining_knots_to_the_other_axis() {
        let (x, y, z) = data(4, 4, 1, 0.05);
        let g = assert_meets_factor(1, 1, &x, &y, &z, 1e-7);
        assert_eq!(g.tx.len(), 6, "x knots are at their maximum");
    }

    /// Noisy 3 x 20 data with a tiny factor: the search for p runs out of iterations and says so.
    #[test]
    fn a_tiny_factor_on_noisy_data_reports_the_iteration_limit() {
        let (x, y, z) = data(3, 20, 2, 0.05);
        let e = smoothing_grid_spline(&x, &y, &z, 1, 1, 1e-7).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(e.to_string().contains("within 20 iterations"), "{e}");
    }
}
