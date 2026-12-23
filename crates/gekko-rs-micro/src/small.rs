//! Dense linear algebra on fixed-size arrays, and the box-constrained quadratic subproblem.

// Matrix code reads best with explicit indices.
#![allow(clippy::needless_range_loop)]

use libm::fabsf;

/// LU factors of an `N × N` matrix with partial pivoting (Golub & Van Loan, §3.4).
pub struct Lu<const N: usize> {
    a: [[f32; N]; N],
    perm: [usize; N],
}

impl<const N: usize> Lu<N> {
    /// Factorize; `None` for a singular or non-finite matrix.
    pub fn new(mut a: [[f32; N]; N]) -> Option<Self> {
        let mut perm = [0; N];
        for k in 0..N {
            let mut p = k;
            for i in k + 1..N {
                if fabsf(a[i][k]) > fabsf(a[p][k]) {
                    p = i;
                }
            }
            perm[k] = p;
            a.swap(k, p);
            let pivot = a[k][k];
            if pivot == 0.0 || !pivot.is_finite() {
                return None;
            }
            let row = a[k];
            for r in a.iter_mut().skip(k + 1) {
                let l = r[k] / pivot;
                r[k] = l;
                for j in k + 1..N {
                    r[j] -= l * row[j];
                }
            }
        }
        Some(Self { a, perm })
    }

    /// Solve `A x = b` in place.
    pub fn solve(&self, b: &mut [f32; N]) {
        // Rows were swapped whole, multipliers included, so all swaps come first.
        for k in 0..N {
            b.swap(k, self.perm[k]);
        }
        for i in 1..N {
            for j in 0..i {
                b[i] -= self.a[i][j] * b[j];
            }
        }
        for i in (0..N).rev() {
            for j in i + 1..N {
                b[i] -= self.a[i][j] * b[j];
            }
            b[i] /= self.a[i][i];
        }
    }
}

/// Solution of [`box_qp`].
pub struct BoxQp<const N: usize> {
    /// Minimizer.
    pub x: [f32; N],
    /// Components not held at a bound.
    pub free: [bool; N],
    /// Factors of `H` with the rows and columns of held components replaced by the identity.
    pub lu: Lu<N>,
}

fn factor_free<const N: usize>(h: &[[f32; N]; N], free: &[bool; N]) -> Option<Lu<N>> {
    let mut m = *h;
    for i in 0..N {
        for j in 0..N {
            if !(free[i] && free[j]) {
                m[i][j] = if i == j { 1.0 } else { 0.0 };
            }
        }
    }
    if !positive_definite(m) {
        return None;
    }
    Lu::new(m)
}

/// Whether all pivots of a symmetric matrix are positive.
fn positive_definite<const N: usize>(mut m: [[f32; N]; N]) -> bool {
    for k in 0..N {
        if m[k][k].is_nan() || m[k][k] <= 0.0 {
            return false;
        }
        for i in k + 1..N {
            let l = m[i][k] / m[k][k];
            for j in k + 1..N {
                m[i][j] -= l * m[k][j];
            }
        }
    }
    true
}

/// Minimize `½ xᵀHx + gᵀx` subject to `lo ≤ x ≤ hi`, with `lo ≤ 0 ≤ hi` and `H` positive definite,
/// by the projected Newton method (Bertsekas 1982, *SIAM J. Control Optim.* 20:221; as used for
/// control-limited DDP by Tassa, Mansard & Todorov, ICRA 2014). `None` if `H` is not positive
/// definite on the free components or the iteration limit is reached.
pub fn box_qp<const N: usize>(
    h: &[[f32; N]; N],
    g: &[f32; N],
    lo: &[f32; N],
    hi: &[f32; N],
) -> Option<BoxQp<N>> {
    let mut x = [0.0f32; N];
    let mut held: Option<[bool; N]> = None;
    for _ in 0..10 + 4 * N {
        let mut grad = *g;
        for i in 0..N {
            for j in 0..N {
                grad[i] += h[i][j] * x[j];
            }
        }
        let mut free = [true; N];
        for i in 0..N {
            free[i] = !((x[i] <= lo[i] && grad[i] > 0.0) || (x[i] >= hi[i] && grad[i] < 0.0));
        }
        let lu = factor_free(h, &free)?;
        // The last step was an unclipped Newton step on this same set: `x` is the minimizer.
        if held == Some(free) {
            return Some(BoxQp { x, free, lu });
        }
        let mut d = [0.0; N];
        for i in 0..N {
            if free[i] {
                d[i] = -grad[i];
            }
        }
        lu.solve(&mut d);
        let slope: f32 = (0..N).map(|i| grad[i] * d[i]).sum();
        if slope.is_nan() || slope > 0.0 {
            return None; // overflow, or lost to rounding
        }
        let mut t = 1.0f32;
        let mut clipped = false;
        loop {
            let mut trial = x;
            let mut inside = true;
            for i in 0..N {
                let v = x[i] + t * d[i];
                trial[i] = v.clamp(lo[i], hi[i]);
                inside &= trial[i] == v;
            }
            // Decrease of the quadratic from x to the trial point, computed from the step so that
            // it does not cancel.
            let mut dq = 0.0;
            for i in 0..N {
                let si = trial[i] - x[i];
                let mut hs = 0.0;
                for j in 0..N {
                    hs += h[i][j] * (trial[j] - x[j]);
                }
                dq += si * (grad[i] + 0.5 * hs);
            }
            if dq <= 0.0 || t < 1e-4 || (inside && t == 1.0) {
                x = trial;
                clipped |= !inside || t < 1.0;
                break;
            }
            t *= 0.5;
        }
        held = if clipped { None } else { Some(free) };
    }
    None
}
