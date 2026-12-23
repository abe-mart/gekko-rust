//! Single-precision elementary functions for generated model code.
//!
//! `core` has no `exp`, `pow`, … so they come from the pure-Rust `libm` port of musl, except the
//! trigonometric functions: `libm` computes those in double precision, which a Cortex-M4 has to
//! emulate (the cart-pole example then needs 2.6 times as many instructions).

pub use libm::{
    acosf as acos, asinf as asin, atanf as atan, coshf as cosh, erfcf as erfc, erff as erf,
    expf as exp, log10f as log10, logf as log, powf, sinhf as sinh, sqrtf as sqrt, tanhf as tanh,
};

/// `x^n` by repeated squaring.
#[inline]
pub fn powi(x: f32, n: i32) -> f32 {
    let mut base = if n < 0 { 1.0 / x } else { x };
    let mut e = n.unsigned_abs();
    let mut r = 1.0;
    while e > 0 {
        if e & 1 == 1 {
            r *= base;
        }
        base *= base;
        e >>= 1;
    }
    r
}

/// Logistic function `1 / (1 + e^-x)`, stable for large `|x|`.
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + exp(-x))
    } else {
        let e = exp(x);
        e / (1.0 + e)
    }
}

/// Octant pair index (mod 4) and remainder in `[-π/4, π/4]`: Cody & Waite reduction with π/2 in
/// three parts. Beyond `|x| ≈ 8000` the remainder loses accuracy.
fn reduce(x: f32) -> (i32, f32) {
    let q = libm::floorf(x * core::f32::consts::FRAC_2_PI + 0.5);
    let r = ((x - q * 1.570_312_5) - q * 4.837_513e-4) - q * 7.549_79e-8;
    (q as i32 & 3, r)
}

/// `sin r` and `cos r` on `[-π/4, π/4]`: the minimax polynomials of Cephes `sinf`/`cosf`
/// (S. L. Moshier, *Methods and Programs for Mathematical Functions*, 1989).
fn sin_cos_small(r: f32) -> (f32, f32) {
    let z = r * r;
    let s = ((-1.951_529_6e-4 * z + 8.332_161e-3) * z - 1.666_665_5e-1) * z * r + r;
    let c = ((2.443_315_7e-5 * z - 1.388_731_6e-3) * z + 4.166_664_6e-2) * z * z - 0.5 * z + 1.0;
    (s, c)
}

/// Sine, accurate to about `1e-7` for `|x| < 8000`.
pub fn sin(x: f32) -> f32 {
    let (q, r) = reduce(x);
    let (s, c) = sin_cos_small(r);
    match q {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    }
}

/// Cosine, as [`sin`].
pub fn cos(x: f32) -> f32 {
    let (q, r) = reduce(x);
    let (s, c) = sin_cos_small(r);
    match q {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    }
}

/// Tangent.
pub fn tan(x: f32) -> f32 {
    let (q, r) = reduce(x);
    let (s, c) = sin_cos_small(r);
    if q & 1 == 0 {
        s / c
    } else {
        -c / s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigonometry_matches_double_precision() {
        for i in -200_000..=200_000 {
            let x = i as f32 * 0.0371;
            let (s, c) = (libm::sin(x.into()), libm::cos(x.into()));
            let tol = 1.5e-7;
            assert!((f64::from(sin(x)) - s).abs() < tol, "sin({x})");
            assert!((f64::from(cos(x)) - c).abs() < tol, "cos({x})");
            if c.abs() > 1e-2 {
                let t = s / c;
                // tan amplifies the errors of sin and cos by 1 + tan².
                assert!(
                    (f64::from(tan(x)) - t).abs() < 3e-7 * (1.0 + t * t),
                    "tan({x})"
                );
            }
        }
    }

    #[test]
    fn integer_powers_and_sigmoid() {
        assert_eq!(powi(3.0, 4), 81.0);
        assert_eq!(powi(2.0, -3), 0.125);
        assert_eq!(powi(-2.0, 3), -8.0);
        assert_eq!(powi(5.0, 0), 1.0);
        for x in [-90.0f32, -3.0, 0.0, 2.5, 90.0] {
            let want = 1.0 / (1.0 + libm::exp(f64::from(-x)));
            assert!((f64::from(sigmoid(x)) - want).abs() < 1e-7);
        }
    }
}
