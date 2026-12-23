//! The box-constrained quadratic subproblem against enumeration of the active sets.

use gekko_rs_micro::small::{box_qp, Lu};

/// Deterministic pseudo-random numbers in `[-1, 1)` (xorshift).
struct Random(u32);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

#[test]
fn box_qp_satisfies_the_optimality_conditions() {
    let mut r = Random(2_463_534_242);
    for _ in 0..5000 {
        let g: [[f32; 3]; 3] = core::array::from_fn(|_| core::array::from_fn(|_| r.next()));
        let h: [[f32; 3]; 3] = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                (0..3).map(|k| g[k][i] * g[k][j]).sum::<f32>() + if i == j { 0.05 } else { 0.0 }
            })
        });
        let q: [f32; 3] = core::array::from_fn(|_| r.next());
        let lo: [f32; 3] = core::array::from_fn(|_| -(r.next() + 1.0));
        let hi: [f32; 3] = core::array::from_fn(|_| r.next() + 1.0);
        let s = box_qp(&h, &q, &lo, &hi).expect("positive definite");
        for i in 0..3 {
            let grad = q[i] + (0..3).map(|j| h[i][j] * s.x[j]).sum::<f32>();
            assert!(s.x[i] >= lo[i] && s.x[i] <= hi[i]);
            // Convex problem: these conditions are sufficient.
            if s.free[i] {
                assert!(grad.abs() < 2e-5, "{grad}");
            } else {
                assert!((s.x[i] == lo[i] && grad > 0.0) || (s.x[i] == hi[i] && grad < 0.0));
            }
        }
    }
}

#[test]
fn box_qp_refuses_an_indefinite_matrix() {
    let h = [[1.0, 0.0], [0.0, -1.0]];
    assert!(box_qp(&h, &[0.1, 0.1], &[-1.0; 2], &[1.0; 2]).is_none());
}

#[test]
fn lu_needs_pivoting_and_detects_singularity() {
    let a = [[0.0, 2.0, 1.0], [1.0, 0.0, 0.0], [3.0, 1.0, 4.0]];
    let mut b = [7.0, 1.0, 17.0]; // x = (1, 2, 3)
    Lu::new(a).expect("regular").solve(&mut b);
    for (x, want) in b.iter().zip([1.0, 2.0, 3.0]) {
        assert!((x - want).abs() < 1e-6);
    }
    assert!(Lu::new([[1.0, 2.0], [2.0, 4.0]]).is_none());
}
