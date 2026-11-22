//! Pure-Rust standalone example (ADR-0014, Phase 1 milestone).
//!
//! Builds the spec's acceptance model `x^2 + y = 7` directly with `gekko-rs-core`: no GEKKO,
//! no expression strings, no Python. Run with:
//!
//! ```text
//! cargo run -p gekko-rs-core --example acceptance
//! ```

use gekko_rs_core::builder::origin;
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ModelBuilder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 2.0, None, None);
    let y = b.variable("y", 3.0, None, None);

    // x^2 + y = 7
    let (xe, ye) = (b.var(x), b.var(y));
    let two = b.num(2.0);
    let x2 = b.pow(xe, two);
    let lhs = b.add(x2, ye);
    let seven = b.num(7.0);
    b.equal(lhs, seven, origin("x^2 + y = 7", None));

    // minimize (x - 3)^2 + (y - 2)^2
    let three = b.num(3.0);
    let dx = b.sub(xe, three);
    let dx2 = b.pow(dx, two);
    let dy = b.sub(ye, two);
    let dy2 = b.pow(dy, two);
    let f = b.add(dx2, dy2);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let compiled = CompiledModel::new(b.finish())?;
    let x0 = compiled.model().initial_point().expect("scalar model");

    let residuals = compiled.evaluate_constraints(&x0, &[])?;
    let objective = compiled.evaluate_objective(&x0, &[])?;
    println!("residuals at (2, 3): {residuals:?}");
    println!("objective at (2, 3): {objective}");
    assert!(residuals[0].abs() < 1e-10);
    assert_eq!(objective, 2.0);
    Ok(())
}
