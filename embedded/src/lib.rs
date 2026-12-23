//! A generated controller behind a line protocol, so that the same test program can drive it on
//! the PC and on an emulated or real board.
//!
//! Numbers are 32-bit floats written as 8 hex digits of their bits: exact, and cheap to read and
//! write on a small device. One request per line, one reply line each:
//!
//! | Request | Meaning | Reply |
//! |---|---|---|
//! | `R x… u…` | restart from states `x` and inputs `u` | `ok` |
//! | `P p…` | set the parameters | `ok` |
//! | `S sp… y…` | one control cycle with set points and measurements | result |
//! | `O sp…` | solve only: no measurement, model not advanced | result |
//! | `L` | the planned inputs, step by step | `u…` |
//! | `X` | the model's state | `x…` |
//!
//! A result is `u… status iterations objective step violation cost`, where `cost` is what the
//! caller's meter measured for the call (0 on the PC). Anything else gets `error`.
#![no_std]
#![deny(missing_docs)]

use core::fmt::Write;
use gekko_rs_micro::Output;

/// The generated controller.
#[allow(missing_docs, unused_imports)]
pub mod controller {
    include!(concat!(env!("OUT_DIR"), "/controller.rs"));
}

use controller::{Controller, NP, NU, NX, NY};

/// Longest request line, in bytes.
pub const LINE: usize = 2 + 9 * max(max(NX + NU, 2 * NY), NP);

const fn max(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

fn read<const M: usize>(words: &mut core::str::SplitAsciiWhitespace<'_>) -> Option<[f32; M]> {
    let mut v = [0.0; M];
    for x in &mut v {
        *x = f32::from_bits(u32::from_str_radix(words.next()?, 16).ok()?);
    }
    Some(v)
}

fn write(out: &mut impl Write, v: &[f32]) -> core::fmt::Result {
    v.iter()
        .try_for_each(|x| write!(out, "{:08x} ", x.to_bits()))
}

/// Answer one request. `meter` runs the solver call and returns its result with its cost.
pub fn handle(
    c: &mut Controller,
    line: &str,
    out: &mut impl Write,
    mut meter: impl FnMut(&mut dyn FnMut() -> Output<NU>) -> (Output<NU>, u32),
) -> core::fmt::Result {
    let mut words = line.split_ascii_whitespace();
    let w = &mut words;
    let result = match w.next() {
        Some("R") => {
            let (Some(x), Some(u)) = (read(w), read(w)) else {
                return writeln!(out, "error");
            };
            c.reset(x, u);
            return writeln!(out, "ok");
        }
        Some("P") => {
            let Some(p) = read(w) else {
                return writeln!(out, "error");
            };
            c.set_parameters(p);
            return writeln!(out, "ok");
        }
        Some("L") => {
            for u in c.plan() {
                write(out, u)?;
            }
            return writeln!(out);
        }
        Some("X") => {
            write(out, c.state())?;
            return writeln!(out);
        }
        Some("S") => {
            let (Some(sp), Some(y)) = (read(w), read(w)) else {
                return writeln!(out, "error");
            };
            c.set_point(sp);
            meter(&mut || c.step(&y))
        }
        Some("O") => {
            let Some(sp) = read(w) else {
                return writeln!(out, "error");
            };
            c.set_point(sp);
            meter(&mut || c.solve())
        }
        _ => return writeln!(out, "error"),
    };
    let (r, cost) = result;
    write(out, &r.u)?;
    write!(out, "{} {} ", r.status as u8, r.iterations)?;
    write(out, &[r.objective, r.step, r.violation])?;
    writeln!(out, "{cost}")
}
