//! The controller as a PC program: the line protocol on standard input and output.
use gekko_rs_embedded::{controller::Controller, handle};
use std::io::{BufRead, Write};

fn main() {
    let mut c = Box::new(Controller::new());
    let mut stdout = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let mut out = String::new();
        let line = line.expect("readable input");
        if line == "M" {
            // Controller size here; the firmware also reports its stack use and image.
            out = format!("{} 0 0\n", std::mem::size_of::<Controller>());
        } else {
            handle(&mut c, &line, &mut out, |f| (f(), 0)).expect("writing to a string");
        }
        stdout.write_all(out.as_bytes()).expect("writable output");
        stdout.flush().expect("writable output");
    }
}
