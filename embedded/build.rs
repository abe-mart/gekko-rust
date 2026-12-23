//! Puts the controller chosen by `GEKKO_CONTROLLER` (default: the TCLab) and the linker script
//! where the build finds them.
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let source = std::env::var("GEKKO_CONTROLLER")
        .unwrap_or_else(|_| format!("{}/controllers/tclab.rs", env!("CARGO_MANIFEST_DIR")));
    std::fs::copy(&source, out.join("controller.rs"))
        .unwrap_or_else(|e| panic!("cannot read the controller {source}: {e}"));
    std::fs::copy("memory.x", out.join("memory.x")).unwrap();
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rerun-if-env-changed=GEKKO_CONTROLLER");
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-changed=memory.x");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("none") {
        println!("cargo:rustc-link-arg=-Tlink.x");
    }
}
