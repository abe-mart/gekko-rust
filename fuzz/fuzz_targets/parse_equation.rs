#![no_main]
//! The parser must return Ok or Err for any input, never panic, and printed forms must re-parse.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = gekko_rs_gekko::parser::parse_equation(s);
        if let Ok((ast, root)) = gekko_rs_gekko::parser::parse_expression(s) {
            let printed = ast.print(root);
            assert!(gekko_rs_gekko::parser::parse_expression(&printed).is_ok());
        }
    }
});
