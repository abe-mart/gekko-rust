//! Property tests for the GEKKO expression parser (ADR-0013 items 2 and 4, short form).
//!
//! * The lexer/parser never panic on arbitrary input (a cheap stand-in for `cargo fuzz`,
//!   which needs a nightly toolchain and runs outside CI; see `fuzz/`).
//! * Pretty-print round trip: `parse(print(parse(s))) == print(parse(s))`.

use gekko_rs_gekko::parser::{parse_equation, parse_expression};
use proptest::prelude::*;

fn token() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("x".to_string()),
        Just("v1".to_string()),
        Just("2".to_string()),
        Just("1e-06".to_string()),
        Just("0.5".to_string()),
        Just("+".to_string()),
        Just("-".to_string()),
        Just("*".to_string()),
        Just("/".to_string()),
        Just("^".to_string()),
        Just("(".to_string()),
        Just(")".to_string()),
        Just("=".to_string()),
        Just("<=".to_string()),
        Just("exp(".to_string()),
        Just("sigmd(".to_string()),
        Just("$x".to_string()),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 4000, ..ProptestConfig::default() })]

    #[test]
    fn never_panics_on_arbitrary_text(s in "\\PC{0,64}") {
        let _ = parse_equation(&s);
        let _ = parse_expression(&s);
    }

    #[test]
    fn never_panics_on_token_soup(toks in proptest::collection::vec(token(), 0..40)) {
        let s = toks.concat();
        let _ = parse_equation(&s);
        if let Ok((ast, root)) = parse_expression(&s) {
            let once = ast.print(root);
            let (ast2, root2) = parse_expression(&once).expect("printed form must re-parse");
            prop_assert_eq!(ast2.print(root2), once);
        }
    }
}
