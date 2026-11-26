//! How sensitive is the deep-ante requirement to the C library's `pow` / `log10`?
//!
//! The oracle fixture was produced on Windows (UCRT libm); training runs on Linux (glibc). The
//! formula `floor(a * (b + (k*c)^d)^c)` uses `pow` with a NON-integer exponent d (the integer-exponent
//! `^c` is binary exponentiation in LuaJIT and in `lua_pow`, so it is libm-independent), and then
//! truncates the result to two significant digits. This test nudges every libm-dependent
//! intermediate by up to a few ulp and shows the final requirement does not move, i.e. a different
//! libm cannot change a requirement unless an intermediate lands within an ulp of a truncation boundary.

use balatro_engine::game::{get_blind_amount, lua_mod, lua_pow};

fn nudge(x: f64, ulps: i64) -> f64 {
    f64::from_bits((x.to_bits() as i64 + ulps) as u64)
}

fn amount_with_ulp_error(ante: i32, scaling: u8, pow_err: i64, log_err: i64) -> f64 {
    let top = match scaling {
        2 => 100000.0,
        3 => 200000.0,
        _ => 50000.0,
    };
    let (k, b, c) = (0.75_f64, 1.6_f64, (ante - 8) as f64);
    let d = 1.0 + 0.2 * c;
    let t1 = nudge(lua_pow(k * c, d), pow_err); // libm pow (non-integer d)
    let amount = (top * lua_pow(b + t1, c)).floor();
    let lg = nudge(amount.log10(), log_err); // libm log10
    let granularity = lua_pow(10.0, (lg - 1.0).floor());
    amount - lua_mod(amount, granularity)
}

#[test]
fn requirement_is_insensitive_to_libm_ulp_differences() {
    let mut cases = 0usize;
    let mut moved: Vec<String> = Vec::new();
    for scaling in 1..=3u8 {
        for ante in 9..=38 {
            let truth = get_blind_amount(ante, scaling);
            // sanity: zero error reproduces the engine
            assert_eq!(amount_with_ulp_error(ante, scaling, 0, 0).to_bits(), truth.to_bits());
            for pow_err in [-4i64, -2, -1, 0, 1, 2, 4] {
                for log_err in [-2i64, -1, 0, 1, 2] {
                    cases += 1;
                    let v = amount_with_ulp_error(ante, scaling, pow_err, log_err);
                    if v.to_bits() != truth.to_bits() {
                        moved.push(format!("scaling {scaling} ante {ante} pow {pow_err:+} ulp log10 {log_err:+} ulp: {truth:e} -> {v:e}"));
                    }
                }
            }
        }
    }
    eprintln!("{cases} perturbed evaluations, {} moved the requirement", moved.len());
    for m in moved.iter().take(10) {
        eprintln!("  {m}");
    }
    assert!(moved.is_empty(), "{} perturbed requirements differ, first: {}", moved.len(), moved[0]);
}
