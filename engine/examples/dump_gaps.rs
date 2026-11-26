//! Regenerate the known-gaps manifest:
//! cargo run --example dump_gaps > tests/fixtures/known_gaps_manifest.txt

use balatro_engine::content;
use balatro_engine::jokers::Joker;

fn main() {
    println!("# Known-gaps manifest — jokers with NO Rust implementation.");
    println!("# Regenerate: cargo run --example dump_gaps > tests/fixtures/known_gaps_manifest.txt");
    println!("# The known_gaps test fails when reality and this list diverge,");
    println!("# so every newly implemented joker requires a conscious update.");
    for j in content::JOKERS {
        if Joker::by_key(j.key).is_none() {
            println!("{}", j.key);
        }
    }
}
