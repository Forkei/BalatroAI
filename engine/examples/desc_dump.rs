//! Print the non-zero descriptor columns of items (audit dump).
//!   desc_dump                 -> every joker, compact
//!   desc_dump j_baron j_egg   -> chosen jokers
//!   desc_dump --others        -> consumables, vouchers, boosters, enhancements, blinds, tags
use balatro_engine::content;
use balatro_engine::descriptors::*;

fn show(t: &DescTable, name_of: &dyn Fn(&str) -> String, hide: &[&str]) {
    for k in &t.keys {
        let nz: Vec<String> = t
            .nonzero(k)
            .iter()
            .filter(|(c, _)| !hide.iter().any(|h| c.starts_with(h)))
            .map(|(c, v)| if *v == 1.0 { c.to_string() } else { format!("{c}={v:.2}") })
            .collect();
        println!("{k} ({}) {}", name_of(k), nz.join(" "));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s == "--csv").unwrap_or(false) {
        // desc_dump --csv <dir>: write the audit dumps (docs/descriptors/).
        let dir = std::path::PathBuf::from(args.get(1).expect("--csv <dir>"));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, body) in audit_files() {
            std::fs::write(dir.join(name), body).unwrap();
        }
        return;
    }
    if args.first().map(|s| s == "--others").unwrap_or(false) {
        let n = |k: &str| -> String {
            content::TAROTS
                .iter()
                .chain(content::PLANETS)
                .chain(content::SPECTRALS)
                .chain(content::VOUCHERS)
                .chain(content::ENHANCEMENTS)
                .find(|c| c.key == k)
                .map(|c| c.name.to_string())
                .or_else(|| content::BLINDS.iter().find(|b| b.key == k).map(|b| b.name.to_string()))
                .or_else(|| content::TAGS.iter().find(|b| b.key == k).map(|b| b.name.to_string()))
                .unwrap_or_default()
        };
        let which = args.get(1).map(|s| s.as_str()).unwrap_or("all");
        let t0 = std::time::Instant::now();
        if which == "all" || which == "consumable" {
            println!("--- consumables (dim {})", consumable_table().dim());
            show(consumable_table(), &n, &["cs_cost", "cp_hand_", "cs_tarot", "cs_planet", "cs_spectral", "c_usable"]);
        }
        if which == "all" || which == "voucher" {
            println!("--- vouchers (dim {})", voucher_table().dim());
            show(voucher_table(), &n, &["v_family_", "v_cost", "v_redeemed"]);
        }
        if which == "all" || which == "booster" {
            println!("--- boosters (dim {})", booster_table().dim());
            show(booster_table(), &n, &["pk_opened"]);
        }
        if which == "all" || which == "enhancement" {
            println!("--- enhancements (dim {})", enhancement_table().dim());
            show(enhancement_table(), &n, &[]);
        }
        if which == "all" || which == "blind" {
            println!("--- blinds (dim {})", blind_table().dim());
            show(blind_table(), &n, &[]);
        }
        if which == "all" || which == "tag" {
            println!("--- tags (dim {})", tag_table().dim());
            show(tag_table(), &n, &[]);
        }
        eprintln!("built in {:?}", t0.elapsed());
        return;
    }
    let t = joker_table();
    println!("dim {}", t.dim());
    let keys: Vec<&str> = if args.is_empty() {
        content::JOKERS.iter().map(|j| j.key).collect()
    } else {
        args.iter().map(|s| s.as_str()).collect()
    };
    for k in keys {
        let name = content::JOKERS.iter().find(|j| j.key == k).map(|j| j.name).unwrap_or("?");
        let nz: Vec<String> = t
            .nonzero(k)
            .iter()
            .filter(|(c, _)| !c.starts_with("h_fires_") && !c.starts_with("proto_"))
            .map(|(c, v)| if *v == 1.0 { c.to_string() } else { format!("{c}={v:.2}") })
            .collect();
        let hf: Vec<&str> = t
            .nonzero(k)
            .iter()
            .filter(|(c, _)| c.starts_with("h_fires_"))
            .map(|(c, _)| c.trim_start_matches("h_fires_"))
            .collect();
        let hs = if hf.len() == 12 { "ALL12".to_string() } else { hf.join("/") };
        println!("{k} ({name}) hands[{hs}] {}", nz.join(" "));
    }
}
