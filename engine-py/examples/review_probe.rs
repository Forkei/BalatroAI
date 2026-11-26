//! Reviewer probe (not part of ESP): plays ESP games exactly like esp_panel and logs, per
//! game and per blind-select, the board, money and hand levels, so strategy mistakes can be
//! measured with wins and losses side by side.
//! usage: review_probe --panel ESP --first 0 --n 300 --stake 1 --threads 3 --games g.csv --states s.csv

use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::expert_py::lane_decide;
use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_expert::{kind, Expert, Params, Rule};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| -> String {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or(d.to_string())
    };
    let panel = get("--panel", "ESP");
    let first: usize = get("--first", "0").parse().unwrap();
    let n: usize = get("--n", "100").parse().unwrap();
    let stake: u8 = get("--stake", "1").parse().unwrap();
    let threads: usize = get("--threads", "3").parse().unwrap();
    let seeds: Vec<String> = (first..first + n)
        .map(|i| match panel.as_str() {
            "SOLVE" => format!("SOLVE{i:04}"),
            "ESP" => format!("ESP{i:05}"),
            "ESH" => format!("ESH{i:05}"),
            p => format!("{p}{i:05}"),
        })
        .collect();
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.unlock_mode = UnlockMode::Random;
    cfg.stake = stake;
    cfg.auto_order = true;
    let next = AtomicUsize::new(0);
    let games: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let states: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut core = EnvCore::new(cfg.clone());
                let mut ex = Expert::new(Params::default());
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= seeds.len() {
                        break;
                    }
                    let seed = &seeds[i];
                    core.reset(seed);
                    ex.new_game();
                    let mut masks = core.masks();
                    let mut rules = vec![0u32; Rule::ALL.len()];
                    let mut lines: Vec<String> = Vec::new();
                    let mut last_ante_logged = (0, -1i32);
                    let mut reroll_spend = 0.0;
                    let mut pack_spend = 0.0;
                    let mut steps = 0;
                    let mut max_money: f64 = 0.0;
                    let mut final_hand_discards_left = 0u32;
                    let mut final_hand_nonclear_with_discards = 0u32;
                    while !core.done && steps < 4000 {
                        let g = &core.game;
                        max_money = max_money.max(g.dollars);
                        if g.state == State::BlindSelect && (g.ante, g.blind_on_deck as i32) != last_ante_logged {
                            last_ante_logged = (g.ante, g.blind_on_deck as i32);
                            let lv: Vec<String> = HAND_TYPES
                                .iter()
                                .map(|h| {
                                    let l = g.levels.get(*h);
                                    format!("{}:{}:{}", format!("{:?}", h), l.level, l.played)
                                })
                                .collect();
                            let jk: Vec<String> = g.jokers.iter().map(|j| j.kind.key().trim_start_matches("j_").to_string()).collect();
                            lines.push(format!(
                                "{seed},{},{},{},{:.0},{},{}",
                                g.ante,
                                g.blind_on_deck as i32,
                                g.jokers.len(),
                                g.dollars,
                                jk.join("|"),
                                lv.join("|")
                            ));
                        }
                        let o = lane_decide(&mut ex, &core, &masks, kind::ALL);
                        rules[o.rule as usize] += 1;
                        if g.state == State::Shop {
                            if matches!(o.rule, Rule::ShopReroll) {
                                reroll_spend += g.reroll_cost;
                            }
                        }
                        if g.state == State::SelectingHand && g.hands_left == 1 && g.discards_left > 0 {
                            if matches!(o.rule, Rule::PlayTactician | Rule::PlaySureClear | Rule::PlayBestPreview | Rule::PlayLastHandBest) {
                                final_hand_discards_left += g.discards_left;
                                final_hand_nonclear_with_discards += 1;
                            }
                        }
                        let _ = &mut pack_spend;
                        let a = match o.action {
                            Some(a) => a,
                            None => core.legal_actions_upto(1).into_iter().next().unwrap(),
                        };
                        if matches!(a, Action::MoveJoker(..)) {}
                        let (_, post) = core.step_masked(&a, Some(&masks)).unwrap();
                        masks = post;
                        steps += 1;
                    }
                    let g = &core.game;
                    let cnt = |r: Rule| rules[r as usize];
                    let row = format!(
                        "{seed},{},{},{},{},{},{},{},{},{},{},{:.0},{:.0},{},{}",
                        g.won as u8,
                        g.ante,
                        cnt(Rule::ShopBuyJoker),
                        cnt(Rule::ShopBuyJokerSwap),
                        cnt(Rule::ShopReroll),
                        cnt(Rule::ShopOpenPack),
                        cnt(Rule::PackPickPlanet) + cnt(Rule::ShopUsePlanet) + cnt(Rule::ShopBuyPlanet),
                        cnt(Rule::BlindSkipTag),
                        cnt(Rule::ShopBuyVoucher),
                        g.jokers.len(),
                        max_money,
                        reroll_spend,
                        final_hand_nonclear_with_discards,
                        final_hand_discards_left
                    );
                    games.lock().unwrap().push(row);
                    states.lock().unwrap().extend(lines);
                }
            });
        }
    });
    let gp = get("--games", "");
    let sp = get("--states", "");
    let mut g = games.into_inner().unwrap();
    g.sort();
    let mut s = states.into_inner().unwrap();
    s.sort();
    std::fs::write(&gp, format!("seed,won,ante,buy,swap,reroll,packs,planets,skips,vouchers,njokers,maxmoney,rerollspend,lasthand_plays_with_discards,discards_unused_there\n{}\n", g.join("\n"))).unwrap();
    std::fs::write(&sp, format!("seed,ante,blind_on_deck,njokers,dollars,jokers,levels\n{}\n", s.join("\n"))).unwrap();
}
