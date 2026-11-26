//! Probe (not part of ESP): replays ESP games and, at the first hand decision of every round played
//! under a boss with `--boss bl_needle`, re-runs the engine tactician with several world counts and
//! scopes, printing what it prefers. Used to see why a single-hand boss round is played out with
//! discards left.
//! usage: needle_probe --panel ESP --first 0 --n 100 --stake 1 --boss bl_needle

use balatro_engine::game::State;
use balatro_engine::tactics::{Choice, Scope, Tactician, TacticianKind, TacticsConfig};
use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::expert_py::lane_decide;
use balatro_expert::{kind, Expert, Params};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| -> String {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or(d.to_string())
    };
    let panel = get("--panel", "ESP");
    let first: usize = get("--first", "0").parse().unwrap();
    let n: usize = get("--n", "20").parse().unwrap();
    let stake: u8 = get("--stake", "1").parse().unwrap();
    let boss = get("--boss", "bl_needle");
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.unlock_mode = UnlockMode::Random;
    cfg.stake = stake;
    cfg.auto_order = true;
    let mut core = EnvCore::new(cfg);
    let mut ex = Expert::new(Params::default());
    for i in first..first + n {
        let seed = match panel.as_str() {
            "SOLVE" => format!("SOLVE{i:04}"),
            "ESH" => format!("ESH{i:05}"),
            _ => format!("ESP{i:05}"),
        };
        core.reset(&seed);
        ex.new_game();
        let mut masks = core.masks();
        let mut steps = 0;
        while !core.done && steps < 4000 {
            let g = &core.game;
            if g.state == State::SelectingHand
                && g.blind.as_ref().map(|b| b.boss.as_ref().map(|x| x.key == boss).unwrap_or(false)).unwrap_or(false)
                && g.hands_played_this_round == 0 && g.discards_left > 0
            {
                let req = g.blind.as_ref().unwrap().chips;
                let mut line = format!("{seed} ante{} req={req:.0} hands={} disc={} $={:.0}", g.ante, g.hands_left, g.discards_left, g.dollars);
                for k in [8usize, 32, 128] {
                    for (nm, scope) in [("hand", Scope::Hand), ("plays", Scope::Plays)] {
                        let mut c = TacticsConfig::default();
                        c.kind = TacticianKind::Rollout;
                        c.k_worlds = k;
                        let mut t = Tactician::new(c);
                        match t.decide(g, 12345, scope) {
                            Some(d) => {
                                let kind = match d.choice {
                                    Choice::Play(_) => "P",
                                    Choice::Discard(_) => "D",
                                };
                                line.push_str(&format!(" | k{k} {nm}: {kind} v={:.3}", d.value));
                            }
                            None => line.push_str(&format!(" | k{k} {nm}: none")),
                        }
                    }
                }
                println!("{line}");
            }
            let o = lane_decide(&mut ex, &core, &masks, kind::ALL);
            let a = match o.action {
                Some(a) => a,
                None => core.legal_actions_upto(1).into_iter().next().unwrap(),
            };
            if matches!(a, Action::MoveJoker(..)) {}
            let (_, post) = core.step_masked(&a, Some(&masks)).unwrap();
            masks = post;
            steps += 1;
        }
    }
}
