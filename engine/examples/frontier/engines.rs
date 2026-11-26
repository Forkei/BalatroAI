//! The hand-constructed engine library: the well-known high-score engines of
//! Balatro v1.0.1o written down as exact boards. Each entry is the complete
//! piece list (jokers + editions, slot order, cards with enhancement / edition /
//! seal, deck composition, hand levels, held planets, vouchers) and is scored
//! with the engine's own preview. Slot orders are brute-forced (every
//! permutation of the multiset), card plays are brute-forced (every subset).

use crate::common::*;
use balatro_engine::card::Edition;
use balatro_engine::frontier::{Board, JokerSpec};

pub struct Engine {
    pub id: &'static str,
    pub title: &'static str,
    /// What the user-facing description says carries it.
    pub mechanism: &'static str,
    pub board: Board,
}

fn std52() -> String {
    let mut v = Vec::new();
    for s in ["S", "H", "C", "D"] {
        for r in ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"] {
            v.push(format!("{s}_{r}"));
        }
    }
    v.join(",")
}

fn mk(
    name: &str,
    jokers: &str,
    played: &str,
    held: &str,
    deck: &str,
    levels: &str,
    planets: &str,
    misc: &str,
) -> Board {
    Board::parse(&format!("{name}|{jokers}|{played}|{held}|{deck}|{levels}|{planets}|{misc}"))
}

const MISC: &str = "obs=0,hl=4,dl=4,ante=1,idol=-,slots=0";
const MISC_LAST: &str = "obs=0,hl=1,dl=0,ante=1,idol=-,slots=0";

pub fn library(ws: &mut Ws) -> Vec<Engine> {
    let mut out = Vec::new();

    // ---- 1. Baron + Mime + steel red-seal Kings, Blueprint / Brainstorm copies
    {
        let kd = "H_K:m_steel:-:Red";
        let b = mk(
            "baron_mime",
            "j_baron+j_brainstorm+j_blueprint+j_mime",
            kd,
            &format!("7x{kd}"),
            &format!("44x{kd}"),
            "-",
            "-",
            MISC,
        );
        let b = fill_row(ws, &b, 5, ENGINE_FILL);
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E01",
            title: "Baron + Mime + steel red-seal Kings (Blueprint/Brainstorm copies)",
            mechanism: "held-in-hand: steel x1.5 and Baron x1.5 per held King per trigger; red seal and Mime retrigger the held card; copies of Baron / Mime multiply the exponent",
            board: b,
        });
    }
    // ---- 1b. same with Ring Master duplicates (several Barons)
    {
        let kd = "H_K:m_steel:-:Red";
        let b = mk(
            "baron_mime_showman",
            "j_baron+j_baron+j_mime+j_mime+j_ring_master",
            kd,
            &format!("7x{kd}"),
            &format!("44x{kd}"),
            "-",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E01b",
            title: "Baron x2 + Mime x2 via Ring Master duplicates, steel red-seal Kings",
            mechanism: "as E01 but copies are real duplicate jokers (Showman lets the shop offer duplicates)",
            board: b,
        });
    }
    // ---- 2. Triboulet + retriggers on glass/polychrome red-seal Kings (Flush Five)
    {
        let kd = "H_K:m_glass:e_polychrome:Red";
        let b = mk(
            "triboulet",
            "j_triboulet+j_blueprint+j_brainstorm+j_sock_and_buskin+j_hanging_chad",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &format!("44x{kd}"),
            "Flush Five=1",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E02",
            title: "Triboulet + Sock and Buskin + Hanging Chad + copies, glass/polychrome red-seal Kings",
            mechanism: "per scoring trigger of each King: Triboulet x2 (x3 with copies), glass x2, polychrome x1.5; red seal + Sock + Chad add triggers",
            board: b,
        });
    }
    // ---- 3. Photograph + Hanging Chad (+ copies)
    {
        let kd = "H_K:m_glass:e_polychrome:Red";
        let b = mk(
            "photograph_chad",
            "j_photograph+j_hanging_chad+j_blueprint+j_brainstorm+j_sock_and_buskin",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &format!("44x{kd}"),
            "Flush Five=1",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E03",
            title: "Photograph + Hanging Chad + Sock and Buskin + copies",
            mechanism: "Photograph x2 on the FIRST scoring face card, retriggered 2 extra times by Chad (+1 red seal, +1 Sock), copied by Blueprint/Brainstorm",
            board: b,
        });
    }
    // ---- 4. The Idol + retriggers
    {
        let kd = "D_Q:m_glass:e_polychrome:Red";
        let b = mk(
            "idol",
            "j_idol+j_blueprint+j_brainstorm+j_sock_and_buskin+j_hanging_chad",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &format!("44x{kd}"),
            "Flush Five=1",
            "-",
            "obs=0,hl=4,dl=4,ante=1,idol=D_Q,slots=0",
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E04",
            title: "The Idol + retriggers + copies on a deck of one card",
            mechanism: "The Idol x2 per scoring card matching the idol card, once per trigger; a deck of identical cards (Cryptid/DNA) matches all five",
            board: b,
        });
    }
    // ---- 5. Pure retrigger / glass / polychrome / holo stacking, last hand (Dusk) + Seltzer
    {
        let kd = "H_K:m_glass:e_polychrome:Red";
        let b = mk(
            "retrigger_stack",
            "j_dusk+j_selzer+j_hack+j_sock_and_buskin+j_hanging_chad",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &format!("44x{kd}"),
            "Flush Five=1",
            "-",
            MISC_LAST,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E05",
            title: "Retrigger stack (Dusk, Seltzer, Sock, Chad) on glass/polychrome Kings",
            mechanism: "no x-joker at all: 5 cards x (1 + red seal + Dusk + Seltzer + Sock + Chad on the first) triggers x (glass x2 x polychrome x1.5) each",
            board: b,
        });
    }
    // ---- 6. Perkeo-style Observatory: many negative planets
    for (&p, id) in [20u32, 100, 400].iter().zip(["E06a", "E06b", "E06c"]) {
        let b = mk(
            &format!("observatory_{p}"),
            "j_perkeo",
            "S_A",
            "7xS_2",
            &std52(),
            "-",
            &format!("High Card*{p}"),
            "obs=1,hl=4,dl=4,ante=1,idol=-,slots=0",
        );
        out.push(Engine {
            id,
            title: "Perkeo + Observatory with P matching held Planets",
            mechanism: "Observatory x1.5 mult per held Planet of the played hand type, P grows by Perkeo copies (+Blueprint/Brainstorm copies of Perkeo) every shop",
            board: b,
        });
    }
    // ---- 7. Bloodstone + Oops All 6s (certain luck)
    {
        let kd = "H_K:m_glass:e_polychrome:Red";
        let b = mk(
            "bloodstone_oops",
            "j_bloodstone+j_oops+j_blueprint+j_brainstorm+j_sock_and_buskin",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &format!("44x{kd}"),
            "Flush Five=1",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E07",
            title: "Bloodstone + Oops! All 6s (certain) on Hearts, retriggers, copies",
            mechanism: "Bloodstone x1.5 per scoring Heart per trigger, probability 1/2 doubled by Oops to certain; copies of Bloodstone add",
            board: b,
        });
    }
    // ---- 8. Scalers: Hologram / Campfire / Constellation / Obelisk / Vampire / Glass at N events
    {
        let kd = "H_K:m_gold:-:-";
        let b = mk(
            "scalers_x20",
            "j_hologram#x=26+j_campfire#x=16+j_constellation#x=26+j_caino#x=26+j_glass#x=26",
            &format!("5x{kd}"),
            &format!("3x{kd}"),
            &std52(),
            "Flush Five=1",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E08",
            title: "Five x-scalers (Hologram x26 = 100 cards created, Campfire x16 = 60 sells since the last boss (it resets at every boss, so x16 is the generous in-ante cap), Constellation x26 = 250 planets used, Canio x26 = 25 face cards destroyed, Glass Joker x26 = 33 glass broken)",
            mechanism: "linear scalers: five independent x26 factors multiply; value depends only on the number of events banked",
            board: b,
        });
    }
    // ---- 9. Steel Joker + steel deck
    {
        let kd = "H_K:m_steel:-:Red";
        let b = mk(
            "steel_joker",
            "j_steel_joker+j_baron+j_mime+j_brainstorm+j_blueprint",
            kd,
            &format!("7x{kd}"),
            &format!("44x{kd}"),
            "-",
            "-",
            MISC,
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E09",
            title: "Steel Joker (x1 + 0.2 per steel card in the deck) on the E01 deck",
            mechanism: "Steel Joker adds x(1+0.2*N) once; N = 52 steel cards = x11.4",
            board: b,
        });
    }
    // ---- 10. Joker Stencil + negative slots
    {
        let b = mk(
            "stencil",
            "j_stencil@negative",
            "S_A",
            "7xS_2",
            &std52(),
            "-",
            "-",
            "obs=0,hl=4,dl=4,ante=1,idol=-,slots=8",
        );
        out.push(Engine {
            id: "E10",
            title: "Joker Stencil alone with 8 slots",
            mechanism: "Stencil x(empty slots + 1)",
            board: b,
        });
    }
    // ---- 11. Plasma Deck on the Baron/Mime engine (score = ((chips+mult)/2)^2)
    {
        let kd = "H_K:m_steel:-:Red";
        let b = mk(
            "plasma_baron_mime",
            "j_baron+j_brainstorm+j_blueprint+j_mime+j_baron",
            kd,
            &format!("7x{kd}"),
            &format!("44x{kd}"),
            "-",
            "-",
            "obs=0,hl=4,dl=4,ante=1,idol=-,slots=0,deck=plasma",
        );
        let (b, _) = best_order(ws, &b);
        out.push(Engine {
            id: "E11",
            title: "E01 on the Plasma Deck",
            mechanism: "Plasma balances chips and mult before the final multiply: score ~ mult^2 / 4, i.e. log10 doubles",
            board: b,
        });
    }
    // ---- 12. Overflow: 2000 held matching Planets under Observatory (1.5^2000 > 1.8e308)
    {
        let b = mk(
            "observatory_overflow",
            "j_perkeo",
            "S_A",
            "7xS_2",
            &std52(),
            "-",
            "High Card*2000",
            "obs=1,hl=4,dl=4,ante=1,idol=-,slots=0",
        );
        out.push(Engine {
            id: "E12",
            title: "2000 Planets + Observatory: the sheer-count overflow board",
            mechanism: "1.5^2000 = 1e352: the double overflows, the game shows naneinf",
            board: b,
        });
    }
    out
}

/// Candidate list used when a hand-built core leaves slots open.
pub const ENGINE_FILL: &[&str] = &[
    "j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_steel_joker", "j_cavendish",
    "j_photograph", "j_triboulet", "j_hanging_chad", "j_hack", "j_dusk", "j_ring_master",
    "j_stencil", "j_ancient", "j_idol", "j_sock_and_buskin", "j_selzer", "j_joker",
];

pub fn _unused(_: Edition, _: JokerSpec) {}
