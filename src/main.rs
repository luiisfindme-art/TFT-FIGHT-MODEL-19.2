//! tft-fight-model FIGHTS.jsonl [--model FOLDER] [--batch N]
//! Build: cargo build --release, with LIBTORCH set, or --features download
//!
//! One fight a line in, one line out: win (home), draw, damage (above 0: dealt by home).
//!
//! {"stage": 4, "round": 2, "home": [UNIT, ..], "away": [UNIT, ..], "home_augments": [..], "away_augments": [..]}
//! UNIT: ["DA_Lux19", star, row, column, [items], marks]   row 0 back to 3 front, column 0 to 6, each side in its own view. Names: model/vocab.json
//! marks (optional, a sum): 1 clone, 2 and 4 Heartsteel favourites, 8 Dr. Mundo star, 32 Collab
//!
//! Optional, each with "home_" or "away_":
//!   level         number
//!   traits        [[trait, count, tier, quest (null, 0 open, 1 done), [[counter 1 to 9, number], ..]], ..]
//!   charms        [name, ..]
//!   lasting       {"stats": [[HealthMax, BasicAttackDamage, AttackDamage, AbilityPower, Armor, MagicResist, AttackSpeed, CritChance, CritDamage, Omnivamp, ManaMax, Mana, AttackRange,
//!                 IncomingDamageMultiplier] or null, .. by unit], "more": [[OutgoingDamageMultiplier, IncomingHealMultiplier, IncomingShieldMultiplier, ManaPerSecond, ManaPerAttack, Stack], ..],
//!                 "traits": [[trait, "Stack" to "Stack9", number], ..]}
//!   shop          five costs, 0 empty
//!   true_damage   1 win side, 2 loss side
//!   untold        any of "quests", "favourite", "star", "collab", "charms", "stack"
//! Optional for the fight: "encounter": name, "ghost": true, "row": 6 when everything above is given

use std::io::{BufRead, Write};
use std::path::PathBuf;

use tft_fight_model::Judge;

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let Some(file) = v.first().filter(|x| !x.starts_with("--")) else {
        eprintln!("tft-fight-model FIGHTS.jsonl [--model FOLDER] [--batch 256]");
        std::process::exit(2);
    };
    let folder = get("--model").map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model"), PathBuf::from);
    let batch: usize = get("--batch").map_or(256, |x| x.parse().expect("--batch NUMBER"));
    let judge = Judge::load(&folder, tch::Device::cuda_if_available()).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
    let lines = std::io::BufReader::new(std::fs::File::open(file).unwrap_or_else(|e| panic!("{file}: {e}"))).lines();
    let fights: Vec<serde_json::Value> = lines.map(|l| l.expect("a line")).filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(&l).expect("a fight as JSON")).collect();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for part in fights.chunks(batch.max(1)) {
        for a in judge.ask(part) {
            writeln!(out, "{}", serde_json::json!({"win": a.win, "draw": a.draw, "damage": a.damage})).unwrap();
        }
    }
}
