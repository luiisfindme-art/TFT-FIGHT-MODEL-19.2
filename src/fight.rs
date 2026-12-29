use serde_json::Value as J;

use crate::statics::{Vocab, UNKNOWN};

pub const MAX_UNITS: usize = 28;
pub const MAX_AUGMENTS: usize = 6;
pub const MAX_CHARMS: usize = 10;
pub const MAX_TRAITS: usize = 20;
pub const MAX_KEPT: usize = 32;
pub const SHOWN: usize = 14;
pub const PANEL: usize = SHOWN + 6;
pub const DMAX: i32 = 30;
pub const LOG: f32 = 5000.0;
const BASE_DAMAGE: [f64; 9] = [0.0, 0.0, 2.0, 6.0, 7.0, 10.0, 12.0, 17.0, 150.0];

pub mod mark {
    pub const CLONE: u8 = 1;
    pub const BIAS: u8 = 2;
    pub const BIAS_2: u8 = 4;
    pub const STAR: u8 = 8;
    pub const MOVED: u8 = 16;
    pub const COLLAB: u8 = 32;
    pub const BARE: u8 = 64;
    pub const TOLD: u8 = CLONE | BIAS | BIAS_2 | STAR | COLLAB;
}

pub const UNTOLD: [&str; 6] = ["quests", "favourite", "star", "collab", "charms", "stack"];
pub const HIDDEN: u8 = 10;

#[derive(Clone, Default)]
pub struct Unit {
    pub champ: u16,
    pub star: u8,
    pub row: u8,
    pub col: u8,
    pub items: [u16; 3],
    pub marks: u8,
    pub panel: [u16; PANEL],
}

#[derive(Clone, Default)]
pub struct Side {
    pub units: Vec<Unit>,
    pub augments: [u16; MAX_AUGMENTS],
    pub charms: [u16; MAX_CHARMS],
    pub level: u8,
    pub true_damage: u8,
    pub shop: Option<[u8; 5]>,
    pub untold: u8,
    pub panels: bool,
    pub more: bool,
    pub traits: Option<Vec<(u16, u8, u8, u8)>>,
    pub kept: Vec<(u16, u8, f32)>,
}

pub struct Fight {
    pub stage: u8,
    pub round: u8,
    pub pvp: bool,
    pub ghost: bool,
    pub base: u8,
    pub encounter: u16,
    pub sides: [Side; 2],
}

fn short(s: &str) -> &str {
    s.rsplit('.').next().unwrap_or(s)
}

fn id(of: &std::collections::HashMap<String, u16>, name: &str) -> u16 {
    if name.is_empty() { 0 } else { of.get(short(name)).copied().unwrap_or(UNKNOWN) }
}

fn strings(j: &J) -> Vec<&str> {
    j.as_array().into_iter().flatten().filter_map(|x| x.as_str()).filter(|s| !s.is_empty()).map(short).collect()
}

fn units(j: &J, v: &Vocab) -> Vec<Unit> {
    let one = |u: &J| {
        let (rest, mut items): (Vec<&str>, Vec<&str>) = strings(&u[4]).into_iter().partition(|x| x.ends_with("Booster"));
        items.extend(rest);
        let at = |k: usize, most: i64| u[k].as_i64().unwrap_or(0).clamp(0, most) as u8;
        Unit {
            champ: id(&v.champions, u[0].as_str().unwrap_or("")).max(1),
            star: u[1].as_u64().unwrap_or(1).clamp(1, 4) as u8,
            row: at(2, 7),
            col: at(3, 6),
            items: std::array::from_fn(|k| items.get(k).map_or(0, |x| id(&v.items, x))),
            marks: u[5].as_u64().unwrap_or(0) as u8 & mark::TOLD,
            panel: [0; PANEL],
        }
    };
    j.as_array().into_iter().flatten().map(one).collect()
}

impl Fight {
    pub fn from_json(j: &J, v: &Vocab) -> Fight {
        let n = |k: &str| j[k].as_u64().unwrap_or(0).min(255) as u8;
        let stage = n("stage");
        Fight {
            stage,
            round: n("round"),
            pvp: j["pvp"].as_bool().unwrap_or(true),
            ghost: j["ghost"] == true,
            base: BASE_DAMAGE[(stage as usize).min(BASE_DAMAGE.len() - 1)] as u8,
            encounter: id(&v.encounters, j["encounter"].as_str().unwrap_or("")),
            sides: ["home", "away"].map(|s| side(j, s, v)),
        }
    }
}

fn side(j: &J, name: &str, v: &Vocab) -> Side {
    let of = |k: &str| &j[format!("{name}_{k}")];
    let mut s = Side { units: units(&j[name], v), ..Default::default() };
    let ids = |names: Vec<&str>, m: &std::collections::HashMap<String, u16>| names.into_iter().map(|x| id(m, x)).collect::<Vec<_>>();
    ids(strings(of("augments")), &v.augments).into_iter().take(MAX_AUGMENTS).enumerate().for_each(|(k, x)| s.augments[k] = x);
    ids(strings(of("charms")), &v.charms).into_iter().take(MAX_CHARMS).enumerate().for_each(|(k, x)| s.charms[k] = x);
    let lasting = of("lasting");
    if let Some(p) = lasting["stats"].as_array().filter(|p| p.len() == s.units.len()) {
        let more = if lasting["more"].is_array() { &lasting["more"] } else { of("more") };
        (s.panels, s.more) = (true, more.is_array());
        for (i, u) in s.units.iter_mut().enumerate() {
            let on = lasting["hexes"][i].as_array().map(|h| (h[0].as_u64(), h[1].as_u64()));
            u.marks |= if p[i].is_null() { mark::BARE } else if on.is_some_and(|h| h != (Some(u.row as u64), Some(u.col as u64))) { mark::MOVED } else { 0 };
            if p[i].is_array() {
                u.panel = std::array::from_fn(|k| {
                    let x = if k < SHOWN { &p[i][k] } else { &more[i][k - SHOWN] };
                    ((x.as_f64().unwrap_or(0.0) as f32).max(0.0).ln_1p() * LOG).round().min(65535.0) as u16
                });
            }
        }
    }
    s.units.truncate(MAX_UNITS);
    s.level = of("level").as_u64().unwrap_or(0) as u8;
    s.true_damage = of("true_damage").as_u64().unwrap_or(0) as u8;
    s.shop = of("shop").as_array().map(|a| std::array::from_fn(|i| a.get(i).and_then(J::as_f64).unwrap_or(0.0) as u8));
    let (names, whole, old) = (strings(of("untold")), of("traits").is_array(), j["row"].as_u64().unwrap_or(0) < 4);
    for (k, what) in UNTOLD.iter().enumerate() {
        let missing = match *what {
            "charms" => !of("charms").is_array(),
            "stack" => !s.more,
            "quests" | "star" => !whole,
            _ => !whole || old,
        };
        s.untold |= ((missing || names.contains(what)) as u8) << k;
    }
    let mut kept = |t: &str, which: u8, x: f32| {
        let t = id(&v.traits, t);
        if t > UNKNOWN && which > 0 && s.panels && s.kept.len() < MAX_KEPT {
            s.kept.push((t, which, x));
        }
    };
    if let Some(told) = of("traits").as_array() {
        if !lasting["traits"].is_array() {
            for t in told {
                for x in t[4].as_array().into_iter().flatten() {
                    kept(t[0].as_str().unwrap_or(""), x[0].as_u64().unwrap_or(0) as u8, x[1].as_f64().unwrap_or(0.0) as f32);
                }
            }
        }
        let mut l: Vec<(&str, u8, u8, u8)> = told
            .iter()
            .filter(|t| t[1] != 0 || t[2] != 0)
            .map(|t| (short(t[0].as_str().unwrap_or("")), t[1].as_u64().unwrap_or(0).min(255) as u8, t[2].as_f64().unwrap_or(0.0) as u8, t[3].as_u64().map_or(0, |q| 1 + (q != 0) as u8)))
            .collect();
        l.sort_by(|a, b| (b.2 > 0).cmp(&(a.2 > 0)).then(b.1.cmp(&a.1)).then(a.0.cmp(b.0)));
        l.truncate(MAX_TRAITS);
        s.traits = Some(l.into_iter().map(|t| (id(&v.traits, t.0), t.1, t.2, t.3)).collect());
    }
    for t in lasting["traits"].as_array().into_iter().flatten() {
        let which = if t[1] == "hidden" { HIDDEN } else { t[1].as_str().and_then(|n| n.strip_prefix("Stack")).map_or(0, |n| if n.is_empty() { 1 } else { n.parse().unwrap_or(0) }) };
        kept(t[0].as_str().unwrap_or(""), which, t[2].as_f64().unwrap_or(0.0) as f32);
    }
    s
}
