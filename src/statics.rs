use std::collections::HashMap;

use serde_json::Value as J;

pub const UNKNOWN: u16 = 1;
pub const STATS: usize = 7;
pub const ITEM_FLAGS: usize = 6;

pub struct Vocab {
    pub champions: HashMap<String, u16>,
    pub items: HashMap<String, u16>,
    pub traits: HashMap<String, u16>,
    pub augments: HashMap<String, u16>,
    pub charms: HashMap<String, u16>,
    pub encounters: HashMap<String, u16>,
}

impl Vocab {
    pub fn from_json(j: &J) -> Vocab {
        let of = |k: &str| {
            let mut m = HashMap::new();
            for (i, n) in j[k].as_array().into_iter().flatten().enumerate() {
                m.entry(n.as_str().unwrap_or("").to_owned()).or_insert(i as u16 + 2);
            }
            m
        };
        Vocab { champions: of("champions"), items: of("items"), traits: of("traits"), augments: of("augments"), charms: of("charms"), encounters: of("encounters") }
    }
}

pub struct Statics {
    pub n_champions: usize,
    pub n_items: usize,
    pub n_traits: usize,
    pub n_augments: usize,
    pub n_charms: usize,
    pub cost: Vec<u8>,
    pub traits: Vec<[u16; 3]>,
    pub stats: Vec<[f32; STATS]>,
    pub item_flags: Vec<[f32; ITEM_FLAGS]>,
    pub thresholds: Vec<Vec<i64>>,
    pub tiers: Vec<u8>,
    pub quest_tiers: Vec<(u16, u8)>,
    pub heroes: Vec<(u16, u16, [f32; STATS])>,
    pub emblem_trait: Vec<u16>,
    pub star_counts: Vec<(u16, [f32; 3])>,
}

fn list<T>(j: &J, one: impl Fn(&J) -> T) -> Vec<T> {
    j.as_array().into_iter().flatten().map(one).collect()
}

fn row<const N: usize>(j: &J) -> [f32; N] {
    std::array::from_fn(|k| j[k].as_f64().unwrap_or(0.0) as f32)
}

impl Statics {
    pub fn from_json(j: &J) -> Statics {
        let n = |x: &J| x.as_u64().unwrap_or(0);
        let size = |k: &str| n(&j["sizes"][k]) as usize;
        Statics {
            n_champions: size("champions"),
            n_items: size("items"),
            n_traits: size("traits"),
            n_augments: size("augments"),
            n_charms: size("charms"),
            cost: list(&j["cost"], |x| n(x) as u8),
            traits: list(&j["traits"], |x| std::array::from_fn(|k| n(&x[k]) as u16)),
            stats: list(&j["stats"], row),
            item_flags: list(&j["item_flags"], row),
            thresholds: list(&j["thresholds"], |x| list(x, |y| y.as_i64().unwrap_or(0))),
            tiers: list(&j["tiers"], |x| n(x) as u8),
            quest_tiers: list(&j["quest_tiers"], |x| (n(&x[0]) as u16, n(&x[1]) as u8)),
            heroes: list(&j["heroes"], |x| (n(&x[0]) as u16, n(&x[1]) as u16, row(&x[2]))),
            emblem_trait: list(&j["emblem_trait"], |x| n(x) as u16),
            star_counts: list(&j["star_counts"], |x| (n(&x[0]) as u16, std::array::from_fn(|k| x[k + 1].as_f64().unwrap_or(0.0) as f32))),
        }
    }

    pub fn champ_traits(&self, champ: u16) -> [u16; 3] {
        self.traits.get(champ as usize).copied().unwrap_or([0; 3])
    }

    pub fn emblem_of(&self, item: u16) -> Option<u16> {
        self.emblem_trait.get(item as usize).copied().filter(|&t| t != 0)
    }

    pub fn stats_of(&self, champ: u16, augments: &[u16]) -> [f32; STATS] {
        let own = || self.stats.get(champ as usize).copied().unwrap_or([0.0; STATS]);
        augments.iter().find_map(|&a| self.heroes.iter().find(|h| (h.0, h.1) == (a, champ)).map(|h| h.2)).unwrap_or_else(own)
    }

    pub fn star_extra(&self, t: u16, star: u8) -> i64 {
        self.star_counts.iter().filter(|x| x.0 == t).map(|(_, [k, pre, post])| ((k * (star as f32 + pre) + post + 0.5).floor() as i64).max(0)).sum()
    }

    pub fn level_told(&self, t: usize, level: usize, quest_told: bool) -> usize {
        let level = level - (!quest_told && self.quest_tiers.iter().any(|x| (x.0 as usize, x.1 as usize) == (t, level))) as usize;
        match self.tiers.get(t) {
            Some(&of) if of > 0 && level > 0 => (level - 1) % of as usize + 1,
            _ => level,
        }
    }
}
