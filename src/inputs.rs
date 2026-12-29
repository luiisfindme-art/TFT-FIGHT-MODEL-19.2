use crate::fight::{mark, Fight, Side, HIDDEN, LOG, MAX_AUGMENTS, MAX_CHARMS, MAX_TRAITS, MAX_UNITS, PANEL, SHOWN, UNTOLD};
use crate::statics::{Statics, ITEM_FLAGS, STATS};

pub const UNITS: usize = 2 * MAX_UNITS;
pub const TRAITS: usize = 2 * MAX_TRAITS;
pub const AUGMENTS: usize = 2 * MAX_AUGMENTS;
pub const CHARMS: usize = 2 * MAX_CHARMS;
const MARKS: usize = 6;
pub const UNIT_F: usize = STATS + 2 + 5 + PANEL + 3 + MARKS;
const KEPT_F: usize = 9;
pub const TRAIT_F: usize = 4 + 2 + KEPT_F + 1;
const SIDE_F: usize = 5 + 1 + 6 + 2 + 1 + 5;
pub const FIGHT_F: usize = 4 + 2 * SIDE_F;
pub const HEXES: usize = 56;
pub const MAX_STAR: usize = 4;
pub const MAX_COST: usize = 7;
const PANEL_BY: [f32; PANEL] = [2000.0, 100.0, 2.0, 2.0, 100.0, 100.0, 1.5, 1.0, 2.0, 1.0, 100.0, 100.0, 5.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 100.0];

#[derive(Default)]
pub struct Batch {
    pub n: usize,
    pub champ: Vec<i64>,
    pub star: Vec<i64>,
    pub cost: Vec<i64>,
    pub hex: Vec<i64>,
    pub items: Vec<i64>,
    pub unit_traits: Vec<i64>,
    pub unit_num: Vec<f32>,
    pub unit_valid: Vec<f32>,
    pub traits: Vec<i64>,
    pub trait_num: Vec<f32>,
    pub trait_valid: Vec<f32>,
    pub augments: Vec<i64>,
    pub charms: Vec<i64>,
    pub fight: Vec<f32>,
    pub encounter: Vec<i64>,
}

fn trait_counts(side: &Side, st: &Statics) -> Vec<(i64, usize)> {
    let mut best: Vec<(u16, u16, i64)> = Vec::new();
    for u in &side.units {
        for t in st.champ_traits(u.champ).into_iter().chain(u.items.iter().filter(|&&i| i != 0).filter_map(|&i| st.emblem_of(i))).filter(|&t| t >= 2) {
            let n = 1 + st.star_extra(t, u.star);
            match best.iter_mut().find(|x| (x.0, x.1) == (u.champ, t)) {
                Some(x) => x.2 = x.2.max(n),
                None => best.push((u.champ, t, n)),
            }
        }
    }
    let mut counts: Vec<(i64, usize)> = Vec::new();
    for (_, t, n) in best {
        match counts.iter_mut().find(|x| x.1 == t as usize) {
            Some(x) => x.0 += n,
            None => counts.push((n, t as usize)),
        }
    }
    counts
}

impl Batch {
    pub fn push(&mut self, f: &Fight, st: &Statics) {
        self.n += 1;
        self.encounter.push(f.encounter as i64);
        self.fight.extend([f.stage as f32 / 7.0, f.round as f32 / 7.0, f.pvp as u8 as f32, f.base as f32 / 20.0]);
        for (s, side) in f.sides.iter().enumerate() {
            let of_side = self.units(side, st, s, f.ghost && s == 1);
            self.fight.extend(of_side);
        }
        for side in &f.sides {
            self.traits_of(side, st);
        }
        for side in &f.sides {
            self.augments.extend(side.augments.iter().map(|&a| (a as usize).min(st.n_augments - 1) as i64));
        }
        for side in &f.sides {
            let told = knows(side, "charms");
            self.charms.extend(side.charms.iter().map(|&c| if told { (c as usize).min(st.n_charms - 1) as i64 } else { 0 }));
        }
    }

    fn units(&mut self, side: &Side, st: &Statics, s: usize, ghost: bool) -> [f32; SIDE_F] {
        let more = side.panels && side.more;
        let stack = more && knows(side, "stack");
        let (mut power, mut items, mut bought) = (0f32, 0usize, 0usize);
        for u in &side.units {
            let c = u.champ as usize;
            let cost = st.cost.get(c).copied().unwrap_or(0) as usize;
            let (row, col) = (u.row.min(7) as usize, u.col.min(6) as usize);
            self.champ.push(c.min(st.n_champions - 1) as i64);
            self.star.push((u.star as usize).min(MAX_STAR) as i64);
            self.cost.push(cost.min(MAX_COST - 1) as i64);
            self.hex.push(if s == 0 { row * 7 + col } else { (7 - row) * 7 + (6 - col) }.min(HEXES - 1) as i64);
            let mut held = 0;
            let mut kinds = [0f32; ITEM_FLAGS];
            for &it in &u.items {
                self.items.push((it as usize).min(st.n_items - 1) as i64);
                if it != 0 {
                    held += 1;
                    if let Some(fl) = st.item_flags.get(it as usize) {
                        (0..ITEM_FLAGS).for_each(|k| kinds[k] += fl[k]);
                    }
                }
            }
            items += held;
            self.unit_traits.extend(st.champ_traits(u.champ).map(|t| (t as usize).min(st.n_traits - 1) as i64));
            let stats = st.stats_of(u.champ, &side.augments);
            self.unit_num.push((stats[0] * 1000.0).ln_1p() / PANEL_BY[0].ln_1p());
            self.unit_num.extend_from_slice(&stats[1..]);
            self.unit_num.push(u.star as f32 / 3.0);
            self.unit_num.push(held as f32 / 3.0);
            self.unit_num.extend(kinds[..5].iter().map(|k| k / 3.0));
            let told = side.panels && u.marks & mark::BARE == 0;
            let (more, stack) = (told && more, told && stack);
            self.unit_num.extend((0..PANEL).map(|k| {
                if told && (more || k < SHOWN) && (stack || k < PANEL - 1) { (u.panel[k] as f32 / LOG).exp_m1().max(0.0).ln_1p() / PANEL_BY[k].ln_1p() } else { 0.0 }
            }));
            self.unit_num.extend([told as u8 as f32, more as u8 as f32, stack as u8 as f32]);
            let may = [(mark::CLONE, true), (mark::BIAS | mark::BIAS_2, knows(side, "favourite")), (mark::STAR, knows(side, "star")), (mark::MOVED, told), (mark::COLLAB, knows(side, "collab"))];
            let marks = u.marks & may.iter().filter(|x| x.1).map(|x| x.0).sum::<u8>();
            self.unit_num.extend((0..MARKS).map(|k| (marks >> k & 1) as f32));
            self.unit_valid.push(1.0);
            if u.marks & mark::CLONE == 0 {
                bought += 1;
                power += cost as f32 * 3f32.powi(u.star.max(1) as i32 - 1);
            }
        }
        let none = MAX_UNITS - side.units.len();
        for v in [&mut self.champ, &mut self.star, &mut self.cost, &mut self.hex] {
            v.resize(v.len() + none, 0);
        }
        for v in [&mut self.items, &mut self.unit_traits] {
            v.resize(v.len() + none * 3, 0);
        }
        self.unit_num.resize(self.unit_num.len() + none * UNIT_F, 0.0);
        self.unit_valid.resize(self.unit_valid.len() + none, 0.0);
        let mut g = [0f32; SIDE_F];
        g[0] = bought as f32 / 10.0;
        g[1] = power / 60.0;
        g[2] = items as f32 / 10.0;
        g[3] = side.augments.iter().filter(|&&a| a != 0).count() as f32 / 3.0;
        g[4] = side.charms.iter().filter(|&&c| c != 0 && knows(side, "charms")).count() as f32 / 4.0;
        g[5] = side.level as f32 / 10.0;
        if let Some(shop) = side.shop {
            g[6] = 1.0;
            (0..5).for_each(|k| g[7 + k] = shop[k] as f32 / 5.0);
        }
        (g[12], g[13], g[14]) = ((side.true_damage == 1) as u8 as f32, (side.true_damage == 2) as u8 as f32, ghost as u8 as f32);
        ["quests", "favourite", "star", "collab", "charms"].iter().enumerate().for_each(|(k, x)| g[15 + k] = knows(side, x) as u8 as f32);
        g
    }

    fn traits_of(&mut self, side: &Side, st: &Statics) {
        let of = |t: usize| st.thresholds.get(t).map_or(&[][..], |v| v.as_slice());
        let quests = knows(side, "quests");
        let mut counts: Vec<(i64, usize, usize, u8)> = match &side.traits {
            Some(told) => told.iter().map(|&(t, n, level, quest)| (n as i64, t as usize, level as usize, quest)).collect(),
            None => trait_counts(side, st).into_iter().map(|(n, t)| (n, t, of(t).iter().filter(|&&x| n >= x).count(), 0)).collect(),
        };
        counts.iter_mut().for_each(|c| c.2 = st.level_told(c.1, c.2, quests));
        counts.sort_by(|a, b| (b.2 > 0).cmp(&(a.2 > 0)).then(b.0.cmp(&a.0)).then(a.1.cmp(&b.1)));
        for k in 0..MAX_TRAITS {
            let Some(&(n, t, level, quest)) = counts.get(k) else {
                self.traits.push(0);
                self.trait_num.extend([0.0; TRAIT_F]);
                self.trait_valid.push(0.0);
                continue;
            };
            let quest = if quests { quest } else { 0 };
            let tiers = st.tiers.get(t).copied().unwrap_or(0).max(of(t).len() as u8);
            let next = of(t).iter().find(|&&x| x > n).map_or(0.0, |&x| (x - n) as f32 / 5.0);
            self.traits.push(t.min(st.n_traits - 1) as i64);
            self.trait_num.extend([n as f32 / 10.0, if tiers == 0 { 0.0 } else { level as f32 / tiers as f32 }, (level > 0) as u8 as f32, next, (quest > 0) as u8 as f32, (quest == 2) as u8 as f32]);
            let told = side.panels && !side.kept.iter().any(|x| x.0 as usize == t && x.1 == HIDDEN);
            let mut kept = [0f32; KEPT_F];
            for (_, which, v) in side.kept.iter().filter(|x| told && x.0 as usize == t) {
                kept[(*which as usize - 1).min(KEPT_F - 1)] = v.max(0.0).ln_1p() / 5.0;
            }
            self.trait_num.extend(kept);
            self.trait_num.push(told as u8 as f32);
            self.trait_valid.push(1.0);
        }
    }
}

fn knows(side: &Side, what: &str) -> bool {
    UNTOLD.iter().position(|x| *x == what).is_some_and(|k| side.untold >> k & 1 == 0)
}
