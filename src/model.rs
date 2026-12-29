use serde_json::Value as J;
use tch::nn::{self, Module};
use tch::{Device, Kind, Tensor};

use crate::fight::{DMAX, MAX_UNITS};
use crate::inputs::{Batch, AUGMENTS, CHARMS, FIGHT_F, HEXES, MAX_COST, MAX_STAR, TRAITS, TRAIT_F, UNITS, UNIT_F};

#[derive(Clone, Debug)]
pub struct Config {
    pub d: i64,
    pub heads: i64,
    pub layers: i64,
    pub ff: i64,
    pub n_champions: i64,
    pub n_items: i64,
    pub n_traits: i64,
    pub n_augments: i64,
    pub n_charms: i64,
    pub n_encounters: i64,
    pub win_temperature: f64,
}

impl Config {
    pub fn from_json(j: &J) -> Config {
        let i = |k: &str| j[k].as_i64().unwrap_or_else(|| panic!("model.json: config.{k}"));
        Config {
            d: i("d"),
            heads: i("heads"),
            layers: i("layers"),
            ff: i("ff"),
            n_champions: i("n_champions"),
            n_items: i("n_items"),
            n_traits: i("n_traits"),
            n_augments: i("n_augments"),
            n_charms: i("n_charms"),
            n_encounters: i("n_encounters"),
            win_temperature: j["win_temperature"].as_f64().unwrap_or(1.0),
        }
    }
}

const RELATIONS: i64 = 2 * 15 * 13 * 2;

fn relation(hex: &Tensor, side: &Tensor) -> Tensor {
    let (row, col) = (hex.divide_scalar_mode(7, "floor"), hex.remainder(7));
    let gap = |x: &Tensor| x.unsqueeze(1) - x.unsqueeze(2);
    let same = side.unsqueeze(1).eq_tensor(&side.unsqueeze(2)).to_kind(Kind::Int64);
    ((row.remainder(2).unsqueeze(2) * 15 + gap(&row) + 7) * 13 + gap(&col) + 6) * 2 + same
}

fn emb(p: nn::Path, n: i64, d: i64) -> nn::Embedding {
    nn::embedding(p, n, d, Default::default())
}

fn lin(p: nn::Path, i: i64, o: i64) -> nn::Linear {
    nn::linear(p, i, o, Default::default())
}

fn norm(p: nn::Path, d: i64) -> nn::LayerNorm {
    nn::layer_norm(p, vec![d], Default::default())
}

struct Block {
    ln1: nn::LayerNorm,
    qkv: nn::Linear,
    proj: nn::Linear,
    ln2: nn::LayerNorm,
    ff1: nn::Linear,
    ff2: nn::Linear,
    near: nn::Embedding,
    heads: i64,
}

impl Block {
    fn new(p: nn::Path, c: &Config) -> Block {
        let d = c.d;
        Block {
            ln1: norm(&p / "ln1", d),
            qkv: lin(&p / "qkv", d, 3 * d),
            proj: lin(&p / "proj", d, d),
            ln2: norm(&p / "ln2", d),
            ff1: lin(&p / "ff1", d, c.ff),
            ff2: lin(&p / "ff2", c.ff, d),
            near: emb(&p / "near", RELATIONS, c.heads),
            heads: c.heads,
        }
    }

    fn forward(&self, x: &Tensor, empty: &Tensor, near: &Tensor) -> Tensor {
        let (b, t, d) = x.size3().unwrap();
        let qkv = self.qkv.forward(&self.ln1.forward(x)).view([b, t, 3, self.heads, d / self.heads]).permute([2, 0, 3, 1, 4]);
        let mask = near.masked_fill(empty, f64::NEG_INFINITY);
        let o = Tensor::scaled_dot_product_attention(&qkv.get(0), &qkv.get(1), &qkv.get(2), Some(&mask), 0.0, false, None, false).transpose(1, 2).contiguous().view([b, t, d]);
        let x = x + self.proj.forward(&o);
        &x + self.ff2.forward(&self.ff1.forward(&self.ln2.forward(&x)).gelu("none"))
    }
}

pub struct FightModel {
    cfg: Config,
    champ: nn::Embedding,
    item: nn::Embedding,
    unit_trait: nn::Embedding,
    star: nn::Embedding,
    cost: nn::Embedding,
    hex: nn::Embedding,
    side: nn::Embedding,
    kind: nn::Embedding,
    unit_num: nn::Linear,
    traits: nn::Embedding,
    trait_num: nn::Linear,
    augment: nn::Embedding,
    charm: nn::Embedding,
    fight: nn::Linear,
    encounter: nn::Embedding,
    blocks: Vec<Block>,
    ln_f: nn::LayerNorm,
    mlp: nn::Linear,
    head_win: nn::Linear,
    head_damage: nn::Linear,
}

fn there(ids: &Tensor) -> Tensor {
    ids.ne(0).to_kind(Kind::Float).unsqueeze(-1)
}

impl FightModel {
    pub fn new(p: &nn::Path, c: &Config) -> FightModel {
        let d = c.d;
        FightModel {
            cfg: c.clone(),
            champ: emb(p / "champ", c.n_champions, d),
            item: emb(p / "item", c.n_items, d),
            unit_trait: emb(p / "unit_trait", c.n_traits, d),
            star: emb(p / "star", MAX_STAR as i64 + 1, d),
            cost: emb(p / "cost", MAX_COST as i64, d),
            hex: emb(p / "hex", HEXES as i64, d),
            side: emb(p / "side", 2, d),
            kind: emb(p / "kind", 5, d),
            unit_num: lin(p / "unit_num", UNIT_F as i64, d),
            traits: emb(p / "trait", c.n_traits, d),
            trait_num: lin(p / "trait_num", TRAIT_F as i64, d),
            augment: emb(p / "augment", c.n_augments, d),
            charm: emb(p / "charm", c.n_charms, d),
            fight: lin(p / "global", FIGHT_F as i64, d),
            encounter: emb(p / "encounter", c.n_encounters, d),
            blocks: (0..c.layers).map(|i| Block::new(p / format!("block{i}"), c)).collect(),
            ln_f: norm(p / "ln_f", d),
            mlp: lin(p / "mlp", 3 * d, d),
            head_win: lin(p / "head_win", d, 3),
            head_damage: lin(p / "head_dmg", d, 2 * DMAX as i64 + 1),
        }
    }

    pub fn forward(&self, b: &Batch, dev: Device) -> (Tensor, Tensor) {
        let n = b.n as i64;
        let int = |v: &[i64], shape: &[i64]| Tensor::from_slice(v).view(shape).to_device(dev);
        let num = |v: &[f32], shape: &[i64]| Tensor::from_slice(v).view(shape).to_device(dev);
        let (u, t, a, c, m) = (UNITS as i64, TRAITS as i64, AUGMENTS as i64, CHARMS as i64, MAX_UNITS as i64);
        let side = |places: i64| Tensor::from_slice(&(0..places).map(|k| k / (places / 2)).collect::<Vec<i64>>()).to_device(dev);
        let kind = |k: i64| self.kind.ws.narrow(0, k, 1);
        let summed = |e: &nn::Embedding, ids: &Tensor| (e.forward(ids) * there(ids)).sum_dim_intlist([2i64].as_slice(), false, Kind::Float);
        let (hex, items, unit_traits) = (int(&b.hex, &[n, u]), int(&b.items, &[n, u, 3]), int(&b.unit_traits, &[n, u, 3]));
        let units = self.champ.forward(&int(&b.champ, &[n, u]))
            + self.star.forward(&int(&b.star, &[n, u]))
            + self.cost.forward(&int(&b.cost, &[n, u]))
            + self.hex.forward(&hex)
            + self.side.forward(&side(u))
            + summed(&self.item, &items)
            + summed(&self.unit_trait, &unit_traits)
            + self.unit_num.forward(&num(&b.unit_num, &[n, u, UNIT_F as i64]))
            + kind(1);
        let traits = self.traits.forward(&int(&b.traits, &[n, t])) + self.side.forward(&side(t)) + self.trait_num.forward(&num(&b.trait_num, &[n, t, TRAIT_F as i64])) + kind(2);
        let (augments, charms) = (int(&b.augments, &[n, a]), int(&b.charms, &[n, c]));
        let encounter = int(&b.encounter, &[n]);
        let fight = self.fight.forward(&num(&b.fight, &[n, FIGHT_F as i64])) + self.encounter.forward(&encounter.clamp_max(self.cfg.n_encounters - 1)) * there(&encounter) + kind(0);
        let mut h = Tensor::cat(
            &[fight.unsqueeze(1), units, traits, self.augment.forward(&augments) + self.side.forward(&side(a)) + kind(3), self.charm.forward(&charms) + self.side.forward(&side(c)) + kind(4)],
            1,
        );
        let unit_valid = num(&b.unit_valid, &[n, u]);
        let valid = Tensor::cat(&[Tensor::ones([n, 1], (Kind::Float, dev)), unit_valid.shallow_clone(), num(&b.trait_valid, &[n, t]), there(&augments).squeeze_dim(-1), there(&charms).squeeze_dim(-1)], 1);
        let empty = valid.eq(0.0).view([n, 1, 1, -1]);
        let rel = relation(&hex, &side(u).unsqueeze(0).expand([n, u], false));
        let others = t + a + c;
        for b in &self.blocks {
            let near = b.near.forward(&rel).permute([0, 3, 1, 2]).pad([1, others, 1, others], "constant", 0.0);
            h = b.forward(&h, &empty, &near);
        }
        let h = self.ln_f.forward(&h);
        let mean = |s: i64| {
            let on = unit_valid.narrow(1, s * m, m).unsqueeze(-1);
            (h.narrow(1, 1 + s * m, m) * &on).sum_dim_intlist([1i64].as_slice(), false, Kind::Float) / on.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1.0)
        };
        let f = self.mlp.forward(&Tensor::cat(&[h.select(1, 0), mean(0), mean(1)], 1)).gelu("none");
        (self.head_win.forward(&f) / self.cfg.win_temperature, self.head_damage.forward(&f))
    }
}
