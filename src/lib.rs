pub mod fight;
pub mod inputs;
pub mod model;
pub mod statics;

use std::path::{Path, PathBuf};

use tch::{nn, Device, Kind, Tensor};

/// The model's folder in this repository.
pub fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model")
}

pub struct Judge {
    _vs: nn::VarStore,
    model: model::FightModel,
    statics: statics::Statics,
    vocab: statics::Vocab,
    dev: Device,
}

#[derive(Clone, Copy, Debug)]
pub struct Answer {
    pub win: f64,
    pub draw: f64,
    pub damage: f64,
}

impl Judge {
    pub fn load(folder: &Path, dev: Device) -> Result<Judge, Box<dyn std::error::Error>> {
        let read = |f: &str| -> Result<serde_json::Value, Box<dyn std::error::Error>> { Ok(serde_json::from_str(&std::fs::read_to_string(folder.join(f)).map_err(|e| format!("{f}: {e}"))?)?) };
        let mut vs = nn::VarStore::new(dev);
        let model = model::FightModel::new(&vs.root(), &model::Config::from_json(&read("model.json")?["config"]));
        vs.load(folder.join("weights.safetensors"))?;
        vs.freeze();
        Ok(Judge { _vs: vs, model, statics: statics::Statics::from_json(&read("statics.json")?), vocab: statics::Vocab::from_json(&read("vocab.json")?), dev })
    }

    pub fn ask(&self, fights: &[serde_json::Value]) -> Vec<Answer> {
        let mut b = inputs::Batch::default();
        for f in fights {
            b.push(&fight::Fight::from_json(f, &self.vocab), &self.statics);
        }
        if fights.is_empty() {
            return Vec::new();
        }
        let both = tch::no_grad(|| {
            let (win, damage) = self.model.forward(&b, self.dev);
            Tensor::cat(&[win.softmax(-1, Kind::Float), damage.softmax(-1, Kind::Float)], 1).to_device(Device::Cpu)
        });
        let said = Vec::<Vec<f32>>::try_from(&both).expect("the answers");
        said.iter()
            .map(|x| Answer { win: (x[0] / (x[0] + x[1]).max(1e-9)) as f64, draw: x[2] as f64, damage: x[3..].iter().enumerate().map(|(k, p)| (k as f64 - fight::DMAX as f64) * *p as f64).sum() })
            .collect()
    }
}
