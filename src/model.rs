use std::collections::{BTreeSet, HashMap};

use crate::knowledge::QaPair;
use crate::tokenizer::tokenize;

pub const CONFIDENCE_THRESHOLD: f32 = 0.5;
pub const FALLBACK_ANSWER: &str = "Sorry, I don't know the answer to that question yet.";

const HIDDEN: usize = 64;
const LR: f32 = 0.7;
const MOMENTUM: f32 = 0.9;
const MAX_EPOCHS: usize = 1000;
const LOSS_TOLERANCE: f32 = 0.001;
const SEED: u64 = 42;

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.state >> 33) as u32 as f32) / ((u32::MAX >> 1) as f32)
    }

    fn uniform(&mut self, r: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * r
    }
}

#[derive(Debug)]
pub struct QaModel {
    pub(crate) vocab: Vec<String>,
    pub(crate) vocab_index: HashMap<String, usize>,
    pub(crate) answers: Vec<String>,
    pub(crate) w1: Vec<f32>,
    pub(crate) b1: Vec<f32>,
    pub(crate) w2: Vec<f32>,
    pub(crate) b2: Vec<f32>,
    pub(crate) train_loss: f32,
    pub(crate) train_accuracy: f32,
}

impl QaModel {
    pub fn train(pairs: &[QaPair]) -> QaModel {
        let mut vocab_set = BTreeSet::new();
        for pair in pairs {
            for token in tokenize(&pair.question) {
                vocab_set.insert(token);
            }
        }
        let vocab: Vec<String> = vocab_set.into_iter().collect();
        let vocab_index: HashMap<String, usize> = vocab
            .iter()
            .enumerate()
            .map(|(i, token)| (token.clone(), i))
            .collect();

        let mut answers: Vec<String> = Vec::new();
        let mut answer_index: HashMap<String, usize> = HashMap::new();
        let mut targets = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let class = *answer_index.entry(pair.answer.clone()).or_insert_with(|| {
                answers.push(pair.answer.clone());
                answers.len() - 1
            });
            targets.push(class);
        }

        let v = vocab.len();
        let k = answers.len();
        let h = HIDDEN;

        let mut model = QaModel {
            vocab,
            vocab_index,
            answers,
            w1: Vec::new(),
            b1: vec![0.0; h],
            w2: Vec::new(),
            b2: vec![0.0; k],
            train_loss: f32::INFINITY,
            train_accuracy: 0.0,
        };

        let mut rng = Rng::new(SEED);
        let r1 = (6.0 / (v + h) as f32).sqrt();
        let r2 = (6.0 / (h + k) as f32).sqrt();
        model.w1 = (0..h * v).map(|_| rng.uniform(r1)).collect();
        model.w2 = (0..k * h).map(|_| rng.uniform(r2)).collect();

        if pairs.is_empty() || v == 0 || k == 0 {
            return model;
        }

        let inputs: Vec<Vec<usize>> = pairs
            .iter()
            .map(|pair| model.sparse_features(&pair.question))
            .collect();

        let mut vw1 = vec![0.0; model.w1.len()];
        let mut vb1 = vec![0.0; model.b1.len()];
        let mut vw2 = vec![0.0; model.w2.len()];
        let mut vb2 = vec![0.0; model.b2.len()];

        let mut gw1 = vec![0.0; model.w1.len()];
        let mut gb1 = vec![0.0; model.b1.len()];
        let mut gw2 = vec![0.0; model.w2.len()];
        let mut gb2 = vec![0.0; model.b2.len()];

        let mut z1 = vec![0.0; h];
        let mut hidden = vec![0.0; h];
        let mut active_hidden: Vec<usize> = Vec::with_capacity(h);
        let mut probs = vec![0.0; k];
        let mut dh = vec![0.0; h];

        let n = pairs.len() as f32;

        for _ in 0..MAX_EPOCHS {
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2.fill(0.0);
            let mut total_loss = 0.0f32;

            for (active, &target) in inputs.iter().zip(&targets) {
                model.forward_probs(
                    active,
                    &mut z1,
                    &mut hidden,
                    &mut active_hidden,
                    &mut probs,
                );
                total_loss += -(probs[target].max(1e-9)).ln();

                dh.fill(0.0);
                for class in 0..k {
                    let d = probs[class] - if class == target { 1.0 } else { 0.0 };
                    gb2[class] += d;
                    let row = class * h;
                    for &unit in &active_hidden {
                        let weight = model.w2[row + unit];
                        gw2[row + unit] += d * hidden[unit];
                        dh[unit] += d * weight;
                    }
                }

                for &unit in &active_hidden {
                    let d = dh[unit];
                    gb1[unit] += d;
                    let row = unit * v;
                    for &feature in active {
                        gw1[row + feature] += d;
                    }
                }
            }

            for ((weight, velocity), grad) in
                model.w1.iter_mut().zip(&mut vw1).zip(gw1.iter())
            {
                *velocity = MOMENTUM * *velocity + *grad / n;
                *weight -= LR * *velocity;
            }
            for ((bias, velocity), grad) in
                model.b1.iter_mut().zip(&mut vb1).zip(gb1.iter())
            {
                *velocity = MOMENTUM * *velocity + *grad / n;
                *bias -= LR * *velocity;
            }
            for ((weight, velocity), grad) in
                model.w2.iter_mut().zip(&mut vw2).zip(gw2.iter())
            {
                *velocity = MOMENTUM * *velocity + *grad / n;
                *weight -= LR * *velocity;
            }
            for ((bias, velocity), grad) in
                model.b2.iter_mut().zip(&mut vb2).zip(gb2.iter())
            {
                *velocity = MOMENTUM * *velocity + *grad / n;
                *bias -= LR * *velocity;
            }

            model.train_loss = total_loss / n;
            if model.train_loss < LOSS_TOLERANCE {
                break;
            }
        }

        let mut correct = 0;
        for (active, &target) in inputs.iter().zip(&targets) {
            model.forward_probs(
                active,
                &mut z1,
                &mut hidden,
                &mut active_hidden,
                &mut probs,
            );
            if argmax(&probs) == target {
                correct += 1;
            }
        }
        model.train_accuracy = correct as f32 / n;

        model
    }

    pub fn predict(&self, text: &str) -> &str {
        match self.predict_proba(text) {
            Some((answer, prob)) if prob >= CONFIDENCE_THRESHOLD => answer,
            _ => FALLBACK_ANSWER,
        }
    }

    pub fn predict_proba(&self, text: &str) -> Option<(&str, f32)> {
        if self.answers.is_empty() {
            return None;
        }
        let active = self.sparse_features(text);
        if active.is_empty() {
            return None;
        }
        let h = self.b1.len();
        let mut z1 = vec![0.0; h];
        let mut hidden = vec![0.0; h];
        let mut active_hidden = Vec::with_capacity(h);
        let mut probs = vec![0.0; self.answers.len()];
        self.forward_probs(
            &active,
            &mut z1,
            &mut hidden,
            &mut active_hidden,
            &mut probs,
        );
        let idx = argmax(&probs);
        Some((&self.answers[idx], probs[idx]))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn answer_count(&self) -> usize {
        self.answers.len()
    }

    pub fn train_loss(&self) -> f32 {
        self.train_loss
    }

    pub fn train_accuracy(&self) -> f32 {
        self.train_accuracy
    }

    fn sparse_features(&self, text: &str) -> Vec<usize> {
        let mut active: Vec<usize> = tokenize(text)
            .iter()
            .filter_map(|token| self.vocab_index.get(token).copied())
            .collect();
        active.sort_unstable();
        active.dedup();
        active
    }

    fn forward_probs(
        &self,
        active: &[usize],
        z1: &mut [f32],
        hidden: &mut [f32],
        active_hidden: &mut Vec<usize>,
        probs: &mut [f32],
    ) {
        let v = self.vocab.len();
        let h = self.b1.len();
        let k = self.b2.len();

        active_hidden.clear();
        for unit in 0..h {
            let row = unit * v;
            let mut sum = self.b1[unit];
            for &feature in active {
                sum += self.w1[row + feature];
            }
            z1[unit] = sum;
            let value = sum.max(0.0);
            hidden[unit] = value;
            if value > 0.0 {
                active_hidden.push(unit);
            }
        }

        let mut max = f32::NEG_INFINITY;
        for class in 0..k {
            let row = class * h;
            let mut sum = self.b2[class];
            for &unit in active_hidden.iter() {
                sum += self.w2[row + unit] * hidden[unit];
            }
            probs[class] = sum;
            if sum > max {
                max = sum;
            }
        }

        let mut denom = 0.0;
        for prob in probs.iter_mut() {
            *prob = (*prob - max).exp();
            denom += *prob;
        }
        for prob in probs.iter_mut() {
            *prob /= denom;
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}
