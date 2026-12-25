use std::collections::{BTreeSet, HashMap};

use crate::knowledge::QaPair;
use crate::tokenizer::tokenize;

pub const CONFIDENCE_THRESHOLD: f32 = 0.5;
pub const FALLBACK_ANSWER: &str = "Sorry, I don't know the answer to that question yet.";

const HIDDEN: usize = 32;
const LR: f32 = 0.05;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const MIN_SIMILARITY: f32 = 0.25;
const STRICT_CONFIDENCE_THRESHOLD: f32 = 0.9;
const STRICT_MIN_SIMILARITY: f32 = 0.85;
const MIN_COVERAGE: f32 = 0.5;
const CHAR_WEIGHT: f32 = 0.3;
const BIGRAM_WEIGHT: f32 = 0.5;
const TYPO_DICE: f32 = 0.5;
const WEIGHT_DECAY: f32 = 1e-4;
const MAX_EPOCHS: usize = 100;
const LOSS_TOLERANCE: f32 = 0.01;
const EARLY_STOP_PATIENCE: usize = 15;
const MIN_MARGIN: f32 = 0.2;
const SEED: u64 = 42;

type Weights = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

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

fn extract_features(text: &str) -> Vec<String> {
    let tokens = tokenize(text);
    let mut features = Vec::new();
    for token in &tokens {
        features.push(format!("w:{token}"));
        let padded: Vec<char> = format!("<{token}>").chars().collect();
        for window in padded.windows(3) {
            let gram: String = window.iter().collect();
            features.push(format!("c:{gram}"));
        }
    }
    for pair in tokens.windows(2) {
        features.push(format!("b:{}_{}", pair[0], pair[1]));
    }
    features.sort_unstable();
    features.dedup();
    features
}

fn feature_value(feature: &str, idf: f32) -> f32 {
    if feature.starts_with("w:") {
        idf
    } else if feature.starts_with("b:") {
        idf * BIGRAM_WEIGHT
    } else {
        idf * CHAR_WEIGHT
    }
}

fn token_trigrams(token: &str) -> Vec<String> {
    let padded: Vec<char> = format!("<{token}>").chars().collect();
    let mut grams: Vec<String> = padded.windows(3).map(|w| w.iter().collect()).collect();
    grams.sort_unstable();
    grams.dedup();
    grams
}

fn dice_similarity(a: &[String], b: &[String]) -> f32 {
    let mut i = 0;
    let mut j = 0;
    let mut shared = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let total = a.len() + b.len();
    if total == 0 {
        return 0.0;
    }
    2.0 * shared as f32 / total as f32
}

fn token_covered(word: &str, reference: &[String], reference_grams: &[Vec<String>]) -> bool {
    let grams = token_trigrams(word);
    reference
        .iter()
        .zip(reference_grams)
        .any(|(other, other_grams)| {
            word == other || dice_similarity(&grams, other_grams) >= TYPO_DICE
        })
}

fn word_coverage(words: &[String], reference: &[String]) -> f32 {
    if words.is_empty() {
        return 0.0;
    }
    let reference_grams: Vec<Vec<String>> = reference.iter().map(|w| token_trigrams(w)).collect();
    let covered = words
        .iter()
        .filter(|word| token_covered(word, reference, &reference_grams))
        .count();
    covered as f32 / words.len() as f32
}

fn novel_word_count(words: &[String], reference: &[String]) -> usize {
    let reference_grams: Vec<Vec<String>> = reference.iter().map(|w| token_trigrams(w)).collect();
    words
        .iter()
        .filter(|word| !token_covered(word, reference, &reference_grams))
        .count()
}

fn best_typo_match<'a>(token: &str, known_words: &[&'a str]) -> Option<&'a str> {
    let grams = token_trigrams(token);
    let token_len = token.chars().count();
    let mut best: Option<(&str, f32)> = None;
    for &word in known_words {
        if token_len.abs_diff(word.chars().count()) > 2 {
            continue;
        }
        let score = dice_similarity(&grams, &token_trigrams(word));
        if score >= TYPO_DICE && best.is_none_or(|(_, current)| score > current) {
            best = Some((word, score));
        }
    }
    best.map(|(word, _)| word)
}

#[derive(Debug)]
pub(crate) struct Sample {
    pub(crate) question: String,
    pub(crate) answer_index: usize,
    pub(crate) features: Vec<(usize, f32)>,
}

#[derive(Debug, Clone)]
pub struct Neighbor<'a> {
    pub question: &'a str,
    pub answer: &'a str,
    pub similarity: f32,
}

#[derive(Debug)]
pub struct Prediction<'a> {
    pub answer: &'a str,
    pub confidence: f32,
    pub margin: f32,
    pub similarity: f32,
    pub coverage: f32,
    pub closest_question: Option<&'a str>,
    pub unknown_words: Vec<String>,
    pub used_fallback: bool,
    pub active_parameters: usize,
}

#[derive(Debug)]
pub struct QaModel {
    pub(crate) vocab: Vec<String>,
    pub(crate) vocab_index: HashMap<String, usize>,
    pub(crate) idf: Vec<f32>,
    pub(crate) answers: Vec<String>,
    pub(crate) samples: Vec<Sample>,
    pub(crate) w1: Vec<f32>,
    pub(crate) b1: Vec<f32>,
    pub(crate) w2: Vec<f32>,
    pub(crate) b2: Vec<f32>,
    pub(crate) train_loss: f32,
    pub(crate) train_accuracy: f32,
}

pub struct ValidationTraining {
    pub model: QaModel,
    pub validation_loss: Option<f32>,
    pub epochs: usize,
}

impl QaModel {
    pub fn train(pairs: &[QaPair]) -> QaModel {
        Self::train_impl(pairs, &[]).model
    }

    pub fn train_with_validation(pairs: &[QaPair], validation: &[QaPair]) -> ValidationTraining {
        Self::train_impl(pairs, validation)
    }

    fn train_impl(pairs: &[QaPair], validation: &[QaPair]) -> ValidationTraining {
        let sample_features: Vec<Vec<String>> = pairs
            .iter()
            .map(|pair| extract_features(&pair.question))
            .collect();

        let mut vocab_set = BTreeSet::new();
        for features in &sample_features {
            for feature in features {
                vocab_set.insert(feature.clone());
            }
        }
        let vocab: Vec<String> = vocab_set.into_iter().collect();
        let vocab_index: HashMap<String, usize> = vocab
            .iter()
            .enumerate()
            .map(|(i, feature)| (feature.clone(), i))
            .collect();

        let n = pairs.len() as f32;
        let mut df = vec![0usize; vocab.len()];
        for features in &sample_features {
            for feature in features {
                if let Some(&idx) = vocab_index.get(feature) {
                    df[idx] += 1;
                }
            }
        }
        let idf: Vec<f32> = df
            .iter()
            .map(|&count| ((1.0 + n) / (1.0 + count as f32)).ln() + 1.0)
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
            idf,
            answers,
            samples: Vec::new(),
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
            return ValidationTraining {
                model,
                validation_loss: None,
                epochs: 0,
            };
        }

        let inputs: Vec<Vec<(usize, f32)>> = sample_features
            .iter()
            .map(|features| {
                let active: Vec<(usize, f32)> = features
                    .iter()
                    .filter_map(|feature| {
                        model
                            .vocab_index
                            .get(feature)
                            .map(|&idx| (idx, feature_value(feature, model.idf[idx])))
                    })
                    .collect();
                normalize(active)
            })
            .collect();

        model.samples = inputs
            .iter()
            .enumerate()
            .map(|(i, features)| Sample {
                question: pairs[i].question.clone(),
                answer_index: targets[i],
                features: features.clone(),
            })
            .collect();

        let validation_inputs: Vec<(Vec<(usize, f32)>, usize)> = validation
            .iter()
            .filter_map(|pair| {
                let target = *answer_index.get(&pair.answer)?;
                let active = model.input_features(&pair.question);
                (!active.is_empty()).then_some((active, target))
            })
            .collect();

        let mut m_w1 = vec![0.0; model.w1.len()];
        let mut m_b1 = vec![0.0; model.b1.len()];
        let mut m_w2 = vec![0.0; model.w2.len()];
        let mut m_b2 = vec![0.0; model.b2.len()];
        let mut v_w1 = vec![0.0; model.w1.len()];
        let mut v_b1 = vec![0.0; model.b1.len()];
        let mut v_w2 = vec![0.0; model.w2.len()];
        let mut v_b2 = vec![0.0; model.b2.len()];

        let mut gw1 = vec![0.0; model.w1.len()];
        let mut gb1 = vec![0.0; model.b1.len()];
        let mut gw2 = vec![0.0; model.w2.len()];
        let mut gb2 = vec![0.0; model.b2.len()];

        let mut z1 = vec![0.0; h];
        let mut hidden = vec![0.0; h];
        let mut active_hidden: Vec<usize> = Vec::with_capacity(h);
        let mut probs = vec![0.0; k];
        let mut dh = vec![0.0; h];

        let mut beta1_pow = 1.0f32;
        let mut beta2_pow = 1.0f32;
        let mut epochs = 0usize;
        let mut best_val_loss = f32::INFINITY;
        let mut best_weights: Option<Weights> = None;
        let mut epochs_without_improvement = 0usize;

        for _ in 0..MAX_EPOCHS {
            epochs += 1;
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2.fill(0.0);
            let mut total_loss = 0.0f32;

            for (active, &target) in inputs.iter().zip(&targets) {
                model.forward_probs(active, &mut z1, &mut hidden, &mut active_hidden, &mut probs);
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
                    for &(feature, value) in active {
                        gw1[row + feature] += d * value;
                    }
                }
            }

            beta1_pow *= BETA1;
            beta2_pow *= BETA2;
            let correction1 = 1.0 - beta1_pow;
            let correction2 = 1.0 - beta2_pow;

            adam_update(
                &mut model.w1,
                &gw1,
                &mut m_w1,
                &mut v_w1,
                n,
                (correction1, correction2),
                true,
            );
            adam_update(
                &mut model.b1,
                &gb1,
                &mut m_b1,
                &mut v_b1,
                n,
                (correction1, correction2),
                false,
            );
            adam_update(
                &mut model.w2,
                &gw2,
                &mut m_w2,
                &mut v_w2,
                n,
                (correction1, correction2),
                true,
            );
            adam_update(
                &mut model.b2,
                &gb2,
                &mut m_b2,
                &mut v_b2,
                n,
                (correction1, correction2),
                false,
            );

            model.train_loss = total_loss / n;

            if !validation_inputs.is_empty() {
                let mut val_loss = 0.0f32;
                for (active, target) in &validation_inputs {
                    model.forward_probs(
                        active,
                        &mut z1,
                        &mut hidden,
                        &mut active_hidden,
                        &mut probs,
                    );
                    val_loss += -(probs[*target].max(1e-9)).ln();
                }
                val_loss /= validation_inputs.len() as f32;
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    best_weights = Some((
                        model.w1.clone(),
                        model.b1.clone(),
                        model.w2.clone(),
                        model.b2.clone(),
                    ));
                    epochs_without_improvement = 0;
                } else {
                    epochs_without_improvement += 1;
                    if epochs_without_improvement >= EARLY_STOP_PATIENCE {
                        break;
                    }
                }
            }

            if model.train_loss < LOSS_TOLERANCE {
                break;
            }
        }

        if let Some((w1, b1, w2, b2)) = best_weights {
            model.w1 = w1;
            model.b1 = b1;
            model.w2 = w2;
            model.b2 = b2;
        }

        let mut correct = 0;
        for (active, &target) in inputs.iter().zip(&targets) {
            model.forward_probs(active, &mut z1, &mut hidden, &mut active_hidden, &mut probs);
            if argmax(&probs) == target {
                correct += 1;
            }
        }
        model.train_accuracy = correct as f32 / n;

        ValidationTraining {
            model,
            validation_loss: (!validation_inputs.is_empty()).then_some(best_val_loss),
            epochs,
        }
    }

    pub fn predict(&self, text: &str) -> &str {
        self.explain(text).answer
    }

    pub fn retrieve(&self, text: &str, k: usize) -> Vec<Neighbor<'_>> {
        let active = self.input_features(text);
        if active.is_empty() || k == 0 {
            return Vec::new();
        }
        self.neighbors(&active, k)
            .into_iter()
            .map(|(sample, similarity)| Neighbor {
                question: &sample.question,
                answer: &self.answers[sample.answer_index],
                similarity: similarity.max(0.0),
            })
            .collect()
    }

    fn neighbors(&self, active: &[(usize, f32)], k: usize) -> Vec<(&Sample, f32)> {
        let mut scored: Vec<(&Sample, f32)> = self
            .samples
            .iter()
            .map(|sample| (sample, sparse_dot(active, &sample.features)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored
    }

    fn rerank(&self, idx: usize, probs: &[f32], neighbors: &[(&Sample, f32)]) -> (usize, f32) {
        let mut chosen = idx;
        let mut confidence = probs[chosen];
        if neighbors.is_empty() {
            return (chosen, confidence);
        }
        let mut class_scores: HashMap<usize, f32> = HashMap::new();
        for (neighbor, sim) in neighbors {
            *class_scores.entry(neighbor.answer_index).or_default() += sim.max(0.0);
        }
        if let Some((&retrieved_class, &retrieved_score)) =
            class_scores.iter().max_by(|a, b| a.1.total_cmp(b.1))
        {
            let neural_score = probs[chosen];
            let candidate_score = probs[retrieved_class];
            if retrieved_class != chosen
                && candidate_score + 0.25 * retrieved_score
                    > neural_score + 0.25 * class_scores.get(&chosen).copied().unwrap_or(0.0)
            {
                chosen = retrieved_class;
                confidence = candidate_score;
            }
        }
        (chosen, confidence)
    }

    pub fn explain(&self, text: &str) -> Prediction<'_> {
        if self.answers.is_empty() {
            return Prediction {
                answer: FALLBACK_ANSWER,
                confidence: 0.0,
                margin: 0.0,
                similarity: 0.0,
                coverage: 0.0,
                closest_question: None,
                unknown_words: Vec::new(),
                used_fallback: true,
                active_parameters: 0,
            };
        }
        let unknown_words = self.unknown_words(text);
        let active = self.input_features(text);
        if active.is_empty() {
            return Prediction {
                answer: FALLBACK_ANSWER,
                confidence: 0.0,
                margin: 0.0,
                similarity: 0.0,
                coverage: 0.0,
                closest_question: None,
                unknown_words,
                used_fallback: true,
                active_parameters: 0,
            };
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
        let margin = top_two_margin(&probs);
        let neighbors = self.neighbors(&active, 3);
        let (idx, confidence) = self.rerank(argmax(&probs), &probs, &neighbors);
        let closest = neighbors.first().map(|(sample, _)| *sample);
        let similarity = neighbors
            .first()
            .map(|(_, sim)| sim.max(0.0))
            .unwrap_or(0.0);
        let query_tokens = tokenize(text);
        let (coverage, has_novel) = match closest {
            Some(sample) => {
                let reference_tokens = tokenize(&sample.question);
                let query_to_sample = word_coverage(&query_tokens, &reference_tokens);
                let sample_to_query = word_coverage(&reference_tokens, &query_tokens);
                let novel = novel_word_count(&query_tokens, &reference_tokens);
                (query_to_sample.min(sample_to_query), novel > 0)
            }
            None => (0.0, !query_tokens.is_empty()),
        };
        let used_fallback =
            !accepts(confidence, similarity, coverage, has_novel) || margin < MIN_MARGIN;
        let active_param_count =
            active.len() * h + h + active_hidden.len() * self.b2.len() + self.b2.len();
        Prediction {
            answer: if used_fallback {
                FALLBACK_ANSWER
            } else {
                &self.answers[idx]
            },
            confidence,
            margin,
            similarity,
            coverage,
            closest_question: closest.map(|sample| sample.question.as_str()),
            unknown_words,
            used_fallback,
            active_parameters: active_param_count,
        }
    }

    pub fn predict_proba(&self, text: &str) -> Option<(&str, f32)> {
        if self.answers.is_empty() {
            return None;
        }
        let active = self.input_features(text);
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
        let neighbors = self.neighbors(&active, 3);
        let (idx, confidence) = self.rerank(argmax(&probs), &probs, &neighbors);
        Some((&self.answers[idx], confidence))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn hidden_size(&self) -> usize {
        self.b1.len()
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

    fn known_words(&self) -> Vec<&str> {
        self.vocab
            .iter()
            .filter_map(|feature| feature.strip_prefix("w:"))
            .collect()
    }

    fn input_features(&self, text: &str) -> Vec<(usize, f32)> {
        let mut features = extract_features(text);
        let known_words = self.known_words();
        for token in tokenize(text) {
            if !self.vocab_index.contains_key(&format!("w:{token}"))
                && let Some(matched) = best_typo_match(&token, &known_words)
            {
                features.push(format!("w:{matched}"));
            }
        }
        features.sort_unstable();
        features.dedup();
        let active: Vec<(usize, f32)> = features
            .iter()
            .filter_map(|feature| {
                self.vocab_index
                    .get(feature)
                    .map(|&idx| (idx, feature_value(feature, self.idf[idx])))
            })
            .collect();
        normalize(active)
    }

    fn unknown_words(&self, text: &str) -> Vec<String> {
        let known_words = self.known_words();
        tokenize(text)
            .into_iter()
            .filter(|token| {
                if self.vocab_index.contains_key(&format!("w:{token}")) {
                    return false;
                }
                best_typo_match(token, &known_words).is_none()
            })
            .collect()
    }

    fn forward_probs(
        &self,
        active: &[(usize, f32)],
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
            for &(feature, value) in active {
                sum += self.w1[row + feature] * value;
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

fn normalize(mut active: Vec<(usize, f32)>) -> Vec<(usize, f32)> {
    let norm: f32 = active
        .iter()
        .map(|&(_, value)| value * value)
        .sum::<f32>()
        .sqrt();
    if norm > 0.0 {
        for item in &mut active {
            item.1 /= norm;
        }
    }
    active
}

fn adam_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    n: f32,
    corrections: (f32, f32),
    decay: bool,
) {
    let (correction1, correction2) = corrections;
    for ((param, grad), (moment, velocity)) in params
        .iter_mut()
        .zip(grads)
        .zip(m.iter_mut().zip(v.iter_mut()))
    {
        let grad = *grad / n;
        *moment = BETA1 * *moment + (1.0 - BETA1) * grad;
        *velocity = BETA2 * *velocity + (1.0 - BETA2) * grad * grad;
        let m_hat = *moment / correction1;
        let v_hat = *velocity / correction2;
        let update = m_hat / (v_hat.sqrt() + ADAM_EPS);
        if decay {
            *param -= LR * (update + WEIGHT_DECAY * *param);
        } else {
            *param -= LR * update;
        }
    }
}

fn accepts(confidence: f32, similarity: f32, coverage: f32, has_novel: bool) -> bool {
    if confidence < CONFIDENCE_THRESHOLD || similarity < MIN_SIMILARITY || coverage < MIN_COVERAGE {
        return false;
    }
    if !has_novel {
        return true;
    }
    confidence >= STRICT_CONFIDENCE_THRESHOLD && similarity >= STRICT_MIN_SIMILARITY
}

fn sparse_dot(a: &[(usize, f32)], b: &[(usize, f32)]) -> f32 {
    let mut i = 0;
    let mut j = 0;
    let mut dot = 0.0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dot += a[i].1 * b[j].1;
                i += 1;
                j += 1;
            }
        }
    }
    dot
}

fn top_two_margin(values: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for &value in values {
        if value > best {
            second = best;
            best = value;
        } else if value > second {
            second = value;
        }
    }
    if values.len() < 2 {
        best.max(0.0)
    } else {
        (best - second).max(0.0)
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

#[cfg(test)]
mod tests {
    use super::accepts;

    #[test]
    fn similarity_guard_forces_fallback() {
        assert!(!accepts(0.9, 0.1, 1.0, true));
        assert!(!accepts(0.4, 0.9, 1.0, true));
        assert!(accepts(0.9, 0.25, 0.8, false));
        assert!(accepts(0.5, 0.5, 0.8, false));
    }

    #[test]
    fn novel_words_require_strict_thresholds() {
        assert!(!accepts(0.9, 0.7, 0.8, true));
        assert!(!accepts(0.7, 0.9, 0.8, true));
        assert!(accepts(0.95, 0.9, 0.8, true));
    }

    #[test]
    fn low_word_coverage_forces_fallback() {
        assert!(!accepts(0.99, 0.99, 0.4, true));
    }
}
