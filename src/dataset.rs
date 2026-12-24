use std::collections::BTreeMap;

use crate::knowledge::QaPair;

pub fn split_pairs(
    pairs: &[QaPair],
    seed: u64,
    validation_fraction: f32,
) -> (Vec<QaPair>, Vec<QaPair>) {
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, pair) in pairs.iter().enumerate() {
        groups.entry(pair.answer.as_str()).or_default().push(index);
    }

    let mut is_validation = vec![false; pairs.len()];
    let mut state = seed;
    for mut indices in groups.into_values() {
        indices.sort_by(|&a, &b| pairs[a].question.cmp(&pairs[b].question));
        let len = indices.len();
        if len < 2 {
            continue;
        }
        for (position, &index) in indices.iter().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let random = ((state >> 33) as u32 as f32) / ((u32::MAX >> 1) as f32);
            let remaining = len - position;
            if random < validation_fraction && remaining > 1 {
                is_validation[index] = true;
            }
        }
    }

    let mut train = Vec::new();
    let mut validation = Vec::new();
    for (index, pair) in pairs.iter().enumerate() {
        if is_validation[index] {
            validation.push(pair.clone());
        } else {
            train.push(pair.clone());
        }
    }
    (train, validation)
}
