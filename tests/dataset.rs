use agfem::dataset::split_pairs;
use agfem::knowledge::{QaPair, embedded};

fn pair(q: &str, a: &str) -> QaPair {
    QaPair {
        question: q.into(),
        answer: a.into(),
    }
}

#[test]
fn split_is_deterministic_disjoint_and_complete() {
    let pairs = embedded();
    let (train, val) = split_pairs(&pairs, 7, 0.2);
    let (train2, val2) = split_pairs(&pairs, 7, 0.2);
    assert_eq!(train.len(), train2.len());
    assert_eq!(val.len(), val2.len());
    assert_eq!(train.len() + val.len(), pairs.len());
    assert!(!val.is_empty());
    let train_q: std::collections::HashSet<_> = train.iter().map(|p| &p.question).collect();
    assert!(val.iter().all(|p| !train_q.contains(&p.question)));
}

#[test]
fn every_answer_class_keeps_a_training_example() {
    let pairs = embedded();
    let (train, _) = split_pairs(&pairs, 42, 0.5);
    let train_answers: std::collections::HashSet<_> = train.iter().map(|p| &p.answer).collect();
    for p in &pairs {
        assert!(
            train_answers.contains(&p.answer),
            "class lost from train: {}",
            p.answer
        );
    }
}

#[test]
fn tiny_inputs_do_not_panic() {
    let (train, val) = split_pairs(&[pair("a", "x")], 1, 0.5);
    assert_eq!(train.len(), 1);
    assert!(val.is_empty());
    let (train, val) = split_pairs(&[], 1, 0.2);
    assert!(train.is_empty() && val.is_empty());
}

#[test]
fn validation_fraction_is_respected() {
    let pairs = embedded();
    for (fraction, low, high) in [(0.2, 0.1, 0.3), (0.5, 0.35, 0.65)] {
        let (_, val) = split_pairs(&pairs, 7, fraction);
        let share = val.len() as f32 / pairs.len() as f32;
        assert!(
            (low..=high).contains(&share),
            "fraction {fraction}: validation share {share}"
        );
    }
}

#[test]
fn tiny_validation_fraction_keeps_every_class_in_training() {
    let pairs = embedded();
    let (train, val) = split_pairs(&pairs, 1, 0.01);
    let train_answers: std::collections::HashSet<_> = train.iter().map(|p| &p.answer).collect();
    for p in &pairs {
        assert!(
            train_answers.contains(&p.answer),
            "class lost from train: {}",
            p.answer
        );
    }
    assert!(val.len() < pairs.len() / 10);
}
