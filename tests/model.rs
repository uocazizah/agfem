use hanaamoet::knowledge::{embedded, QaPair};
use hanaamoet::model::{FALLBACK_ANSWER, QaModel};

fn toy_pairs() -> Vec<QaPair> {
    vec![
        QaPair {
            question: "apel merah".into(),
            answer: "buah apel".into(),
        },
        QaPair {
            question: "pisang kuning".into(),
            answer: "buah pisang".into(),
        },
        QaPair {
            question: "mobil cepat".into(),
            answer: "kendaraan mobil".into(),
        },
    ]
}

#[test]
fn trains_to_full_accuracy_on_toy_data() {
    let model = QaModel::train(&toy_pairs());
    assert_eq!(model.vocab_size(), 6);
    assert_eq!(model.answer_count(), 3);
    assert_eq!(model.train_accuracy(), 1.0);
    assert!(model.train_loss() < 0.05, "loss {}", model.train_loss());
    assert_eq!(model.predict("apel"), "buah apel");
    assert_eq!(model.predict("pisang"), "buah pisang");
    assert_eq!(model.predict("mobil"), "kendaraan mobil");
}

#[test]
fn empty_or_unknown_input_returns_fallback() {
    let model = QaModel::train(&toy_pairs());
    assert_eq!(model.predict(""), FALLBACK_ANSWER);
    assert_eq!(model.predict("yang dan di"), FALLBACK_ANSWER);
    assert_eq!(model.predict("zzz yyy"), FALLBACK_ANSWER);
    assert!(model.predict_proba("").is_none());
}

#[test]
fn answers_builtin_knowledge_questions() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("Apa itu hanaamoet?").contains("Rust"));
    assert!(model.predict("Ibu kota Indonesia di mana?").contains("Jakarta"));
}

#[test]
fn trains_builtin_knowledge_quickly() {
    let pairs = embedded();
    let start = std::time::Instant::now();
    let model = QaModel::train(&pairs);
    let elapsed = start.elapsed();
    assert_eq!(model.train_accuracy(), 1.0);
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "pelatihan terlalu lama: {elapsed:?}"
    );
}
