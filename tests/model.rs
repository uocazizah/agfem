use hanaamoet::knowledge::{QaPair, embedded};
use hanaamoet::model::{FALLBACK_ANSWER, QaModel};

fn toy_pairs() -> Vec<QaPair> {
    vec![
        QaPair {
            question: "crimson apple".into(),
            answer: "apple fruit".into(),
        },
        QaPair {
            question: "golden banana".into(),
            answer: "banana fruit".into(),
        },
        QaPair {
            question: "speedy car".into(),
            answer: "car vehicle".into(),
        },
    ]
}

#[test]
fn trains_to_full_accuracy_on_toy_data() {
    let model = QaModel::train(&toy_pairs());
    assert!(model.vocab_size() > 6);
    assert_eq!(model.answer_count(), 3);
    assert_eq!(model.train_accuracy(), 1.0);
    assert!(model.train_loss() < 0.05, "loss {}", model.train_loss());
    assert_eq!(model.predict("apple"), "apple fruit");
    assert_eq!(model.predict("banana"), "banana fruit");
    assert_eq!(model.predict("car"), "car vehicle");
}

#[test]
fn empty_or_unknown_input_returns_fallback() {
    let model = QaModel::train(&toy_pairs());
    assert_eq!(model.predict(""), FALLBACK_ANSWER);
    assert_eq!(model.predict("the and is"), FALLBACK_ANSWER);
    assert_eq!(model.predict("zzz yyy"), FALLBACK_ANSWER);
    assert!(model.predict_proba("").is_none());
}

#[test]
fn answers_builtin_knowledge_questions() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("What is hanaamoet?").contains("Rust"));
    assert!(
        model
            .predict("Where is the capital of Indonesia?")
            .contains("Jakarta")
    );
}

#[test]
fn trains_builtin_knowledge_quickly() {
    let pairs = embedded();
    let start = std::time::Instant::now();
    let model = QaModel::train(&pairs);
    let elapsed = start.elapsed();
    assert_eq!(model.train_accuracy(), 1.0);
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "training too slow: {elapsed:?}"
    );
}

#[test]
fn tolerates_typos_and_word_variants() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("What is hanaamot?").contains("Rust"));
    assert!(
        model
            .predict("How many province does Indonesia have?")
            .contains("38")
    );
}

#[test]
fn short_tokens_still_work() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("Hi").contains("Hello"));
}

#[test]
fn explain_reports_confidence_similarity_and_closest_question() {
    let model = QaModel::train(&embedded());
    let pred = model.explain("What is hanaamot?");
    assert!(!pred.used_fallback);
    assert!(pred.answer.contains("Rust"));
    assert!(pred.confidence >= 0.5);
    assert!(pred.similarity > 0.25);
    assert_eq!(pred.closest_question, Some("What is hanaamoet?"));

    let foreign = model.explain("xyzzy plugh");
    assert!(foreign.used_fallback);
    assert!(foreign.similarity < 0.25);
    assert_eq!(foreign.answer, FALLBACK_ANSWER);

    let unknown = model.explain("qqq vvv");
    assert!(unknown.used_fallback);
    assert_eq!(unknown.answer, FALLBACK_ANSWER);
    assert_eq!(unknown.confidence, 0.0);
    assert_eq!(unknown.similarity, 0.0);
    assert_eq!(unknown.closest_question, None);
}
