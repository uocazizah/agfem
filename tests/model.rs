use agfem::knowledge::{QaPair, embedded};
use agfem::model::{FALLBACK_ANSWER, QaModel};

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
    assert!(model.predict("What is agfem?").contains("Rust"));
    assert!(
        model
            .predict("Where is the capital of Indonesia?")
            .contains("Jakarta")
    );
}

#[test]
fn out_of_domain_entities_fall_back() {
    let model = QaModel::train(&embedded());
    for question in [
        "What is the capital of Germany?",
        "How many provinces does Japan have?",
        "How many moons does Jupiter have?",
        "What is the population of Indonesia?",
        "What is the weather today?",
        "What is the sun?",
    ] {
        let prediction = model.explain(question);
        assert!(
            prediction.used_fallback,
            "expected fallback for {question:?}, got {:?} (confidence {:.3}, similarity {:.3}, coverage {:.3})",
            prediction.answer, prediction.confidence, prediction.similarity, prediction.coverage
        );
        assert_eq!(prediction.answer, FALLBACK_ANSWER);
    }
}

#[test]
fn reports_unknown_words_in_explanation() {
    let model = QaModel::train(&embedded());
    let prediction = model.explain("What is the capital of Germany?");
    assert_eq!(prediction.unknown_words, vec!["germany".to_string()]);
    assert!(prediction.coverage >= 0.5);

    let known = model.explain("What is agfem?");
    assert!(known.unknown_words.is_empty());
    assert_eq!(known.coverage, 1.0);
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
    assert!(model.predict("What is agfemm?").contains("Rust"));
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
    let pred = model.explain("What is agfemm?");
    assert!(!pred.used_fallback);
    assert!(pred.answer.contains("Rust"));
    assert!(pred.confidence >= 0.5);
    assert!(pred.similarity > 0.25);
    assert!(pred.coverage >= 0.5);
    assert_eq!(pred.closest_question, Some("What is agfem?"));

    let foreign = model.explain("xyzzy plugh");
    assert!(foreign.used_fallback);
    assert!(foreign.similarity < 0.25);
    assert_eq!(foreign.answer, FALLBACK_ANSWER);

    let unknown = model.explain("qqq vvv");
    assert!(unknown.used_fallback);
    assert_eq!(unknown.answer, FALLBACK_ANSWER);
    assert_eq!(unknown.confidence, 0.0);
    assert_eq!(unknown.similarity, 0.0);
    assert_eq!(unknown.coverage, 0.0);
    assert_eq!(unknown.closest_question, None);
    assert_eq!(
        unknown.unknown_words,
        vec!["qqq".to_string(), "vvv".to_string()]
    );
}

#[test]
fn word_bigrams_distinguish_word_order() {
    let pairs = vec![
        QaPair {
            question: "man bites dog".into(),
            answer: "A dog is bitten.".into(),
        },
        QaPair {
            question: "dog bites man".into(),
            answer: "A man is bitten.".into(),
        },
    ];
    let model = QaModel::train(&pairs);
    assert_eq!(model.predict("man bites dog"), "A dog is bitten.");
    assert_eq!(model.predict("dog bites man"), "A man is bitten.");
}

#[test]
fn validation_training_reports_loss_and_epochs() {
    let (train, val) = agfem::dataset::split_pairs(&embedded(), 42, 0.25);
    let result = QaModel::train_with_validation(&train, &val);
    let loss = result.validation_loss.expect("validation loss");
    assert!(loss.is_finite(), "validation loss: {loss}");
    assert!(result.epochs >= 1 && result.epochs <= 100);
    assert!(result.model.train_accuracy() >= 0.9);
    let pred = result.model.explain("What is agfem?");
    assert!(pred.margin >= 0.0);
}

#[test]
fn validation_training_with_empty_validation_has_no_loss() {
    let result = QaModel::train_with_validation(&toy_pairs(), &[]);
    assert!(result.validation_loss.is_none());
    assert_eq!(result.model.predict("apple"), "apple fruit");
}

#[test]
fn retrieve_returns_nearest_questions() {
    let model = QaModel::train(&embedded());
    let neighbors = model.retrieve("What is agfem?", 3);
    assert_eq!(neighbors.len(), 3);
    assert_eq!(neighbors[0].question, "What is agfem?");
    assert!(neighbors[0].answer.contains("Rust"));
    assert!(neighbors[0].similarity >= neighbors[1].similarity);
    assert!(neighbors[1].similarity >= neighbors[2].similarity);
    assert!(model.retrieve("", 3).is_empty());
}
