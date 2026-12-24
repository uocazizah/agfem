use agfem::eval::{Expected, FailureKind, embedded, evaluate, parse};
use agfem::knowledge::embedded as embedded_knowledge;
use agfem::model::{FALLBACK_ANSWER, QaModel};

#[test]
fn parses_eval_cases_and_fallback_marker() {
    let cases = parse(
        "\
# comment

What is rust? | Rust is great.
Tell me a joke | @fallback
",
    )
    .unwrap();
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].question, "What is rust?");
    assert_eq!(cases[0].expected, Expected::Answer("Rust is great.".into()));
    assert_eq!(cases[1].expected, Expected::Fallback);

    assert!(parse("no separator").unwrap_err().contains("separator"));
    assert!(parse(" | answer").unwrap_err().contains("empty question"));
    assert!(parse("question |").unwrap_err().contains("empty expected"));
}

#[test]
fn embedded_eval_set_has_positive_and_negative_cases() {
    let cases = embedded();
    assert!(cases.len() >= 30, "only {} cases", cases.len());
    assert!(cases.iter().any(|c| c.expected == Expected::Fallback));
    assert!(
        cases
            .iter()
            .any(|c| matches!(c.expected, Expected::Answer(_)))
    );
}

#[test]
fn embedded_eval_is_large_and_disjoint_from_training() {
    let eval_cases = embedded();
    let train = embedded_knowledge();
    assert!(eval_cases.len() >= 60, "eval cases: {}", eval_cases.len());
    assert!(
        eval_cases
            .iter()
            .filter(|c| c.expected == Expected::Fallback)
            .count()
            >= 20
    );
    let train_questions: std::collections::HashSet<String> = train
        .iter()
        .map(|p| p.question.trim().to_lowercase())
        .collect();
    for case in &eval_cases {
        assert!(
            !train_questions.contains(&case.question.trim().to_lowercase()),
            "eval case overlaps training: {:?}",
            case.question
        );
    }
}

#[test]
fn evaluate_classifies_failures() {
    let pairs = vec![agfem::knowledge::QaPair {
        question: "crimson apple".into(),
        answer: "apple fruit".into(),
    }];
    let model = QaModel::train(&pairs);
    let cases = parse(
        "\
crimson apple | apple fruit
crimson apple | @fallback
crimson apple | banana fruit
zzz yyy | apple fruit
zzz yyy | @fallback
",
    )
    .unwrap();
    let report = evaluate(&model, &cases);
    assert_eq!(report.total, 5);
    assert_eq!(report.correct, 2);
    assert_eq!(report.false_answers, 1);
    assert_eq!(report.wrong_answers, 1);
    assert_eq!(report.over_fallbacks, 1);
    assert_eq!(report.failures.len(), 3);
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::FalseAnswer && f.actual != FALLBACK_ANSWER)
    );
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::WrongAnswer)
    );
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.kind == FailureKind::OverFallback && f.actual == FALLBACK_ANSWER)
    );
}

#[test]
fn builtin_model_passes_eval_quality_gate() {
    let model = QaModel::train(&embedded_knowledge());
    let cases = embedded();
    let report = evaluate(&model, &cases);
    assert_eq!(report.total, cases.len());
    assert_eq!(
        report.correct + report.false_answers + report.over_fallbacks + report.wrong_answers,
        report.total
    );
    assert!(
        report.accuracy() >= 0.75,
        "accuracy too low: {:.3}",
        report.accuracy()
    );
    assert!(
        report.false_answers <= 2,
        "false answers: {}",
        report.false_answers
    );
    assert!(
        report.fallback_recall() >= 0.9,
        "fallback recall too low: {:.3}",
        report.fallback_recall()
    );
}

#[test]
fn report_tracks_per_answer_and_fallback_rates() {
    let pairs = vec![agfem::knowledge::QaPair {
        question: "crimson apple".into(),
        answer: "apple fruit".into(),
    }];
    let model = QaModel::train(&pairs);
    let cases = parse(
        "\
crimson apple | apple fruit
crimson apple | banana fruit
zzz yyy | @fallback
crimson apple | @fallback
",
    )
    .unwrap();
    let report = evaluate(&model, &cases);
    assert_eq!(report.expected_fallbacks, 2);
    assert_eq!(report.predicted_fallbacks, 1);
    assert_eq!(report.fallback_recall(), 0.5);
    assert!((report.false_answer_rate() - 0.25).abs() < 1e-6);
    let stats = report.per_answer.get("apple fruit").expect("class present");
    assert_eq!(stats.total, 1);
    assert_eq!(stats.correct, 1);
}

#[test]
fn held_out_validation_quality_gate() {
    let (train, val) = agfem::dataset::split_pairs(&embedded_knowledge(), 42, 0.25);
    let model = QaModel::train(&train);
    let cases: Vec<_> = val
        .iter()
        .map(|p| agfem::eval::EvalCase {
            question: p.question.clone(),
            expected: Expected::Answer(p.answer.clone()),
        })
        .collect();
    let report = evaluate(&model, &cases);
    assert!(
        report.false_answers == 0,
        "false answers: {:#?}",
        report.failures
    );
    assert!(
        report.accuracy() >= 0.45,
        "held-out accuracy: {:.3}",
        report.accuracy()
    );
    assert!(
        report.wrong_answers <= 2,
        "held-out wrong answers: {}",
        report.wrong_answers
    );
}
