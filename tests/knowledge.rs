use hanaamoet::knowledge::{embedded, parse};

#[test]
fn parses_valid_lines_and_skips_comments_and_blanks() {
    let input = "# comment\n\n  Hello?  |  Hello there!  \nHow are you | Fine\n";
    let pairs = parse(input).unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].question, "Hello?");
    assert_eq!(pairs[0].answer, "Hello there!");
    assert_eq!(pairs[1].question, "How are you");
    assert_eq!(pairs[1].answer, "Fine");
}

#[test]
fn missing_pipe_reports_line_number() {
    let err = parse("Hello | Hello\nbroken line without pipe\n").unwrap_err();
    assert!(err.contains("line 2"), "error: {err}");
}

#[test]
fn empty_side_is_an_error() {
    assert!(parse("Hello | ").is_err());
    assert!(parse(" | Hello").is_err());
}

#[test]
fn embedded_knowledge_parses_and_has_core_entries() {
    let pairs = embedded();
    assert!(
        pairs
            .iter()
            .all(|p| !p.question.is_empty() && !p.answer.is_empty())
    );
    assert!(
        pairs
            .iter()
            .any(|p| p.question == "What is hanaamoet?")
    );
}

#[test]
fn embedded_knowledge_covers_spec_content() {
    let pairs = embedded();
    assert!(
        pairs.len() >= 25 && pairs.len() <= 40,
        "number of pairs: {}",
        pairs.len()
    );
    let limits = pairs
        .iter()
        .find(|p| p.question.to_lowercase().contains("limitation"))
        .expect("a limitations entry must exist");
    assert!(
        !limits.answer.starts_with("Hanaamoet is a small question-answering model"),
        "limitations answer: {}",
        limits.answer
    );
}
