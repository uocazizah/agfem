use hanaamoet::knowledge::{embedded, parse};

#[test]
fn parses_valid_lines_and_skips_comments_and_blanks() {
    let input = "# komentar\n\n  Halo?  |  Halo juga!  \nApa kabar | Baik\n";
    let pairs = parse(input).unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].question, "Halo?");
    assert_eq!(pairs[0].answer, "Halo juga!");
    assert_eq!(pairs[1].question, "Apa kabar");
    assert_eq!(pairs[1].answer, "Baik");
}

#[test]
fn missing_pipe_reports_line_number() {
    let err = parse("Halo | Halo\nrusak tanpa pipa\n").unwrap_err();
    assert!(err.contains("baris 2"), "galat: {err}");
}

#[test]
fn empty_side_is_an_error() {
    assert!(parse("Halo | ").is_err());
    assert!(parse(" | Halo").is_err());
}

#[test]
fn embedded_knowledge_parses_and_has_core_entries() {
    let pairs = embedded();
    assert!(pairs.iter().all(|p| !p.question.is_empty() && !p.answer.is_empty()));
    assert!(pairs.iter().any(|p| p.question == "Apa itu hanaamoet?"));
}

#[test]
fn embedded_knowledge_covers_spec_content() {
    let pairs = embedded();
    assert!(
        pairs.len() >= 25 && pairs.len() <= 40,
        "jumlah pasangan: {}",
        pairs.len()
    );
    let limits = pairs
        .iter()
        .find(|p| p.question.to_lowercase().contains("keterbatasan"))
        .expect("entri keterbatasan harus ada");
    assert!(
        !limits.answer.starts_with("Hanaamoet adalah model tanya-jawab kecil"),
        "jawaban keterbatasan: {}",
        limits.answer
    );
}
