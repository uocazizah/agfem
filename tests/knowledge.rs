use agfem::knowledge::{embedded, load, parse};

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
    assert!(pairs.iter().any(|p| p.question == "What is agfem?"));
}

#[test]
fn embedded_knowledge_covers_spec_content() {
    let pairs = embedded();
    assert!(pairs.len() >= 120, "number of pairs: {}", pairs.len());
    let limits = pairs
        .iter()
        .find(|p| p.question.to_lowercase().contains("limitation"))
        .expect("a limitations entry must exist");
    assert!(
        !limits
            .answer
            .starts_with("Agfem is a small question-answering model"),
        "limitations answer: {}",
        limits.answer
    );
}

#[test]
fn embedded_knowledge_is_large_and_consistent() {
    let pairs = embedded();
    assert!(pairs.len() >= 120, "number of pairs: {}", pairs.len());
    let mut answers: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut seen: std::collections::HashMap<String, &str> = std::collections::HashMap::new();
    for p in &pairs {
        *answers.entry(p.answer.as_str()).or_default() += 1;
        let key = p.question.trim().to_lowercase();
        if let Some(prev) = seen.insert(key, p.answer.as_str()) {
            assert_eq!(prev, p.answer, "conflicting answers for {:?}", p.question);
        }
    }
    assert!(answers.len() >= 20, "answer classes: {}", answers.len());
    assert!(
        answers.values().all(|&count| count >= 2),
        "every answer class needs at least two questions"
    );
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("agfem_{}_{}", std::process::id(), name))
}

#[test]
fn loads_pairs_from_external_file() {
    let path = temp_path("knowledge_ok.txt");
    std::fs::write(&path, "What is Rust? | A language.\nBye | See you\n").unwrap();
    let pairs = load(&path).unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].question, "What is Rust?");
    assert_eq!(pairs[1].answer, "See you");
    std::fs::remove_file(&path).ok();
}

#[test]
fn load_reports_missing_file() {
    let path = temp_path("knowledge_missing.txt");
    let err = load(&path).unwrap_err();
    assert!(err.contains("cannot read"), "error: {err}");
}

#[test]
fn load_reports_malformed_line() {
    let path = temp_path("knowledge_bad.txt");
    std::fs::write(&path, "ok | fine\nbroken\n").unwrap();
    let err = load(&path).unwrap_err();
    assert!(err.contains("line 2"), "error: {err}");
    assert!(err.contains("knowledge_bad.txt"), "error: {err}");
    std::fs::remove_file(&path).ok();
}
