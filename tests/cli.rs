use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hanaamoet"))
}

#[test]
fn answers_known_question_and_paraphrase() {
    let out = bin().arg("What is hanaamoet?").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Hanaamoet is a small question-answering model written in Rust."
    );

    let out = bin().arg("  what   IS hanaamoet ? ").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Hanaamoet is a small question-answering model written in Rust."
    );

    let out = bin().arg("Where is the capital of Indonesia?").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "The capital of Indonesia is Jakarta."
    );
}

#[test]
fn unquoted_words_are_joined_as_question() {
    let out = bin().args(["what", "is", "hanaamoet"]).output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("Rust"));
}

#[test]
fn unknown_question_gives_fallback() {
    let out = bin().arg("xyzzy plugh").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Sorry, I don't know the answer to that question yet."
    );
}

#[test]
fn train_prints_summary() {
    let out = bin().arg("--train").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for prefix in [
        "Samples: ",
        "Vocabulary: ",
        "Answer classes: ",
        "Final loss: ",
        "Training accuracy: ",
    ] {
        assert!(text.contains(prefix), "missing {prefix:?} in:\n{text}");
    }
}

#[test]
fn help_and_unknown_flag() {
    let out = bin().arg("--help").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("Usage:"));

    let out = bin().arg("--tidak-ada").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(!out.stderr.is_empty());
}

#[test]
fn interactive_mode_answers_skips_blank_and_exits() {
    let mut child = bin()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"What is hanaamoet?\n\nquit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "stdout:\n{stdout}");
    assert!(lines[0].contains("Rust"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("> "));
}
