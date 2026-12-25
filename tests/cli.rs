use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_agfem"))
}

#[test]
fn answers_known_question_and_paraphrase() {
    let out = bin().arg("What is agfem?").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Agfem is a small question-answering model written in Rust."
    );

    let out = bin().arg("  what   IS agfem ? ").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Agfem is a small question-answering model written in Rust."
    );

    let out = bin()
        .arg("Where is the capital of Indonesia?")
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "The capital of Indonesia is Jakarta."
    );
}

#[test]
fn unquoted_words_are_joined_as_question() {
    let out = bin().args(["what", "is", "agfem"]).output().unwrap();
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
        .write_all(b"What is agfem?\n\nquit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "stdout:\n{stdout}");
    assert!(lines[0].contains("Rust"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("> "));
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("agfem_cli_{}_{}", std::process::id(), name))
}

#[test]
fn knowledge_flag_uses_external_file() {
    let path = temp_path("ext_knowledge.txt");
    std::fs::write(&path, "What is rust? | Rust is great.\nFoo | Bar\n").unwrap();
    let out = bin()
        .args(["--knowledge", path.to_str().unwrap(), "What is rust?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Rust is great."
    );

    let out = bin()
        .args(["--knowledge", path.to_str().unwrap(), "What is agfem?"])
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Sorry, I don't know the answer to that question yet."
    );

    let out = bin()
        .args(["--train", "--knowledge", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("Samples: 2"));
    std::fs::remove_file(&path).ok();
}

#[test]
fn save_and_load_weights() {
    let path = temp_path("model.bin");
    let out = bin()
        .args(["--save-weights", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("Saved weights to"));
    assert!(path.exists());

    let out = bin()
        .args(["--load-weights", path.to_str().unwrap(), "What is agfem?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Agfem is a small question-answering model written in Rust."
    );

    let out = bin()
        .args(["--train", "--save-weights", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("Samples: "));
    assert!(path.exists());
    std::fs::remove_file(&path).ok();
}

#[test]
fn cli_flag_errors() {
    let missing = temp_path("no_such_model.bin");
    let out = bin()
        .args(["--load-weights", missing.to_str().unwrap(), "hello"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(!out.stderr.is_empty());

    let out = bin()
        .args(["--knowledge", missing.to_str().unwrap(), "hello"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));

    let out = bin().arg("--knowledge").output().unwrap();
    assert_eq!(out.status.code(), Some(2));

    let out = bin()
        .args(["--load-weights", missing.to_str().unwrap(), "--train"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    let out = bin()
        .args([
            "--load-weights",
            missing.to_str().unwrap(),
            "--knowledge",
            "x.txt",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[cfg(unix)]
#[test]
fn load_weights_huge_count_does_not_abort() {
    let path = temp_path("huge_count.bin");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"AGFEM");
    bytes.extend_from_slice(&5u32.to_le_bytes());
    bytes.extend_from_slice(&1_000_000u32.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let cmd = format!(
        "ulimit -v 49152; exec '{}' --load-weights '{}' hello",
        env!("CARGO_BIN_EXE_agfem"),
        path.display()
    );
    let out = Command::new("sh").arg("-c").arg(cmd).output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("invalid weights file"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn flag_value_starting_with_dash_is_usage_error() {
    for args in [
        vec!["--knowledge", "--train"],
        vec!["--save-weights", "--load-weights", "x"],
    ] {
        let out = bin().args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "args: {args:?}");
        assert!(!out.stderr.is_empty());
    }
}

#[test]
fn saved_weights_work_without_knowledge_file() {
    let knowledge = temp_path("self_contained_knowledge.txt");
    let weights = temp_path("self_contained.bin");
    std::fs::write(&knowledge, "What is rust? | Rust is great.\nFoo | Bar\n").unwrap();
    let out = bin()
        .args([
            "--knowledge",
            knowledge.to_str().unwrap(),
            "--save-weights",
            weights.to_str().unwrap(),
            "What is rust?",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Rust is great."
    );
    std::fs::remove_file(&knowledge).ok();
    assert!(!knowledge.exists());

    let out = bin()
        .args(["--load-weights", weights.to_str().unwrap(), "What is rust?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Rust is great."
    );
    std::fs::remove_file(&weights).ok();
}

#[test]
fn load_then_save_weights_copies_model() {
    let first = temp_path("first.bin");
    let second = temp_path("second.bin");
    let out = bin()
        .args(["--save-weights", first.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let out = bin()
        .args([
            "--load-weights",
            first.to_str().unwrap(),
            "--save-weights",
            second.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("Saved weights to"));
    assert!(second.exists());

    let out = bin()
        .args(["--load-weights", second.to_str().unwrap(), "What is agfem?"])
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Agfem is a small question-answering model written in Rust."
    );
    std::fs::remove_file(&first).ok();
    std::fs::remove_file(&second).ok();
}

#[test]
fn explain_flag_prints_answer_details() {
    let out = bin()
        .args(["--explain", "What is agfem?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines[0],
        "Agfem is a small question-answering model written in Rust."
    );
    assert!(lines[1].starts_with("confidence: "));
    assert!(lines[2].starts_with("similarity: "));
    assert!(lines[3].starts_with("coverage: "));
    assert!(lines[4].starts_with("closest question: "));
    assert!(lines[4].contains("What is agfem?"));
    assert_eq!(lines[5], "unknown words: (none)");
    assert!(lines[6].starts_with("active/total parameters: "));
    assert_eq!(lines.len(), 7);

    let out = bin().args(["--explain", "qqq vvv"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines[0],
        "Sorry, I don't know the answer to that question yet."
    );
    assert_eq!(lines[1], "confidence: 0.000");
    assert_eq!(lines[2], "similarity: 0.000");
    assert_eq!(lines[3], "coverage: 0.000");
    assert_eq!(lines[4], "closest question: (none)");
    assert_eq!(lines[5], "unknown words: qqq, vvv");

    let out = bin().args(["--train", "--explain"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn interactive_explain_prints_details() {
    let mut child = bin()
        .args(["--explain"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"What is agfem?\nquit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 7, "stdout:\n{stdout}");
    assert_eq!(
        lines[0],
        "Agfem is a small question-answering model written in Rust."
    );
    assert!(lines[1].starts_with("confidence: "));
    assert!(lines[2].starts_with("similarity: "));
    assert!(lines[3].starts_with("coverage: "));
    assert!(lines[4].starts_with("closest question: "));
    assert!(lines[5].starts_with("unknown words: "));
    assert!(lines[6].starts_with("active/total parameters: "));
}

#[test]
fn eval_flag_prints_report_and_rejects_other_arguments() {
    let out = bin().arg("--eval").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    for prefix in [
        "Eval cases: ",
        "Correct: ",
        "False answers: ",
        "Over-fallback: ",
        "Wrong answers: ",
        "False-answer rate: ",
        "Fallback recall: ",
    ] {
        assert!(stdout.contains(prefix), "missing {prefix:?} in:\n{stdout}");
    }
    for args in [
        vec!["--eval", "--train"],
        vec!["--eval", "--explain", "hello"],
        vec!["--eval", "hello"],
        vec!["--eval", "--knowledge", "x.txt"],
    ] {
        let out = bin().args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "args: {args:?}");
    }
}
