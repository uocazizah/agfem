use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hanaamoet"))
}

#[test]
fn answers_known_question_and_paraphrase() {
    let out = bin().arg("Apa itu hanaamoet?").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Hanaamoet adalah model tanya-jawab kecil berbahasa Indonesia yang ditulis di Rust."
    );

    let out = bin().arg("  apa   ITU hanaamoet ? ").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Hanaamoet adalah model tanya-jawab kecil berbahasa Indonesia yang ditulis di Rust."
    );

    let out = bin().arg("Ibu kota Indonesia di mana?").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Ibu kota Indonesia adalah Jakarta."
    );
}

#[test]
fn unquoted_words_are_joined_as_question() {
    let out = bin().args(["apa", "itu", "hanaamoet"]).output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("Rust"));
}

#[test]
fn unknown_question_gives_fallback() {
    let out = bin().arg("xyzzy plugh").output().unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Maaf, saya belum tahu jawaban untuk pertanyaan itu."
    );
}

#[test]
fn train_prints_summary() {
    let out = bin().arg("--train").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for prefix in [
        "Sampel: ",
        "Kosakata: ",
        "Kelas jawaban: ",
        "Loss akhir: ",
        "Akurasi data latih: ",
    ] {
        assert!(text.contains(prefix), "tidak ada {prefix:?} di:\n{text}");
    }
}

#[test]
fn help_and_unknown_flag() {
    let out = bin().arg("--help").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("Pemakaian:"));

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
        .write_all(b"Apa itu hanaamoet?\n\nquit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "stdout:\n{stdout}");
    assert!(lines[0].contains("Rust"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("> "));
}
