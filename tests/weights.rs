use std::path::{Path, PathBuf};

use hanaamoet::knowledge::QaPair;
use hanaamoet::model::QaModel;
use hanaamoet::weights::{load_model, save_model};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("hanaamoet_{}_{}", std::process::id(), name))
}

fn toy_model() -> QaModel {
    let pairs = vec![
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
    ];
    QaModel::train(&pairs)
}

#[test]
fn roundtrip_preserves_model() {
    let model = toy_model();
    let path = temp_path("roundtrip.bin");
    save_model(&model, &path).unwrap();
    let loaded = load_model(&path).unwrap();
    assert_eq!(loaded.vocab_size(), model.vocab_size());
    assert_eq!(loaded.answer_count(), model.answer_count());
    assert_eq!(loaded.train_loss(), model.train_loss());
    assert_eq!(loaded.train_accuracy(), model.train_accuracy());
    for q in ["apple", "banana", "car", "appl", "zzz"] {
        assert_eq!(loaded.predict(q), model.predict(q));
    }
    let before = model.explain("appl");
    let after = loaded.explain("appl");
    assert_eq!(after.answer, before.answer);
    assert_eq!(after.closest_question, before.closest_question);
    assert_eq!(after.similarity, before.similarity);
    std::fs::remove_file(&path).ok();
}

#[test]
fn save_reports_unwritable_path() {
    let path = Path::new("/tidak-ada-dir/hanaamoet/model.bin");
    let err = save_model(&toy_model(), path).unwrap_err();
    assert!(err.contains("cannot write"), "error: {err}");
}

#[test]
fn load_rejects_bad_magic_and_version() {
    let path = temp_path("bad_magic.bin");
    std::fs::write(&path, b"NOTMODEL1234567890").unwrap();
    assert!(load_model(&path).unwrap_err().contains("magic"));

    let good = temp_path("good_version.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[9..13].copy_from_slice(&99u32.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let err = load_model(&path).unwrap_err();
    assert!(err.contains("version"), "error: {err}");

    std::fs::remove_file(&path).ok();
    std::fs::remove_file(&good).ok();
}

#[test]
fn load_rejects_truncated_and_trailing_data() {
    let good = temp_path("good.bin");
    save_model(&toy_model(), &good).unwrap();
    let bytes = std::fs::read(&good).unwrap();

    let short = temp_path("short.bin");
    std::fs::write(&short, &bytes[..bytes.len() / 2]).unwrap();
    let err = load_model(&short).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    let long = temp_path("long.bin");
    let mut extended = bytes.clone();
    extended.push(0);
    std::fs::write(&long, &extended).unwrap();
    assert!(load_model(&long).unwrap_err().contains("trailing"));

    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&short).ok();
    std::fs::remove_file(&long).ok();
}

#[test]
fn save_rejects_empty_model() {
    let model = QaModel::train(&[]);
    let path = temp_path("empty_model.bin");
    let err = save_model(&model, &path).unwrap_err();
    assert!(err.contains("empty model"), "error: {err}");
    assert!(!path.exists());
}

#[test]
fn load_rejects_old_version() {
    let good = temp_path("good_v2.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[9..13].copy_from_slice(&1u32.to_le_bytes());
    let old = temp_path("v1.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 1"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}

#[test]
fn load_rejects_old_v2_file() {
    let good = temp_path("good_v3.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[9..13].copy_from_slice(&2u32.to_le_bytes());
    let old = temp_path("v2.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 2"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}
