use std::path::{Path, PathBuf};

use agfem::knowledge::QaPair;
use agfem::model::QaModel;
use agfem::weights::{load_model, save_model};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("agfem_{}_{}", std::process::id(), name))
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
    let path = Path::new("/tidak-ada-dir/agfem/model.bin");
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
    bytes[5..9].copy_from_slice(&99u32.to_le_bytes());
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
    bytes[5..9].copy_from_slice(&1u32.to_le_bytes());
    let old = temp_path("v1.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 1"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}

#[test]
fn load_rejects_old_v2_file() {
    let good = temp_path("good_v4.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[5..9].copy_from_slice(&2u32.to_le_bytes());
    let old = temp_path("v2.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 2"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}

#[test]
fn load_rejects_old_v3_file() {
    let good = temp_path("good_v4_for_v3.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[5..9].copy_from_slice(&3u32.to_le_bytes());
    let old = temp_path("v3.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 3"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}

#[test]
fn load_rejects_old_v4_file() {
    let good = temp_path("good_v5_for_v4.bin");
    save_model(&toy_model(), &good).unwrap();
    let mut bytes = std::fs::read(&good).unwrap();
    bytes[5..9].copy_from_slice(&4u32.to_le_bytes());
    let old = temp_path("v4.bin");
    std::fs::write(&old, &bytes).unwrap();
    let err = load_model(&old).unwrap_err();
    assert!(err.contains("unsupported version 4"), "error: {err}");
    std::fs::remove_file(&good).ok();
    std::fs::remove_file(&old).ok();
}

fn sample_offsets(bytes: &[u8]) -> (usize, usize, usize, usize) {
    struct Cursor<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl<'a> Cursor<'a> {
        fn u32(&mut self) -> u32 {
            let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            v
        }
        fn skip(&mut self, n: usize) {
            self.pos += n;
        }
        fn string(&mut self) {
            let len = self.u32() as usize;
            self.pos += len;
        }
    }

    let mut c = Cursor {
        data: bytes,
        pos: 0,
    };
    c.skip(5);
    assert_eq!(c.u32(), 5);
    let vocab = c.u32() as usize;
    for _ in 0..vocab {
        c.string();
    }
    let answers = c.u32() as usize;
    for _ in 0..answers {
        c.string();
    }
    let hidden = c.u32() as usize;
    c.skip(vocab * 4 + vocab * hidden * 4 + hidden * 4 + answers * hidden * 4 + answers * 4 + 8);
    let sample_count_off = c.pos;
    let samples = c.u32();
    assert!(samples > 0);
    c.string();
    let answer_index_off = c.pos;
    c.u32();
    let active_count_off = c.pos;
    let active = c.u32();
    assert!(active > 0);
    let feature_index_off = c.pos;
    (
        sample_count_off,
        answer_index_off,
        active_count_off,
        feature_index_off,
    )
}

#[test]
fn load_rejects_sample_section_bounds_errors() {
    let good = temp_path("good_samples.bin");
    save_model(&toy_model(), &good).unwrap();
    let bytes = std::fs::read(&good).unwrap();

    // Sample answer index >= answer class count.
    let mut bad = bytes.clone();
    let (_, answer_idx_off, _, _) = sample_offsets(&bad);
    let k = toy_model().answer_count() as u32;
    bad[answer_idx_off..answer_idx_off + 4].copy_from_slice(&k.to_le_bytes());
    let path = temp_path("bad_answer_idx.bin");
    std::fs::write(&path, &bad).unwrap();
    let err = load_model(&path).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    // Sample feature index >= vocabulary size.
    let mut bad = bytes.clone();
    let (_, _, _, feature_idx_off) = sample_offsets(&bad);
    let v = toy_model().vocab_size() as u32;
    bad[feature_idx_off..feature_idx_off + 4].copy_from_slice(&v.to_le_bytes());
    std::fs::write(&path, &bad).unwrap();
    let err = load_model(&path).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    // Huge active_count within MAX_ENTRIES must fail before allocating.
    let mut bad = bytes.clone();
    let (_, _, active_count_off, _) = sample_offsets(&bad);
    bad[active_count_off..active_count_off + 4].copy_from_slice(&1_000_000u32.to_le_bytes());
    std::fs::write(&path, &bad).unwrap();
    let err = load_model(&path).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    // active_count above MAX_ENTRIES.
    let mut bad = bytes.clone();
    bad[active_count_off..active_count_off + 4].copy_from_slice(&1_000_001u32.to_le_bytes());
    std::fs::write(&path, &bad).unwrap();
    let err = load_model(&path).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    // Truncated inside the sample section.
    let short = temp_path("short_samples.bin");
    std::fs::write(&short, &bytes[..bytes.len() - 4]).unwrap();
    let err = load_model(&short).unwrap_err();
    assert!(err.contains("invalid weights file"), "error: {err}");

    std::fs::remove_file(&path).ok();
    std::fs::remove_file(&short).ok();
    std::fs::remove_file(&good).ok();
}
