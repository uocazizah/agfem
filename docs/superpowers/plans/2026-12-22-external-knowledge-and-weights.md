# External Knowledge & Weight Files Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `--knowledge <path>`, `--save-weights <path>`, and `--load-weights <path>` to `hanaamoet` so users can supply external QA files and save/load trained models without retraining.

**Architecture:** `knowledge::load` reads an external QA file; `weights` serializes `QaModel` to a self-contained binary (magic `HANAAMOET`, version 1, little-endian f32) and validates on load; `main` gains a small option parser that combines these flags with existing modes.

**Tech Stack:** Rust edition 2024, `std` only, existing `hanaamoet` lib/bin.

**Spec:** `docs/superpowers/specs/2026-12-22-external-knowledge-and-weights-design.md`

## Global Constraints

- Hanya `std`; jangan menambah dependensi di `Cargo.toml`.
- Format bobot: biner little-endian, magic `HANAAMOET` (9 byte) + versi `u32 = 1`; batas jumlah entri ≤ 1_000_000; validasi `w1 = H×V`, `b1 = H`, `w2 = K×H`, `b2 = K`, dan tidak ada data terpotong/sisa.
- Galat file/runtime → stderr, kode keluar 1; salah pakai flag → stderr, kode keluar 2.
- Pesan galat berbahasa Inggris.
- Jawaban satu-kali, ringkasan `--train`, dan konfirmasi simpan ke stdout; prompt interaktif `> ` ke stderr.

## Review Focus

- Path tidak ada pada `--knowledge` / `--load-weights` → pesan jelas di stderr, keluar 1, bukan panik (uji di Task 1 dan Task 3).
- File bobot terpotong, magic salah, atau versi salah → galat bersih keluar 1, bukan panik (uji di Task 2 dan Task 3).
- Flag butuh nilai tapi tidak ada nilai (`--knowledge` di akhir) → keluar 2 (uji di Task 3).
- Kombinasi terlarang (`--load-weights` + `--knowledge`, `--load-weights` + `--train`) → keluar 2 (uji di Task 3).
- Bobot tersimpan tetap bisa menjawab meski file pengetahuan aslinya sudah hilang (self-contained) (uji di Task 2 dan Task 3).

---

### Task 1: `knowledge::load`

**Files:**
- Modify: `src/knowledge.rs`
- Modify: `tests/knowledge.rs`

**Interfaces:**
- Consumes: `hanaamoet::knowledge::parse(&str) -> Result<Vec<QaPair>, String>` (sudah ada).
- Produces: `pub fn load(path: &std::path::Path) -> Result<Vec<QaPair>, String>`; galat baca file berbentuk `cannot read <path>: <io error>`, galat parse berbentuk `<path>: <parse error>`.

- [ ] **Step 1: Write the failing test**

Tambahkan ke `tests/knowledge.rs` (tambahkan `use hanaamoet::knowledge::load;` dan helper):

```rust
fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("hanaamoet_{}_{}", std::process::id(), name))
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test knowledge`
Expected: FAIL (unresolved import `load`).

- [ ] **Step 3: Implement `load` in `src/knowledge.rs`**

`std::fs::read_to_string(path)` error → `Err(format!("cannot read {}: {err}", path.display()))`; lalu `parse(&text).map_err(|err| format!("{}: {err}", path.display()))`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test knowledge`
Expected: 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/knowledge.rs tests/knowledge.rs
git commit -m "feat: add external knowledge file loader"
```

---

### Task 2: Modul `weights`

**Files:**
- Modify: `src/model.rs` (field `QaModel` jadi `pub(crate)`)
- Create: `src/weights.rs`
- Modify: `src/lib.rs`
- Test: `tests/weights.rs`

**Interfaces:**
- Consumes: `hanaamoet::model::QaModel` (field `vocab`, `vocab_index`, `answers`, `w1`, `b1`, `w2`, `b2`, `train_loss`, `train_accuracy` menjadi `pub(crate)`; perilaku publik tidak berubah), `hanaamoet::knowledge::QaPair`.
- Produces:
  - `pub fn save_model(model: &QaModel, path: &Path) -> Result<(), String>` — galat tulis berbentuk `cannot write <path>: <io error>`.
  - `pub fn load_model(path: &Path) -> Result<QaModel, String>` — galat berbentuk `cannot read <path>: <io error>` atau `invalid weights file: <reason>`.

- [ ] **Step 1: Write the failing test**

`tests/weights.rs`:

```rust
use std::path::{Path, PathBuf};

use hanaamoet::knowledge::QaPair;
use hanaamoet::model::QaModel;
use hanaamoet::weights::{load_model, save_model};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("hanaamoet_{}_{}", std::process::id(), name))
}

fn toy_model() -> QaModel {
    let pairs = vec![
        QaPair { question: "crimson apple".into(), answer: "apple fruit".into() },
        QaPair { question: "golden banana".into(), answer: "banana fruit".into() },
        QaPair { question: "speedy car".into(), answer: "car vehicle".into() },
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
    for q in ["apple", "banana", "car", "zzz"] {
        assert_eq!(loaded.predict(q), model.predict(q));
    }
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test weights`
Expected: FAIL (module `weights` not found).

- [ ] **Step 3: Implement module**

`src/lib.rs`: tambah `pub mod weights;`.

`src/model.rs`: ubah semua field `QaModel` menjadi `pub(crate)`.

`src/weights.rs`: tulis `save_model` dan `load_model` sesuai Global Constraints. Layout byte:
`MAGIC[9]`, `version u32`, `vocab_count u32`, tiap kosakata (`len u32` + UTF-8), `answer_count u32`, tiap jawaban (`len u32` + UTF-8), `hidden u32`, `w1` (`V*H` f32), `b1` (`H` f32), `w2` (`K*H` f32), `b2` (`K` f32), `train_loss f32`, `train_accuracy f32` — semua u32/f32 little-endian. Saat muat: cek magic → `invalid weights file: bad magic`; versi ≠ 1 → `invalid weights file: unsupported version {v}`; jumlah entri > 1_000_000 → galat; periksa byte tersisa sebelum alokasi/parse agar file terpotong menghasilkan `invalid weights file: unexpected end of file`; string harus UTF-8 valid; setelah semua field terbaca, sisa byte → `invalid weights file: trailing data`; validasi `V>0`, `K>0`, `H>0`, panjang array sesuai, dan kosakata tanpa duplikat; bangun ulang `vocab_index` dari `vocab`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test weights`
Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs src/model.rs src/weights.rs tests/weights.rs
git commit -m "feat: add binary weight file save and load"
```

---

### Task 3: Flag CLI dan dokumentasi

**Files:**
- Modify: `src/main.rs`
- Modify: `tests/cli.rs`
- Modify: `README.md`

**Interfaces:**
- Consumes: `hanaamoet::knowledge::{embedded, load}`, `hanaamoet::weights::{save_model, load_model}`, `hanaamoet::model::QaModel`.
- Produces: flag `--knowledge <path>`, `--save-weights <path>`, `--load-weights <path>`; konfirmasi standalone `Saved weights to <path>`.

- [ ] **Step 1: Write the failing test**

Tambahkan ke `tests/cli.rs` (helper temp sama seperti Task 2):

```rust
fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("hanaamoet_cli_{}_{}", std::process::id(), name))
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
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "Rust is great.");

    let out = bin()
        .args(["--knowledge", path.to_str().unwrap(), "What is hanaamoet?"])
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
    let out = bin().args(["--save-weights", path.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("Saved weights to"));
    assert!(path.exists());

    let out = bin()
        .args(["--load-weights", path.to_str().unwrap(), "What is hanaamoet?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "Hanaamoet is a small question-answering model written in Rust."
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
        .args(["--load-weights", missing.to_str().unwrap(), "--knowledge", "x.txt"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test cli`
Expected: FAIL (flag belum dikenal / belum ada perilaku baru).

- [ ] **Step 3: Implement CLI**

`src/main.rs`: ganti parsing menjadi loop atas argumen:

- Flag dengan nilai: `--knowledge`, `--save-weights`, `--load-weights` (nilai wajib; jika tidak ada → stderr `Option --X requires a path`, keluar 2).
- Flag boolean: `--train`, `-h`/`--help`.
- Token berawalan `-` lain → `Unknown option: <token>`, keluar 2; sisanya dikumpulkan sebagai kata pertanyaan lalu digabung spasi.
- Validasi: `--help` dengan argumen lain → keluar 2 (tanpa argumen lain → cetak USAGE, keluar 0); `--train` dengan pertanyaan → keluar 2; `--load-weights` + `--train` → keluar 2; `--load-weights` + `--knowledge` → keluar 2.
- Muat/training: jika `--load-weights` → `load_model`; selain itu `knowledge::load` (jika `--knowledge`) atau `embedded()`, lalu `QaModel::train`. Galat I/O/parse/bobot → stderr, keluar 1.
- Jika `--save-weights` → `save_model`; galat → stderr, keluar 1.
- Mode keluaran berurutan: (1) ada pertanyaan → cetak satu jawaban; (2) `--train` → cetak ringkasan `Samples`/`Vocabulary`/`Answer classes`/`Final loss`/`Training accuracy` (Samples dari jumlah pasangan pengetahuan); (3) `--save-weights` tanpa pertanyaan dan tanpa `--train` → cetak `Saved weights to <path>`; (4) selain itu → mode interaktif (pertahankan perilaku sekarang, pakai model yang didapat).
- Perbarui `USAGE` agar memuat ketiga flag baru.

`README.md`: tambahkan subbagian "External Knowledge and Weights" berisi contoh perintah untuk ketiga flag beserta keterangan, dan tambahkan `src/weights.rs` di struktur proyek.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test`
Expected: seluruh tes PASS (tidak ada warning).

- [ ] **Step 5: Commit**

```bash
git add src/main.rs tests/cli.rs README.md
git commit -m "feat: add external knowledge and weight CLI flags"
```

---
