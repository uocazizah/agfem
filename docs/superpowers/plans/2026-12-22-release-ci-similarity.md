# Release/CI, Cleanup & Similarity Guard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add binary artifacts and tag-triggered GitHub Releases with English release info + CHANGELOG, tighten CI/README/tests, and add a cosine-similarity fallback guard with `--explain` backed by weight format v3.

**Architecture:** Workflows build/test/train and upload a binary tarball; a tag-only release workflow publishes a GitHub Release from `CHANGELOG.md`. `QaModel` keeps the training samples' sparse TF-IDF vectors and question texts (`Sample`), computes max cosine similarity at prediction time, and falls back when similarity < 0.25; `Prediction`/`explain` expose details for `--explain`. `weights.rs` serializes samples under version 3.

**Tech Stack:** Rust edition 2024 (std only), GitHub Actions (`actions/checkout@v7`, `dtolnay/rust-toolchain@stable`, `actions/upload-artifact@v7`, `gh` CLI).

**Spec:** `docs/superpowers/specs/2026-12-22-release-ci-similarity-design.md`

## Global Constraints

- Hanya `std`; tidak ada dependensi baru di `Cargo.toml`.
- `MIN_SIMILARITY = 0.25`, `CONFIDENCE_THRESHOLD = 0.5`, `FALLBACK_ANSWER` tidak berubah.
- Format bobot v3: layout v2 (mulai `MAGIC[9]`, `version u32 = 3`, kosakata, jawaban, hidden, `idf`, `w1`, `b1`, `w2`, `b2`, `train_loss`, `train_accuracy`) lalu `sample_count u32`, tiap sampel: `question` (string), `answer_index u32`, `active_count u32`, pasangan (`feature_index u32`, `value f32`).
- Validasi muat: `answer_index < K`, `feature_index < V`, batas entri ≤ 1_000_000, sisa byte, UTF-8, versi 1/2 ditolak.
- Semua teks rilis, workflow, README, dan `CHANGELOG.md` berbahasa Inggris.
- `cargo fmt --check` dan `cargo clippy --all-targets -- -D warnings` harus lulus.

## Review Focus

- Salah ketik/variasi yang ada tetap lolos penjaga kemiripan (similarity ≥ 0.25) dan terjawab benar (uji di Task 2).
- Input asing/stopword → fallback dengan confidence 0, similarity 0, closest question none (uji di Task 2).
- `--explain` + `--train` → keluar 2; `--explain` di mode interaktif menampilkan detail setelah jawaban (uji di Task 3).
- Bobot v3 terpotong atau berisi indeks jawaban/fitur di luar batas → galat bersih, bukan panik (uji di Task 3).
- File bobot v2 lama → `unsupported version 2` (uji di Task 3).
- `--explain` dengan pertanyaan asing → jawaban fallback diikuti detail (uji di Task 3).

---

### Task 1: Kerapian repo, CI, rilis, dan changelog

**Files:**
- Create: `.github/workflows/release.yml`
- Create: `CHANGELOG.md`
- Modify: `.github/workflows/ci.yml`
- Modify: `README.md`
- Modify: `src/weights.rs` (unit test)

**Interfaces:**
- Consumes: tidak ada (hanya berkas konfigurasi/dokumen).
- Produces: workflow CI dengan `fmt`/`clippy`/artefak binary, workflow rilis tag `v*`, `CHANGELOG.md`.

- [ ] **Step 1: Tambahkan tes unit `idf length mismatch` di `src/weights.rs`**

Di `mod tests` yang sudah ada, tambahkan:

```rust
#[test]
fn save_rejects_idf_length_mismatch() {
    let mut model = crate::model::QaModel::train(&[crate::knowledge::QaPair {
        question: "crimson apple".into(),
        answer: "apple fruit".into(),
    }]);
    model.idf.pop();
    let path = std::env::temp_dir().join(format!(
        "hanaamoet_idf_mismatch_{}.bin",
        std::process::id()
    ));
    let err = super::save_model(&model, &path).unwrap_err();
    assert!(err.contains("idf length mismatch"), "error: {err}");
    assert!(!path.exists());
}
```

- [ ] **Step 2: Run test**

Run: `cargo test --lib save_rejects_idf_length_mismatch`
Expected: PASS (mengunci perilaku galat yang sudah ada).

- [ ] **Step 3: Update workflow CI, buat workflow rilis dan `CHANGELOG.md`**

`.github/workflows/ci.yml`:
- `dtolnay/rust-toolchain@stable` dengan `with: components: rustfmt, clippy`.
- Setelah checkout: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked`, `cargo build --release --locked`, latih + simpan bobot + smoke test (langkah yang sudah ada), lalu kemas:
  ```
  mkdir -p dist/hanaamoet-linux-x86_64
  cp target/release/hanaamoet hanaamoet-weights.bin train-summary.txt dist/hanaamoet-linux-x86_64/
  tar -czf hanaamoet-linux-x86_64.tar.gz -C dist hanaamoet-linux-x86_64
  ```
- Unggah dua artefak: `hanaamoet-weights` (bobot + ringkasan, seperti sekarang) dan `hanaamoet-linux-x86_64` (`hanaamoet-linux-x86_64.tar.gz`).

`.github/workflows/release.yml`:
- Trigger: `on: push: tags: ["v*"]`; `permissions: contents: write`.
- Langkah sama: checkout@v7, toolchain stable, test, build release, latih + simpan bobot, smoke test, kemas tar.gz.
- Ambil catatan rilis dari `CHANGELOG.md`: ekstrak bagian `## [<versi tanpa v>]` dengan awk ke `release-notes.md`; jika kosong gunakan flag `--generate-notes`; jalankan `gh release create "$GITHUB_REF_NAME" hanaamoet-linux-x86_64.tar.gz hanaamoet-weights.bin train-summary.txt --title "hanaamoet $GITHUB_REF_NAME" ...` dengan `GH_TOKEN: ${{ github.token }}`.

`CHANGELOG.md` (bahasa Inggris, Keep a Changelog): bagian `## [0.1.0] - 2026-12-22` dengan Added/Changed/Fixed yang merangkum: model Q&A Rust murni, basis pengetahuan `question | answer`, CLI satu-kali/interaktif/`--train`/`--help`, `--knowledge`/`--save-weights`/`--load-weights`, format bobot biner, fitur kata + karakter 3-gram TF-IDF, MLP `V → 128 → K` dengan Adam + L2, menggunakan Inggris, lisensi MIT OR Apache-2.0, CI + artefak bobot/binary, serta `--explain` dan penjaga kemiripan (ditulis sebagai bagian rilis 0.1.0).

- [ ] **Step 4: Rapikan README dan format kode**

- README Limitations: ganti klaim bag-of-words menjadi deskripsi fitur kata + 3-gram TF-IDF, waktu debug ~0,9 dtk, dan frasa "known features"; sebutkan penjaga kemiripan dan `--explain` singkat.
- README bagian CI: jelaskan artefak `hanaamoet-weights` dan `hanaamoet-linux-x86_64`, cara pakai binary hasil unduhan (`tar xzf hanaamoet-linux-x86_64.tar.gz` lalu jalankan `./hanaamoet-linux-x86_64/hanaamoet --load-weights ...`), proses rilis tag (`git tag v0.1.0 && git push origin v0.1.0`), dan tautkan `CHANGELOG.md`.
- Jalankan `cargo fmt`, lalu `cargo fmt --check` dan `cargo clippy --all-targets -- -D warnings`.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/ci.yml .github/workflows/release.yml CHANGELOG.md README.md src/weights.rs
git commit -m "ci: add binary artifacts, tag releases, and changelog"
```

---

### Task 2: Penjaga kemiripan dan API `explain`

**Files:**
- Modify: `src/model.rs`
- Modify: `tests/model.rs`

**Interfaces:**
- Consumes: `extract_features`, `normalize`, `forward_probs`, `input_features` yang ada di `src/model.rs`.
- Produces:
  - `pub(crate) struct Sample { pub(crate) question: String, pub(crate) answer_index: usize, pub(crate) features: Vec<(usize, f32)> }`
  - field `pub(crate) samples: Vec<Sample>` pada `QaModel`
  - `pub struct Prediction<'a> { pub answer: &'a str, pub confidence: f32, pub similarity: f32, pub closest_question: Option<&'a str>, pub used_fallback: bool }`
  - `pub fn explain(&self, text: &str) -> Prediction<'_>`
  - `predict` mengembalikan `self.explain(text).answer`; `predict_proba` tetap seperti sekarang.

- [ ] **Step 1: Write the failing tests**

Tambahkan ke `tests/model.rs`:

```rust
#[test]
fn explain_reports_confidence_similarity_and_closest_question() {
    let model = QaModel::train(&embedded());
    let pred = model.explain("What is hanaamot?");
    assert!(!pred.used_fallback);
    assert!(pred.answer.contains("Rust"));
    assert!(pred.confidence >= 0.5);
    assert!(pred.similarity > 0.25);
    assert_eq!(pred.closest_question, Some("What is hanaamoet?"));

    let unknown = model.explain("xyzzy plugh");
    assert!(unknown.used_fallback);
    assert_eq!(unknown.answer, FALLBACK_ANSWER);
    assert_eq!(unknown.confidence, 0.0);
    assert_eq!(unknown.similarity, 0.0);
    assert_eq!(unknown.closest_question, None);
}
```

Tambahkan unit test di `src/model.rs` (di `#[cfg(test)] mod tests`) untuk fungsi `accepts(confidence: f32, similarity: f32) -> bool`:

```rust
#[test]
fn similarity_guard_forces_fallback() {
    assert!(!accepts(0.9, 0.1));
    assert!(!accepts(0.4, 0.9));
    assert!(accepts(0.9, 0.25));
    assert!(accepts(0.5, 0.5));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test model explain_reports_confidence_similarity_and_closest_question` dan `cargo test --lib similarity_guard_forces_fallback`
Expected: FAIL (belum ada `explain`/`Prediction`/`accepts`).

- [ ] **Step 3: Implement guard dan `explain` di `src/model.rs`**

- Konstanta `MIN_SIMILARITY: f32 = 0.25`.
- `Sample` dan field `samples` diisi saat `train`: untuk tiap `QaPair` simpan pertanyaan asli, indeks kelas target, dan vektor sparse ternormalisasi yang sama dengan `inputs`.
- `fn sparse_dot(a: &[(usize, f32)], b: &[(usize, f32)]) -> f32`: dua-pointer atas indeks terurut (jumlahkan `va*vb` saat indeks sama).
- `fn accepts(confidence: f32, similarity: f32) -> bool { confidence >= CONFIDENCE_THRESHOLD && similarity >= MIN_SIMILARITY }`.
- `explain`: jika tidak ada fitur dikenal atau model kosong → `Prediction { answer: FALLBACK_ANSWER, confidence: 0.0, similarity: 0.0, closest_question: None, used_fallback: true }`. Selain itu forward untuk confidence + argmax; cari sampel dengan `sparse_dot` terbesar (simpan `closest_question`); `used_fallback = !accepts(confidence, similarity)`; `answer` = jawaban terbaik atau `FALLBACK_ANSWER`.
- `predict` memakai `explain(text).answer`. `predict_proba` tidak berubah. Perbarui inisialisasi `QaModel` di `train`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test model` dan `cargo test --lib`
Expected: semua PASS (termasuk tes salah ketik/variasi mainan yang sudah ada; kalau ada yang gagal karena similarity < 0.25, kalibrasi `MIN_SIMILARITY` dan catat di laporan).

- [ ] **Step 5: Commit**

```bash
git add src/model.rs tests/model.rs
git commit -m "feat: add cosine similarity fallback guard and explain API"
```

---

### Task 3: Format bobot v3, CLI `--explain`, dan dokumentasi

**Files:**
- Modify: `src/weights.rs`
- Modify: `src/main.rs`
- Modify: `tests/weights.rs`
- Modify: `tests/cli.rs`
- Modify: `README.md`

**Interfaces:**
- Consumes: `QaModel.samples`, `Sample`, `QaModel::explain`, `Prediction` (Task 2).
- Produces: format bobot `VERSION = 3` dengan bagian sampel; flag `--explain`.

- [ ] **Step 1: Write the failing tests**

Tambahkan ke `tests/weights.rs`:

```rust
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
```

Tambahkan juga pemeriksaan di `roundtrip_preserves_model` bahwa detail explain sama:

```rust
    let before = model.explain("appl");
    let after = loaded.explain("appl");
    assert_eq!(after.answer, before.answer);
    assert_eq!(after.closest_question, before.closest_question);
    assert_eq!(after.similarity, before.similarity);
```

Tambahkan ke `tests/cli.rs`:

```rust
#[test]
fn explain_flag_prints_answer_details() {
    let out = bin()
        .args(["--explain", "What is hanaamoet?"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines[0],
        "Hanaamoet is a small question-answering model written in Rust."
    );
    assert!(lines[1].starts_with("confidence: "));
    assert!(lines[2].starts_with("similarity: "));
    assert!(lines[3].starts_with("closest question: "));
    assert!(lines[3].contains("What is hanaamoet?"));

    let out = bin().args(["--explain", "xyzzy plugh"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines[0], "Sorry, I don't know the answer to that question yet.");
    assert_eq!(lines[1], "confidence: 0.000");
    assert_eq!(lines[2], "similarity: 0.000");
    assert_eq!(lines[3], "closest question: (none)");

    let out = bin().args(["--train", "--explain"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test weights` dan `cargo test --test cli explain_flag_prints_answer_details`
Expected: FAIL (format masih v2; flag `--explain` belum ada).

- [ ] **Step 3: Implement format v3 dan `--explain`**

`src/weights.rs`:
- `VERSION = 3`.
- Saat simpan setelah `train_accuracy`: tulis `sample_count u32` (hasil `to_u32`), lalu tiap sampel: `push_str(question)`, `push_u32(answer_index)`, `push_u32(active_count)`, lalu tiap `(idx, val)`: `push_u32(idx)`, `push_f32(val)`. Validasi sebelum menulis: `idf.len() == V`, `answer_index < answers.len()`, `idx < V`; galat `cannot save weights: ...`.
- Saat muat setelah `train_accuracy`: baca `sample_count = reader.count()?`; untuk tiap sampel baca string, `answer_index = reader.u32()?`, `active_count = reader.count()?`, lindungi byte tersisa dengan `reader.ensure_entries(active_count)` (8 byte per pasangan: ubah/tambah helper yang memeriksa `count * 8`), baca pasangan, validasi `answer_index < K`, `idx < V`; isi `samples` di `QaModel`. Semua galat berformat `invalid weights file: ...`.

`src/main.rs`:
- Tambah `explain: bool` ke `Options`; parse `--explain`.
- Validasi: `--explain` + `--train` → stderr pesan jelas, keluar 2.
- USAGE tambah baris `hanaamoet --explain "question" ... Explain an answer (confidence, similarity, closest question)`.
- Mode keluaran pertanyaan dan interaktif: jika `explain`, cetak jawaban lalu `prediction.confidence`/`similarity` dengan `"{:.3}"` dan `closest question: {q}` atau `(none)`.

`README.md`: dokumentasikan `--explain` (contoh keluaran), penjaga kemiripan di How It Works, format bobot v3 menyimpan sampel latih, dan perbarui Limitations.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test` dan `cargo clippy --all-targets -- -D warnings` dan `cargo fmt --check`
Expected: semua PASS tanpa warning.

- [ ] **Step 5: Commit**

```bash
git add src/weights.rs src/main.rs tests/weights.rs tests/cli.rs README.md
git commit -m "feat: weights format v3 with samples and add --explain flag"
```

---
