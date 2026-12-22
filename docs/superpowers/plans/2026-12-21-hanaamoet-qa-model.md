# Rencana Implementasi Model Tanya-Jawab `hanaamoet`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun model tanya-jawab kecil `hanaamoet` (teks masuk → teks keluar) berupa MLP yang dilatih di Rust dari basis pengetahuan tertanam.

**Architecture:** `data/knowledge.txt` (format `pertanyaan | jawaban`) ditanam ke binary lewat `include_str!`. `tokenizer` menormalkan teks menjadi kata isi, `model` membangun kosakata dan melatih MLP `V → 64 (ReLU) → K (softmax)` dengan full-batch SGD + momentum setiap program mulai, lalu `main` menyediakan mode satu-kali, interaktif, `--train`, dan `--help`.

**Tech Stack:** Rust edition 2024, hanya `std`, tanpa crate eksternal.

**Spec:** `docs/superpowers/specs/2026-12-21-hanaamoet-qa-model-design.md`

## Global Constraints

- Hanya `std`; jangan menambah dependensi di `Cargo.toml`.
- Edition 2024, nama package/binary `hanaamoet`.
- Semua teks antarmuka dan jawaban berbahasa Indonesia, UTF-8.
- Tidak ada jaringan, tidak ada file bobot.
- Jawaban model selalu berasal dari basis pengetahuan atau kalimat fallback persis: `Maaf, saya belum tahu jawaban untuk pertanyaan itu.`
- Nilai tetap: stopword di Task 1, `HIDDEN = 64`, `LR = 0.05`, `MOMENTUM = 0.9`, `MAX_EPOCHS = 1000`, `LOSS_TOLERANCE = 0.001`, `SEED = 42`, `CONFIDENCE_THRESHOLD = 0.5`.

## Review Focus

- Input huruf besar/kecil, tanda baca, atau spasi berlebih → tetap dikenali sebagai pertanyaan yang sama (uji di Task 1 dan Task 4).
- Baris kosong di mode interaktif → diabaikan tanpa mencetak jawaban dan tanpa error (uji di Task 5).
- Argumen/flag tak dikenal → pesan ke stderr, kode keluar 2 (uji di Task 4).
- Baris basis pengetahuan rusak → galat menyebut nomor baris (uji di Task 2).
- Input kosong atau seluruhnya stopword/kata asing → fallback, bukan panik (uji di Task 3).

---

### Task 1: Tokenizer

**Files:**
- Create: `src/lib.rs`
- Create: `src/tokenizer.rs`
- Test: `tests/tokenizer.rs`

**Interfaces:**
- Consumes: tidak ada.
- Produces: `hanaamoet::tokenizer::tokenize(text: &str) -> Vec<String>`; `hanaamoet::tokenizer::STOPWORDS: &[&str]`.

- [ ] **Step 1: Write the failing test**

`tests/tokenizer.rs`:

```rust
use hanaamoet::tokenizer::tokenize;

#[test]
fn lowers_and_splits_on_non_alphanumeric() {
    assert_eq!(tokenize("Apa itu HANAAMOET?!"), vec!["hanaamoet"]);
}

#[test]
fn keeps_numbers_and_unicode_letters() {
    assert_eq!(tokenize("2 + 2 = 4"), vec!["2", "2", "4"]);
    assert_eq!(tokenize("Café!"), vec!["café"]);
}

#[test]
fn drops_stopwords_and_empty_input() {
    assert!(tokenize("").is_empty());
    assert!(tokenize("yang dan di ke itu ini").is_empty());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test tokenizer`
Expected: FAIL (crate `hanaamoet` has no library target / `tokenize` not found).

- [ ] **Step 3: Implement tokenizer**

`src/lib.rs`:

```rust
pub mod tokenizer;
```

`src/tokenizer.rs`: define `pub const STOPWORDS: &[&str]` berisi daftar tetap:

```
yang, dan, di, ke, dari, itu, ini, apa, apakah, bagaimana, saya, aku, kamu,
anda, adalah, untuk, dengan, pada, dalam, bisa, tolong, dong, sih, ya, kak,
gimana, tentang, nih, deh, mana, berapa, jelaskan
```

`tokenize`: lowercase teks, pecah pada karakter yang bukan `char::is_alphanumeric()`, buang token yang ada di `STOPWORDS` (bandingkan sebagai `&str`), kembalikan sisanya sebagai `Vec<String>`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test tokenizer`
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs src/tokenizer.rs tests/tokenizer.rs
git commit -m "feat: add Indonesian tokenizer with stopwords"
```

---

### Task 2: Basis pengetahuan

**Files:**
- Create: `src/knowledge.rs`
- Create: `data/knowledge.txt`
- Modify: `src/lib.rs`
- Test: `tests/knowledge.rs`

**Interfaces:**
- Consumes: `hanaamoet::tokenizer::tokenize` (tidak dipakai langsung di modul ini).
- Produces:
  - `pub struct QaPair { pub question: String, pub answer: String }` (derive `Debug, Clone, PartialEq, Eq`)
  - `pub fn parse(input: &str) -> Result<Vec<QaPair>, String>`
  - `pub fn embedded() -> Vec<QaPair>`

- [ ] **Step 1: Write the failing test**

`tests/knowledge.rs`:

```rust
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test knowledge`
Expected: FAIL (`knowledge` module not found).

- [ ] **Step 3: Implement knowledge module and data file**

`src/lib.rs` tambahkan `pub mod knowledge;`.

`src/knowledge.rs`: `parse` memproses `input.lines().enumerate()` (nomor baris = index + 1): trim baris; lewati jika kosong atau berawalan `#`; `split_once('|')` wajib ada dan kedua sisi setelah trim tidak kosong, jika tidak `Err(format!("baris {n}: ..."))`. `embedded()` memanggil `parse(include_str!("../data/knowledge.txt")).expect(...)`.

`data/knowledge.txt` minimal memuat entri berikut (boleh ditambah; jawaban unik untuk tiap baris):

```
# Basis pengetahuan hanaamoet
# Format: pertanyaan | jawaban
Apa itu hanaamoet? | Hanaamoet adalah model tanya-jawab kecil berbahasa Indonesia yang ditulis di Rust.
Apa kemampuan hanaamoet? | Saya bisa menjawab pertanyaan seputar hanaamoet dan pengetahuan umum yang ada di basis pengetahuan saya.
Siapa yang membuat hanaamoet? | Hanaamoet dibuat sebagai proyek Rust kecil untuk belajar membuat model tanya-jawab.
Di mana ibu kota Indonesia? | Ibu kota Indonesia adalah Jakarta.
Berapa jumlah provinsi di Indonesia? | Indonesia memiliki 38 provinsi.
Apa ibukota Jepang? | Ibu kota Jepang adalah Tokyo.
Siapa presiden pertama Indonesia? | Presiden pertama Indonesia adalah Soekarno.
Halo | Halo! Ada yang bisa saya bantu?
Terima kasih | Sama-sama!
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test knowledge`
Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs src/knowledge.rs data/knowledge.txt tests/knowledge.rs
git commit -m "feat: add embedded QA knowledge base parser"
```

---

### Task 3: Model MLP

**Files:**
- Create: `src/model.rs`
- Modify: `src/lib.rs`
- Test: `tests/model.rs`

**Interfaces:**
- Consumes: `hanaamoet::knowledge::{QaPair, embedded}`, `hanaamoet::tokenizer::tokenize`.
- Produces:
  - `pub const CONFIDENCE_THRESHOLD: f32 = 0.5;`
  - `pub const FALLBACK_ANSWER: &str = "Maaf, saya belum tahu jawaban untuk pertanyaan itu.";`
  - `pub struct QaModel` dengan metode:
    - `pub fn train(pairs: &[QaPair]) -> QaModel`
    - `pub fn predict(&self, text: &str) -> &str`
    - `pub fn predict_proba(&self, text: &str) -> Option<(&str, f32)>`
    - `pub fn vocab_size(&self) -> usize`
    - `pub fn answer_count(&self) -> usize`
    - `pub fn train_loss(&self) -> f32`
    - `pub fn train_accuracy(&self) -> f32`

- [ ] **Step 1: Write the failing test**

`tests/model.rs`:

```rust
use hanaamoet::knowledge::{embedded, QaPair};
use hanaamoet::model::{QaModel, FALLBACK_ANSWER};

fn toy_pairs() -> Vec<QaPair> {
    vec![
        QaPair { question: "apel merah".into(), answer: "buah apel".into() },
        QaPair { question: "pisang kuning".into(), answer: "buah pisang".into() },
        QaPair { question: "mobil cepat".into(), answer: "kendaraan mobil".into() },
    ]
}

#[test]
fn trains_to_full_accuracy_on_toy_data() {
    let model = QaModel::train(&toy_pairs());
    assert_eq!(model.vocab_size(), 6);
    assert_eq!(model.answer_count(), 3);
    assert_eq!(model.train_accuracy(), 1.0);
    assert!(model.train_loss() < 0.05, "loss {}", model.train_loss());
    assert_eq!(model.predict("apel"), "buah apel");
    assert_eq!(model.predict("pisang"), "buah pisang");
    assert_eq!(model.predict("mobil"), "kendaraan mobil");
}

#[test]
fn empty_or_unknown_input_returns_fallback() {
    let model = QaModel::train(&toy_pairs());
    assert_eq!(model.predict(""), FALLBACK_ANSWER);
    assert_eq!(model.predict("yang dan di"), FALLBACK_ANSWER);
    assert_eq!(model.predict("zzz yyy"), FALLBACK_ANSWER);
    assert!(model.predict_proba("").is_none());
}

#[test]
fn answers_builtin_knowledge_questions() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("Apa itu hanaamoet?").contains("Rust"));
    assert!(model.predict("Ibu kota Indonesia di mana?").contains("Jakarta"));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test model`
Expected: FAIL (module `model` not found).

- [ ] **Step 3: Implement model**

`src/lib.rs` tambahkan `pub mod model;`.

`src/model.rs` — detail yang tidak ditentukan tanda tangan/tes:

- Kosakata: kumpulan token unik dari `tokenize(question)` seluruh `pairs`, diurutkan (`BTreeSet`), disimpan `Vec<String>` + `HashMap<String, usize>`.
- Kelas: jawaban unik sesuai kemunculan pertama; setiap `QaPair` dipetakan ke indeks kelas jawabannya.
- Fitur: vektor `f32` panjang `V`, bernilai `1.0` untuk kata yang ada di kosakata (bag-of-words biner).
- Inisialisasi: LCG `state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)` (seed 42), `next_f32` memetakan `state >> 33` ke `[0, 1)`; bobot `w1` (H×V) dan `w2` (K×H) diacak uniform `[-r, r]` dengan `r = (6.0 / (fan_in + fan_out)).sqrt()`; bias nol.
- Pelatihan: full-batch, `z1 = w1·x + b1`, `h = relu(z1)`, `logits = w2·h + b2`, softmax, loss cross-entropy rata-rata; gradien backprop biasa dirata-rata atas sampel; update dengan momentum 0.9 (`v = 0.9·v + g`, `p -= 0.05·v`); berhenti jika loss < 0.001 atau mencapai 1000 epoch. Simpan loss akhir dan akurasi data latih (argmax == target).
- `predict_proba`: `None` jika fitur nol; selain itu forward di mode evaluasi, kembalikan `(&answers[argmax], probabilitas_tertinggi)`.
- `predict`: `None` atau probabilitas < `CONFIDENCE_THRESHOLD` → `FALLBACK_ANSWER`; selain itu jawaban.
- Bila akurasi data latih belum 1.0, sesuaikan hyperparameter (mis. epoch lebih banyak) sambil tetap memenuhi spesifikasi; jangan melemahkan tes.
- `QaModel::train` memanggil `train_loss`/`train_accuracy` saat melapor; `train_accuracy` menyimpan akurasi terakhir setelah pelatihan (dihitung ulang dari prediksi model akhir).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test model`
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs src/model.rs tests/model.rs
git commit -m "feat: add tiny MLP QA model trained in pure Rust"
```

---

### Task 4: CLI satu-kali, `--train`, `--help`

**Files:**
- Modify: `src/main.rs`
- Test: `tests/cli.rs`

**Interfaces:**
- Consumes: `hanaamoet::knowledge::embedded`, `hanaamoet::model::QaModel`.
- Produces: binary `hanaamoet`; `--help`/`-h`, `--train`, serta pertanyaan satu-kali (argumen setelahnya digabung spasi).

- [ ] **Step 1: Write the failing test**

`tests/cli.rs`:

```rust
use std::process::Command;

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
    for prefix in ["Sampel: ", "Kosakata: ", "Kelas jawaban: ", "Loss akhir: ", "Akurasi data latih: "] {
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test cli`
Expected: FAIL (binary masih mencetak `Hello, world!`).

- [ ] **Step 3: Implement CLI**

`src/main.rs`: ganti isi. Alur argumen:

- Tanpa argumen → mode interaktif (Task 5; untuk sementara boleh selesai dengan pesan, tetapi jangan gagal kompilasi).
- Argumen pertama `-h`/`--help` (harus satu-satunya argumen; jika ada argumen lain → galat 2) → cetak pemakaian ke stdout, keluar 0. Teks pemakaian memuat baris `Pemakaian:` dan keempat bentuk (`hanaamoet "pertanyaan"`, `hanaamoet`, `--train`, `--help`).
- Argumen pertama `--train` (harus satu-satunya argumen) → latih dari `embedded()` lalu cetak:
  ```
  Sampel: {n}
  Kosakata: {v}
  Kelas jawaban: {k}
  Loss akhir: {loss:.4}
  Akurasi data latih: {acc:.1}%
  ```
  dengan `acc = model.train_accuracy() * 100.0`.
- Argumen pertama berawalan `-` selain di atas → tulis pesan galat ke stderr (`Opsi tidak dikenal: ...`), keluar 2.
- Selain itu → gabung semua argumen dengan spasi, latih model, `println!("{}", model.predict(&question))`, keluar 0.
- Semua pesan galat ke stderr; jawaban dan ringkasan ke stdout.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test cli`
Expected: 5 tests PASS (uji `unquoted_words_are_joined_as_question` lulus karena token pertanyaan sama dengan `Apa itu hanaamoet?`).

- [ ] **Step 5: Commit**

```bash
git add src/main.rs tests/cli.rs
git commit -m "feat: add one-shot CLI, --train and --help"
```

---

### Task 5: Mode interaktif

**Files:**
- Modify: `src/main.rs`
- Modify: `tests/cli.rs`

**Interfaces:**
- Consumes: `QaModel::train`, `QaModel::predict`, `hanaamoet::knowledge::embedded`.
- Produces: perilaku mode interaktif (tanpa argumen).

- [ ] **Step 1: Write the failing test**

Tambahkan ke `tests/cli.rs`:

```rust
use std::io::Write;
use std::process::Stdio;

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
```

(Catat: impor `Write` dan `Stdio` diletakkan di atas file; jika `tests/cli.rs` sudah punya `use`, gabungkan agar tidak duplikat.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test cli interactive_mode_answers_skips_blank_and_exits`
Expected: FAIL (mode interaktif belum ada).

- [ ] **Step 3: Implement interactive mode**

Di `src/main.rs`, saat tanpa argumen: latih model sekali, lalu loop membaca baris dari stdin (`std::io::stdin().read_line`):

- Tulis prompt `> ` ke stderr dan flush sebelum membaca; EOF → keluar loop.
- `trim()`; jika kosong → lanjut (tanpa jawaban).
- Jika `eq_ignore_ascii_case("exit")` atau `eq_ignore_ascii_case("quit")` → keluar loop.
- Selain itu `println!("{}", model.predict(line))` ke stdout.
- Program keluar dengan kode 0.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test`
Expected: seluruh tes (tokenizer, knowledge, model, cli) PASS.

- [ ] **Step 5: Commit**

```bash
git add src/main.rs tests/cli.rs
git commit -m "feat: add interactive REPL mode"
```

---
