# Model Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `hanaamoet` with character 3-gram + word features, TF-IDF weighting, and an Adam-trained `V → 128 → K` MLP with L2 regularization, plus weight format version 2.

**Architecture:** `model.rs` extracts word and `<token>`-padded character 3-gram features, computes smoothed IDF over training questions, builds L2-normalized sparse TF-IDF inputs, and trains a one-hidden-layer MLP with full-batch Adam + decoupled L2. `weights.rs` serializes the new `idf` vector under version 2 and rejects v1 files.

**Tech Stack:** Rust edition 2024, `std` only.

**Spec:** `docs/superpowers/specs/2026-12-22-model-improvements-design.md`

## Global Constraints

- Hanya `std`; jangan menambah dependensi.
- `HIDDEN = 128`, `LR = 0.01`, `BETA1 = 0.9`, `BETA2 = 0.999`, `EPS = 1e-8`, `WEIGHT_DECAY = 1e-4` (hanya `w1`/`w2`), `MAX_EPOCHS = 1000`, `LOSS_TOLERANCE = 0.001`, `SEED = 42`, `CONFIDENCE_THRESHOLD = 0.5`, `FALLBACK_ANSWER` tetap.
- Fitur: tiap token → `w:<token>` + semua karakter 3-gram dari `<token>` dengan prefiks `c:`; unik dan terurut.
- `idf = ln((1 + N) / (1 + df)) + 1`; TF biner; vektor masukan = `idf` fitur aktif dinormalisasi L2.
- Format bobot v2: `MAGIC[9]`, `version u32 = 2`, kosakata, jawaban, `hidden u32`, `idf` (`V` f32), `w1`, `b1`, `w2`, `b2`, `train_loss`, `train_accuracy` — semua little-endian; validasi v1 tetap berlaku.
- Perilaku publik dan format CLI tidak berubah.

## Review Focus

- Salah ketik ringan pada kata kunci → tetap dijawab benar (uji di Task 1).
- Variasi bentuk kata (tunggal/jamak) → tetap dijawab benar (uji di Task 1).
- Token pendek 1–2 huruf (`Hi`) → tetap membuat n-gram valid dan dijawab (uji di Task 1).
- Input stopword/kata asing → fallback, tanpa panik (tes lama + Task 1).
- File bobot v1 atau rusak → ditolak dengan pesan jelas, bukan dimuat salah (uji di Task 2).

---

### Task 1: Fitur n-gram, TF-IDF, dan model Adam + L2

**Files:**
- Modify: `src/model.rs`
- Modify: `tests/model.rs`

**Interfaces:**
- Consumes: `hanaamoet::tokenizer::tokenize(&str) -> Vec<String>`, `hanaamoet::knowledge::QaPair`.
- Produces: `QaModel` dengan field baru `pub(crate) idf: Vec<f32>` (panjang `V`); semua metode publik yang ada tidak berubah tanda tangannya.

- [ ] **Step 1: Write the failing tests**

Tambahkan ke `tests/model.rs`:

```rust
#[test]
fn tolerates_typos_and_word_variants() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("What is hanaamot?").contains("Rust"));
    assert!(model.predict("How many province does Indonesia have?").contains("38"));
}

#[test]
fn short_tokens_still_work() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("Hi").contains("Hello"));
}
```

Sesuaikan tes mainan yang sudah ada: ganti `assert_eq!(model.vocab_size(), 6);` menjadi `assert!(model.vocab_size() > 6);`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test model`
Expected: FAIL (fitur kata saja belum menangani `hanaamot`/`province`; `idf` belum ada).

- [ ] **Step 3: Implement fitur, TF-IDF, dan pelatihan Adam + L2 di `src/model.rs`**

- `fn extract_features(text: &str) -> Vec<String>`: untuk tiap token dari `tokenize`, dorong `format!("w:{token}")` dan semua `chars().collect::<Vec<_>>().windows(3)` dari `format!("<{token}>")` sebagai `format!("c:{}", ...)`; urutkan dan buang duplikat.
- Kosakata = gabungan fitur semua pertanyaan latih (terurut, unik). Hitung `df` per fitur: satu kemunculan per pertanyaan latih. `idf[j] = ((1.0 + N as f32) / (1.0 + df as f32)).ln() + 1.0` dengan `N = pairs.len()`.
- Fitur masukan sparse `Vec<(usize, f32)>`: untuk tiap fitur teks yang ada di kosakata ambil `idf[idx]`, lalu normalisasi L2 (bagi dengan akar jumlah kuadrat); jika tidak ada fitur dikenal → daftar kosong (prediksi fallback).
- Inisialisasi bobot seperti sebelumnya (Xavier uniform, LCG seed 42) dengan `HIDDEN = 128`.
- Pelatihan full-batch Adam: gradien rata-rata atas `N` sampel; `m = β1·m + (1-β1)·g`, `v = β2·v + (1-β2)·g²`, `m_hat = m/(1-β1^t)`, `v_hat = v/(1-β2^t)`, `p -= LR * (m_hat/(sqrt(v_hat)+EPS))`, lalu untuk `w1`/`w2` saja `p -= LR * WEIGHT_DECAY * p`. Bias tidak di-decay. Berhenti bila loss < 0.001 atau 1000 epoch. `train_accuracy` dihitung ulang dari model akhir.
- `forward` memakai masukan sparse berbobot `(idx, value)`; backprop standar satu lapisan tersembunyi (`dlogits = probs - onehot`, `dh`, `dz1 = dh` bila `z1 > 0`, akumulasi `gw1[u][j] += dz1[u] * x_j`, `gb1 += dz1`, `gw2`, `gb2`).
- `QaModel` menyimpan `idf: Vec<f32>`; `predict_proba` memakai fitur + idf yang sama.
- Catat waktu pelatihan `embedded()` di debug (`cargo test --test model -- --nocapture` / waktu tes); tetapkan ambang `trains_builtin_knowledge_quickly` pada angka yang lulus dengan margin (mis. 5 detik) dan tuliskan alasannya di laporan.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --test model`
Expected: semua tes model PASS (termasuk tes mainan, fallback, pengetahuan bawaan, typo/variasi, token pendek, kecepatan).

- [ ] **Step 5: Commit**

```bash
git add src/model.rs tests/model.rs
git commit -m "feat: add char n-gram TF-IDF features and Adam-trained MLP"
```

---

### Task 2: Format bobot v2, README, dan verifikasi penuh

**Files:**
- Modify: `src/weights.rs`
- Modify: `tests/weights.rs`
- Modify: `README.md`

**Interfaces:**
- Consumes: `QaModel` dengan field `pub(crate) idf: Vec<f32>` dan metode publik yang sama.
- Produces: `save_model`/`load_model` dengan `VERSION = 2` dan array `idf` di antara `hidden` dan `w1`; file v1 ditolak dengan `invalid weights file: unsupported version 1`.

- [ ] **Step 1: Write the failing test**

Tambahkan ke `tests/weights.rs`:

```rust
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
```

Tambahkan `"appl"` ke daftar pertanyaan di `roundtrip_preserves_model` agar prediksi typo juga ikut dibandingkan.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test weights`
Expected: FAIL (versi masih 1 dan `idf` belum disimpan/dimuat; roundtrip tidak cocok dengan field baru).

- [ ] **Step 3: Implement format v2 dan perbarui README**

- `src/weights.rs`: `VERSION = 2`; saat simpan tulis `idf` (`model.idf.len() == vocab_count` dicek → galat `cannot save weights: idf length mismatch` bila tidak cocok) tepat setelah `hidden` dan sebelum `w1`; saat muat baca `idf` sebanyak `vocab_count` f32 (dengan pemeriksaan byte tersisa seperti `floats`), lalu `w1`, `b1`, `w2`, `b2`; validasi panjang `idf == V`; isi field `idf` di `QaModel`.
- `README.md`: perbarui bagian **How It Works** (fitur kata + karakter 3-gram, TF-IDF, arsitektur `V → 128 → K`, Adam lr 0.01, β1 0.9, β2 0.999, L2 1e-4, epoch/toleransi) dan bagian bobot (format versi 2 memuat `idf`; file v1 ditolak).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test`
Expected: seluruh tes PASS tanpa warning, dan `cargo clippy --all-targets` bersih.

- [ ] **Step 5: Commit**

```bash
git add src/weights.rs tests/weights.rs README.md
git commit -m "feat: store TF-IDF data in weights format v2"
```

---
