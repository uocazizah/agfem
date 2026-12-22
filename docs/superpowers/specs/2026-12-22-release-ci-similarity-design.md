# Rancangan: CI Binary/Release, Kerapian, dan Penjaga Kemiripan + `--explain`

Tanggal: 2026-12-22

## Maksud dan Alasan

Melengkapi proyek open source `hanaamoet`: artefak binary dan rilis GitHub
saat tag `v*` di-push, kerapian CI/README/tes, serta penjaga kemiripan
(hybrid retrieval) dengan mode `--explain` agar pertanyaan asing yang hanya
berbagi potongan 3-gram tidak dijawab percaya diri.

## Tujuan

- CI: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --locked`, build release, latih + simpan bobot, smoke test,
  unggah artefak `hanaamoet-linux-x86_64.tar.gz` (berisi binary, bobot,
  ringkasan latihan) dan artefak bobot `hanaamoet-weights`.
- Workflow rilis `.github/workflows/release.yml`: dipicu push tag `v*`;
  build/latih/smoke test lalu `gh release create` dengan aset tar.gz, bobot,
  dan `train-summary.txt`; judul/catatan rilis berbahasa Inggris (dari
  `CHANGELOG.md` bila ada bagian versinya, fallback `--generate-notes`).
- `CHANGELOG.md` berbahasa Inggris (format Keep a Changelog).
- Kerapian: README Limitations diperbarui, tes unit galat `idf length
  mismatch`, seluruh repo lolos `cargo fmt`.
- Penjaga kemiripan: prediksi fallback bila keyakinan < 0,5 ATAU kemiripan
  cosine maksimum terhadap pertanyaan latih < `MIN_SIMILARITY` (0,25).
- `--explain`: tampilkan jawaban diikuti baris `confidence:`,
  `similarity:`, `closest question:` (mode satu-kali dan interaktif).
- Format bobot naik ke versi 3 yang menyimpan data pertanyaan latih (teks,
  indeks jawaban, vektor TF-IDF sparse); versi 1/2 ditolak.

## Bukan Tujuan / Anti-Tujuan

- Tidak ada dependensi Rust baru; tetap `std`.
- Tidak ada aksi GitHub pihak ketiga untuk rilis (pakai `gh` CLI bawaan runner).
- Tidak ada ambang kemiripan yang bisa diubah lewat CLI.
- Tidak ada perubahan format file pengetahuan.

## Batasan

- `MIN_SIMILARITY = 0.25` (dapat disetel bila kalibrasi tes menunjukkan perlu,
  dengan catatan di laporan).
- Kemiripan = dot product dua vektor TF-IDF L2-normal; vektor sampel latih
  disimpan terurut berdasarkan indeks fitur.
- Format bobot v3: layout v2 lalu `sample_count u32`, dan untuk tiap sampel:
  `question` (string), `answer_index u32`, `active_count u32`, lalu
  `active_count` pasangan (`feature_index u32`, `value f32`). Validasi:
  `answer_index < K`, `feature_index < V`, batas entri, sisa byte, UTF-8.
- Semua teks rilis/changelog dalam bahasa Inggris.
- `--explain` ditolak (kode keluar 2) bila digabung `--train`.

## Perubahan Kode

- `.github/workflows/ci.yml`, `.github/workflows/release.yml`,
  `CHANGELOG.md`, `README.md`.
- `src/model.rs`: `Sample` (teks, indeks jawaban, fitur sparse), field
  `samples` di `QaModel`, konstanta `MIN_SIMILARITY`, struct publik
  `Prediction<'a> { answer, confidence, similarity, closest_question,
  used_fallback }`, metode `explain(&self, text) -> Prediction<'_>`, `predict`
  memakai logika yang sama; fungsi internal `accepts(confidence, similarity)`.
- `src/weights.rs`: versi 3 + serialisasi sampel; tes v1/v2 ditolak.
- `src/main.rs`: flag `--explain` (USAGE, validasi, keluaran satu-kali dan
  interaktif).
- Tes: `tests/model.rs`, `tests/weights.rs`, `tests/cli.rs`, unit di
  `src/model.rs` dan `src/weights.rs`.

## Yang Diserahkan ke Pembangun

- Implementasi dot product sparse dan pencarian sampel terdekat.
- Kalibrasi apakah 0,25 mempertahankan semua tes salah ketik/variasi yang ada.
