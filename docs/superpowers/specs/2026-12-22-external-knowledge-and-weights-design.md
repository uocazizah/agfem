# Rancangan: File Pengetahuan Eksternal dan Simpan/Muat Bobot

Tanggal: 2026-12-22

## Maksud dan Alasan

Pengguna `hanaamoet` (open source) perlu menambah pengetahuan tanpa build ulang
dan menjalankan model tanpa melatih ulang setiap mulai. Pendekatan yang dipilih
(disetujui pemilik proyek): format bobot biner buatan sendiri, tanpa dependensi,
plus flag CLI baru.

## Tujuan

- `--knowledge <path>`: baca basis pengetahuan dari file eksternal (format
  `question | answer` sama dengan bawaan).
- `--save-weights <path>`: simpan model lengkap (kosakata, jawaban, bobot,
  loss, akurasi) setelah pelatihan.
- `--load-weights <path>`: muat model dan langsung pakai tanpa melatih ulang.
- Galat file jelas di stderr dengan kode keluar 1; salah pakai flag kode keluar 2.
- Tanpa dependensi eksternal; tes otomatis dan README diperbarui.

## Bukan Tujuan / Anti-Tujuan

- Tidak ada format transfer-learning, kuantisasi, atau kompresi.
- Tidak ada hot-reload saat mode interaktif berjalan.
- Model yang dimuat tidak memerlukan file pengetahuan untuk menjawab.

## Batasan

- Rust edition 2024, hanya `std`.
- Format bobot: biner little-endian, magic `HANAAMOET` + versi `u32 = 1`.
  Isi: jumlah & daftar kosakata, jumlah & daftar jawaban, ukuran hidden,
  `w1`, `b1`, `w2`, `b2` (f32), `train_loss`, `train_accuracy` (f32).
- Validasi saat muat: magic, versi, panjang data, ukuran matriks konsisten
  (`w1 = H×V`, `b1 = H`, `w2 = K×H`, `b2 = K`), batas jumlah entri wajar
  (≤ 1_000_000), dan tidak ada data terpotong.

## Semantik CLI

- `hanaamoet --knowledge data.txt "pertanyaan"` — jawab dengan pengetahuan
  eksternal.
- `hanaamoet --train --knowledge data.txt` — ringkasan pelatihan untuk file itu.
- `hanaamoet --save-weights model.bin` — latih dari pengetahuan bawaan/eksternal,
  simpan, cetak `Saved weights to <path>`, keluar 0.
- `hanaamoet --train --save-weights model.bin` — ringkasan pelatihan lalu simpan
  (tanpa pesan tambahan).
- `hanaamoet --load-weights model.bin "pertanyaan"` dan mode interaktif tanpa
  pertanyaan — muat model, langsung jawab.
- `--save-weights` bersama `--load-weights`: muat lalu simpan ulang (salinan).
- `--load-weights` + `--knowledge` → galat, kode keluar 2.
- `--load-weights` + `--train` → galat, kode keluar 2.
- Flag yang butuh nilai tanpa nilai, atau argumen ke `--help`/`--train` → galat,
  kode keluar 2.

## Perubahan Kode

- `src/weights.rs`: `save_model(&QaModel, &Path)` dan `load_model(&Path)`
  mengembalikan `Result<_, String>`; `QaModel` field diberi akses `pub(crate)`.
- `src/knowledge.rs`: `load(path: &Path) -> Result<Vec<QaPair>, String>`.
- `src/lib.rs`: tambah `pub mod weights;`.
- `src/main.rs`: parser argumen baru dan alur simpan/muat.
- Tes: roundtrip bobot, file rusak/terpotong/versi salah, `knowledge::load`,
  tes CLI untuk semua mode dan galat.
- `README.md`: dokumentasi flag baru.
