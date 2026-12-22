# Rancangan: Peningkatan Model (Karakter N-gram, TF-IDF, Adam + L2)

Tanggal: 2026-12-22

## Maksud dan Alasan

Model saat ini memakai bag-of-words biner sehingga tidak tahan salah ketik
ringan dan tidak membedakan kata umum vs kata khas. Pemilik proyek memilih
opsi 1 (karakter n-gram), 3 (TF-IDF), dan 6 (optimizer/arsitektur).

## Tujuan

- Ketahanan terhadap salah ketik ringan dan variasi bentuk kata (mis. tunggal/jamak).
- Pembobotan TF-IDF pada fitur masukan.
- Pelatihan dengan Adam dan regularisasi L2, arsitektur `V → 128 → K`.
- Semua perilaku publik (`predict`, `--train`, CLI, format jawaban) tetap;
  file bobot naik ke versi 2 dan memuat `idf`.

## Bukan Tujuan / Anti-Tujuan

- Tidak ada dependensi eksternal; tetap `std` saja.
- Tidak ada stemming/lemmatisasi eksplisit (ditangani n-gram).
- Tidak ada perubahan pada format file pengetahuan atau CLI.
- Tidak ada dukungan kompatibilitas file bobot versi 1 (ditolak jelas).

## Batasan

- `HIDDEN = 128`, `LR = 0.01`, Adam `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`,
  L2 `WEIGHT_DECAY = 1e-4` pada `w1`/`w2` (bias tidak), full-batch,
  `MAX_EPOCHS = 1000`, `LOSS_TOLERANCE = 0.001`, `SEED = 42`,
  `CONFIDENCE_THRESHOLD = 0.5` (tetap).
- Fitur teks: token hasil `tokenize` (stopword Inggris dibuang) → fitur kata
  `w:<token>` + semua karakter 3-gram dari `<token>` berawalan `c:` (mis.
  `c:<ru`, `c:rus`, `c:st>`).
- TF biner (kehadiran fitur, unik), `idf = ln((1 + N) / (1 + df)) + 1`,
  vektor masukan = nilai `idf` untuk fitur aktif lalu dinormalisasi L2.
- Format bobot versi 2: magic `HANAAMOET`, versi `u32 = 2`, kosakata, jawaban,
  hidden, `idf` (`V` f32), `w1`, `b1`, `w2`, `b2`, `train_loss`,
  `train_accuracy`; validasi seperti versi 1 (sisa byte, batas entri, ukuran).
- Pelatihan dimulai dari nol setiap program mulai; tanpa file bobot v1.

## Perubahan Kode

- `src/model.rs`:
  - `feature_counts`/`extract_features(text) -> Vec<String>` (kata + 3-gram).
  - Kosakata dari fitur seluruh pertanyaan latih; hitung `df` per fitur
    (satu pertanyaan dihitung sekali per fitur) dan `idf`.
  - Vektor masukan sparse: indeks + nilai `idf` dinormalisasi L2; masukan tanpa
    fitur dikenal → fallback (perilaku lama).
  - MLP dua lapis (`w1` H×V, `b1` H, `w2` K×H, `b2` K) dengan Adam + L2.
  - Simpan `idf` di `QaModel`; beri akses `pub(crate)` untuk `weights`.
- `src/weights.rs`: versi 2 dengan `idf`; muat menolak versi lain.
- `tests/model.rs`, `tests/weights.rs`, `tests/cli.rs`: tes baru dan
  penyesuaian tes kecepatan.
- `README.md`: perbarui deskripsi cara kerja dan format bobot.

## Yang Diserahkan ke Pembangun

- Detail implementasi backprop dua lapis dan Adam (bias correction).
- Ambang tes kecepatan pelatihan setelah diukur (tetap masuk akal untuk CI dan
  pengujian lokal).
