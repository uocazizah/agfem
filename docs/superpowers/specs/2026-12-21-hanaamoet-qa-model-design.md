# Rancangan Model Tanya-Jawab `hanaamoet`

Tanggal: 2026-12-21

## Maksud dan Alasan

Membuat model AI kecil untuk tanya jawab di dalam proyek Rust `hanaamoet`,
dengan antarmuka teks masuk → teks keluar seperti model AI pada umumnya.
Nama model mengikuti nama package Cargo, yaitu `hanaamoet`.

Pemilik proyek memilih pendekatan gabungan: model saraf kecil yang benar-benar
dilatih dari basis pengetahuan tertanam, lalu mengeluarkan jawaban berupa teks.

## Tujuan

- Binary `hanaamoet` menerima pertanyaan berbahasa Indonesia (teks) dan
  mengeluarkan jawaban (teks).
- Model berupa jaringan saraf kecil (MLP) yang dilatih di Rust dari basis
  pengetahuan tanya-jawab yang ditanam di dalam binary.
- Bisa dijalankan satu kali (`hanaamoet "apa itu hanaamoet?"`) atau mode
  interaktif (`hanaamoet`).
- Basis pengetahuan mudah ditambah/diubah oleh pemilik proyek (satu file data).
- Pertanyaan yang tidak dikenali dijawab dengan kalimat fallback yang sopan,
  bukan tebakan ngawur.
- Semua pengujian otomatis lulus dengan `cargo test`.

## Bukan Tujuan

- Tidak memanggil layanan AI/API eksternal dan tidak butuh jaringan.
- Tidak memakai crate eksternal (hanya `std`).
- Tidak menyimpan/memuat file bobot; pelatihan dilakukan setiap program mulai.
- Tidak ada pemahaman tata bahasa Indonesia yang mendalam (tanpa stemming/lemmatisasi).
- Tidak ada konteks percakapan multi-giliran; setiap input berdiri sendiri.
- Tidak ada GUI, server, atau GPU.

## Anti-Tujuan

- Menghasilkan kalimat jawaban yang dikarang-karang (halusinasi). Jawaban yang
  dikeluarkan selalu berasal dari basis pengetahuan, atau kalimat fallback.
- Mengaku tahu jawaban padahal keyakinan model rendah.

## Batasan

- Rust edition 2024, toolchain yang tersedia (`rustc 1.103.0-nightly`).
- Hanya `std`, sehingga `cargo build` cepat dan offline.
- Input dan output teks UTF-8, bahasa Indonesia.
- Basis pengetahuan kecil (puluhan pasangan tanya-jawab), cukup untuk dilatih
  ulang di awal program dalam waktu jauh di bawah satu detik.

## Pendekatan yang Dipertimbangkan

1. **Model bahasa generatif murni** — transformer mini dilatih dari nol untuk
   memprediksi token berikutnya. Paling mirip LLM, tetapi dengan korpus kecil
   keluarannya sering tidak berbahasa wajar. Tidak dipilih.
2. **Basis pengetahuan + pencarian** — kemiripan kata dengan daftar tanya-jawab.
   Akurat dan cepat, tetapi tidak ada model yang dilatih. Tidak dipilih.
3. **Gabungan (dipilih)** — MLP kecil dilatih dari basis pengetahuan
   (bag-of-words pertanyaan → probabilitas jawaban), jawaban dikeluarkan
   sebagai teks. Benar-benar model yang dilatih, jawaban selalu wajar, dan
   cukup ringan untuk Rust tanpa dependensi.

## Rancangan

### Struktur Proyek

```
Cargo.toml                 # package hanaamoet, edition 2024, tanpa dependensi
data/knowledge.txt         # basis pengetahuan, ditanam via include_str!
src/lib.rs                 # modul: tokenizer, knowledge, model
src/tokenizer.rs           # normalisasi + tokenisasi
src/knowledge.rs           # parsing basis pengetahuan
src/model.rs               # MLP: inisialisasi, latih, prediksi
src/main.rs                # CLI: satu kali, interaktif, --train, --help
tests/cli.rs               # uji integrasi binary
docs/superpowers/specs/   # dokumen ini
```

### Basis Pengetahuan

- File `data/knowledge.txt`, format satu pasangan per baris:
  `pertanyaan | jawaban`
- Baris kosong dan baris berawalan `#` diabaikan.
- Spasi di awal/akhir tiap sisi dipangkas. Baris tanpa `|` atau dengan sisi
  kosong membuat program gagal mulai dengan pesan jelas (nomor baris).
- Setiap jawaban unik menjadi satu kelas output model. Dua pertanyaan boleh
  memetakan ke jawaban yang sama.
- Isi bawaan: identitas model (`hanaamoet`), kemampuan dan keterbatasannya,
  sapaan/terima kasih, serta beberapa fakta pengetahuan umum berbahasa
  Indonesia. Sekitar 25–40 pasangan; pemilik bisa menambah kapan saja.
- Ditaman ke binary dengan `include_str!("../data/knowledge.txt")`.

### Tokenisasi

- Huruf dijadikan huruf kecil.
- Dipecah pada karakter non-alfanumerik Unicode.
- Kata fungsi umum bahasa Indonesia dibuang sebagai stopword (daftar tetap:
  `yang, dan, di, ke, dari, itu, ini, apa, apakah, bagaimana, saya, aku,
  kamu, anda, adalah, untuk, dengan, pada, dalam, bisa, tolong, dong, sih,
  ya, kak, sih, gimana, tentang, nih, deh`).
- Kosakata diambil dari seluruh token pertanyaan pada data latih; token input
  yang tidak ada di kosakata diabaikan.

### Model

- Fitur masukan: vektor bag-of-words biner (ada/tidaknya tiap kata kosakata)
  berukuran `V`.
- Arsitektur: `V → H=64 (ReLU) → K` (K = jumlah jawaban unik) dengan softmax.
- Inisialisasi bobot Xavier dengan generator acak LCG ber-seed tetap
  (deterministik, hasil bisa diulang).
- Pelatihan: full-batch gradient descent dengan momentum 0.9, laju belajar
  0.05, hingga 1000 epoch, berhenti lebih awal bila loss < 0.001.
- Input kosong atau tanpa token dikenal sama sekali langsung memakai jawaban
  fallback.
- Prediksi: `argmax` softmax; bila probabilitas tertinggi < 0.5, keluarkan
  jawaban fallback: `Maaf, saya belum tahu jawaban untuk pertanyaan itu.`
- Model bag-of-words tidak memahami makna kata, jadi parafrase yang benar-benar
  baru cukup diberi variasi kalimat di `data/knowledge.txt`; di luar itu,
  pertanyaan asing yang kebetulan berbagi banyak kata dengan data latih boleh
  saja ikut terjawab — ini keterbatasan yang diterima, bukan cacat.
- Semua angka itu adalah keputusan perancang; bila hasil uji menunjukkan
  belum konvergen pada data bawaan, nilainya boleh disetel.

### Antarmuka Baris Perintah

- `hanaamoet "pertanyaan"` — cetak satu jawaban lalu keluar.
- `hanaamoet` — mode interaktif: baca baris dari stdin, cetak jawaban per
  baris, berhenti pada `exit`, `quit`, atau EOF. Prompt `> ` hanya dicetak
  bila stdin berupa terminal? Tidak perlu deteksi: cetak `Tanya: ` ke stdout
  sebelum membaca, atau lebih sederhana cetak `> ` ke stderr agar pipa stdout
  tetap bersih.
- `hanaamoet --train` — latih lalu cetak ringkasan: jumlah sampel, jumlah
  kosakata, jumlah kelas, loss akhir, akurasi data latih.
- `hanaamoet --help` / `-h` — petunjuk singkat; argumen tak dikenal → pesan
  ke stderr dan kode keluar 2.
- Output jawaban ke stdout, satu baris per jawaban.

### Pengujian

- Unit: tokenizer (huruf besar/kecil, tanda baca, stopword); parsing
  pengetahuan (komentar, baris kosong, format salah).
- Unit: model pada dataset mainan 3 kelas dilatih hingga akurasi 100%; input
  yang tak dikenal/kosong menghasilkan fallback.
- Integrasi (`tests/cli.rs`): menjalankan binary dengan pertanyaan yang ada di
  basis pengetahuan (ditambah parafrase yang memakai kata-kata isi yang sama
  dengan entri, mis. urutan kata berbeda) menghasilkan jawaban benar;
  pertanyaan dengan kata-kata yang tak dikenal sama sekali menghasilkan kalimat
  fallback; `--train` mencetak ringkasan dan keluar sukses.

## Yang Diserahkan ke Pembangun

- Daftar stopword dan isi persis basis pengetahuan bawaan.
- Nilai hyperparameter (hidden size, laju belajar, epoch) dan detail
  implementasi backprop/LCG.
- Tata letak cetakan ringkasan `--train` dan pesan galat.
