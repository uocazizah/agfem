use std::io::{self, Write};
use std::process::ExitCode;

use hanaamoet::knowledge::embedded;
use hanaamoet::model::QaModel;

const USAGE: &str = "\
hanaamoet - model tanya-jawab kecil

Pemakaian:
  hanaamoet \"pertanyaan\"   Jawab satu pertanyaan lalu keluar
  hanaamoet                Mode interaktif (ketik exit atau quit untuk keluar)
  hanaamoet --train        Tampilkan ringkasan pelatihan
  hanaamoet --help         Tampilkan bantuan ini";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        let pairs = embedded();
        let model = QaModel::train(&pairs);
        let stdin = io::stdin();
        loop {
            eprint!("> ");
            let _ = io::stderr().flush();
            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let input = line.trim();
            if input.is_empty() {
                continue;
            }
            if input.eq_ignore_ascii_case("exit") || input.eq_ignore_ascii_case("quit") {
                break;
            }
            println!("{}", model.predict(input));
        }
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "-h" | "--help" if args.len() == 1 => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        "--train" if args.len() == 1 => {
            let pairs = embedded();
            let model = QaModel::train(&pairs);
            println!("Sampel: {}", pairs.len());
            println!("Kosakata: {}", model.vocab_size());
            println!("Kelas jawaban: {}", model.answer_count());
            println!("Loss akhir: {:.4}", model.train_loss());
            println!("Akurasi data latih: {:.1}%", model.train_accuracy() * 100.0);
            ExitCode::SUCCESS
        }
        flag if flag.starts_with('-') => {
            eprintln!("Opsi tidak dikenal: {flag}");
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        _ => {
            let question = args.join(" ");
            let pairs = embedded();
            let model = QaModel::train(&pairs);
            println!("{}", model.predict(&question));
            ExitCode::SUCCESS
        }
    }
}
