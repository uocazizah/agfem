use std::io::{self, Write};
use std::process::ExitCode;

use hanaamoet::knowledge::embedded;
use hanaamoet::model::QaModel;

const USAGE: &str = "\
hanaamoet - a small question-answering model

Usage:
  hanaamoet \"question\"   Answer one question and exit
  hanaamoet              Interactive mode (type exit or quit to leave)
  hanaamoet --train      Show a training summary
  hanaamoet --help       Show this help";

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
            println!("Samples: {}", pairs.len());
            println!("Vocabulary: {}", model.vocab_size());
            println!("Answer classes: {}", model.answer_count());
            println!("Final loss: {:.4}", model.train_loss());
            println!("Training accuracy: {:.1}%", model.train_accuracy() * 100.0);
            ExitCode::SUCCESS
        }
        flag if flag.starts_with('-') => {
            eprintln!("Unknown option: {flag}");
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
