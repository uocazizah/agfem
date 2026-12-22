use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use hanaamoet::knowledge::{embedded, load};
use hanaamoet::model::QaModel;
use hanaamoet::weights::{load_model, save_model};

const USAGE: &str = "\
hanaamoet - a small question-answering model

Usage:
  hanaamoet \"question\"                  Answer one question and exit
  hanaamoet                            Interactive mode (type exit or quit to leave)
  hanaamoet --train                    Show a training summary
  hanaamoet --knowledge <path> ...     Use an external knowledge file
  hanaamoet --save-weights <path> ...  Save trained weights to a file
  hanaamoet --load-weights <path> ...  Load saved weights and skip training
  hanaamoet --help                     Show this help";

#[derive(Default)]
struct Options {
    question: Vec<String>,
    knowledge: Option<PathBuf>,
    save_weights: Option<PathBuf>,
    load_weights: Option<PathBuf>,
    train: bool,
    help: bool,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = Options::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => opts.help = true,
            "--train" => opts.train = true,
            "--knowledge" | "--save-weights" | "--load-weights" => {
                let slot = match arg {
                    "--knowledge" => &mut opts.knowledge,
                    "--save-weights" => &mut opts.save_weights,
                    _ => &mut opts.load_weights,
                };
                if slot.is_some() {
                    eprintln!("Option {arg} given more than once");
                    return ExitCode::from(2);
                }
                let Some(value) = args.get(i + 1) else {
                    eprintln!("Option {arg} requires a path");
                    return ExitCode::from(2);
                };
                if value.starts_with('-') {
                    eprintln!("Option {arg} requires a path");
                    return ExitCode::from(2);
                }
                *slot = Some(PathBuf::from(value));
                i += 1;
            }
            flag if flag.starts_with('-') => {
                eprintln!("Unknown option: {flag}");
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
            word => opts.question.push(word.to_string()),
        }
        i += 1;
    }

    if opts.help {
        if !opts.question.is_empty()
            || opts.train
            || opts.knowledge.is_some()
            || opts.save_weights.is_some()
            || opts.load_weights.is_some()
        {
            eprintln!("Option --help does not take other arguments");
            return ExitCode::from(2);
        }
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if opts.train && !opts.question.is_empty() {
        eprintln!("Option --train does not take a question");
        return ExitCode::from(2);
    }
    if opts.load_weights.is_some() && opts.train {
        eprintln!("Options --load-weights and --train cannot be combined");
        return ExitCode::from(2);
    }
    if opts.load_weights.is_some() && opts.knowledge.is_some() {
        eprintln!("Options --load-weights and --knowledge cannot be combined");
        return ExitCode::from(2);
    }

    let (model, sample_count) = if let Some(path) = &opts.load_weights {
        match load_model(path) {
            Ok(model) => (model, None),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        }
    } else {
        let pairs = match &opts.knowledge {
            Some(path) => load(path),
            None => Ok(embedded()),
        };
        let pairs = match pairs {
            Ok(pairs) => pairs,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(1);
            }
        };
        let count = pairs.len();
        let model = QaModel::train(&pairs);
        (model, Some(count))
    };

    if let Some(path) = &opts.save_weights
        && let Err(err) = save_model(&model, path)
    {
        eprintln!("{err}");
        return ExitCode::from(1);
    }

    if !opts.question.is_empty() {
        let question = opts.question.join(" ");
        println!("{}", model.predict(&question));
        return ExitCode::SUCCESS;
    }

    if opts.train {
        let samples = sample_count.unwrap_or(0);
        println!("Samples: {samples}");
        println!("Vocabulary: {}", model.vocab_size());
        println!("Answer classes: {}", model.answer_count());
        println!("Final loss: {:.4}", model.train_loss());
        println!("Training accuracy: {:.1}%", model.train_accuracy() * 100.0);
        return ExitCode::SUCCESS;
    }

    if let Some(path) = &opts.save_weights {
        println!("Saved weights to {}", path.display());
        return ExitCode::SUCCESS;
    }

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
    ExitCode::SUCCESS
}
