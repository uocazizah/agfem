use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use agfem::eval::{self, EvalReport};
use agfem::knowledge::{embedded, load};
use agfem::model::QaModel;
use agfem::weights::{load_model, save_model};

const USAGE: &str = "\
agfem - a small question-answering model

Usage:
  agfem \"question\"                  Answer one question and exit
  agfem                            Interactive mode (type exit or quit to leave)
  agfem --train                    Show a training summary
  agfem --knowledge <path> ...     Use an external knowledge file
  agfem --save-weights <path> ...  Save trained weights to a file
  agfem --load-weights <path> ...  Load saved weights and skip training
  agfem --explain \"question\"      Explain an answer (confidence, similarity, closest question)
  agfem --eval                     Evaluate the model on the built-in eval set
  agfem --help                     Show this help";

#[derive(Default)]
struct Options {
    question: Vec<String>,
    knowledge: Option<PathBuf>,
    save_weights: Option<PathBuf>,
    load_weights: Option<PathBuf>,
    train: bool,
    explain: bool,
    eval: bool,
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
            "--explain" => opts.explain = true,
            "--eval" => opts.eval = true,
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
            || opts.explain
            || opts.eval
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
    if opts.explain && opts.train {
        eprintln!("Options --explain and --train cannot be combined");
        return ExitCode::from(2);
    }
    if opts.eval
        && (!opts.question.is_empty()
            || opts.train
            || opts.explain
            || opts.knowledge.is_some()
            || opts.save_weights.is_some()
            || opts.load_weights.is_some())
    {
        eprintln!("Option --eval does not take other arguments");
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

    if opts.eval {
        let cases = eval::embedded();
        let report = eval::evaluate(&model, &cases);
        print_eval(&report);
        return ExitCode::SUCCESS;
    }

    if !opts.question.is_empty() {
        let question = opts.question.join(" ");
        if opts.explain {
            print_explained(&model, &question);
        } else {
            println!("{}", model.predict(&question));
        }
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
        if opts.explain {
            print_explained(&model, input);
        } else {
            println!("{}", model.predict(input));
        }
    }
    ExitCode::SUCCESS
}

fn print_eval(report: &EvalReport) {
    println!("Eval cases: {}", report.total);
    println!(
        "Correct: {} ({:.1}%)",
        report.correct,
        report.accuracy() * 100.0
    );
    println!("False answers: {}", report.false_answers);
    println!("Over-fallback: {}", report.over_fallbacks);
    println!("Wrong answers: {}", report.wrong_answers);
    println!(
        "False-answer rate: {:.1}%",
        report.false_answer_rate() * 100.0
    );
    println!("Fallback recall: {:.1}%", report.fallback_recall() * 100.0);
    if let Some((answer, stats)) = report
        .per_answer
        .iter()
        .filter(|(_, stats)| stats.total > 0)
        .min_by(|(a_answer, a), (b_answer, b)| {
            let a_ratio = a.correct as f32 / a.total as f32;
            let b_ratio = b.correct as f32 / b.total as f32;
            a_ratio
                .partial_cmp(&b_ratio)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a_answer.cmp(b_answer))
        })
    {
        println!(
            "Worst answer class: {answer} ({}/{})",
            stats.correct, stats.total
        );
    }
    if !report.failures.is_empty() {
        println!("Failures:");
        for failure in &report.failures {
            println!("- [{}] {}", failure.kind.label(), failure.question);
            println!("  expected: {}", failure.expected);
            println!(
                "  got: {} (confidence {:.3}, similarity {:.3})",
                failure.actual, failure.confidence, failure.similarity
            );
        }
    }
}

fn print_explained(model: &QaModel, input: &str) {
    let prediction = model.explain(input);
    println!("{}", prediction.answer);
    println!("confidence: {:.3}", prediction.confidence);
    println!("similarity: {:.3}", prediction.similarity);
    println!("coverage: {:.3}", prediction.coverage);
    match prediction.closest_question {
        Some(question) => println!("closest question: {question}"),
        None => println!("closest question: (none)"),
    }
    if prediction.unknown_words.is_empty() {
        println!("unknown words: (none)");
    } else {
        println!("unknown words: {}", prediction.unknown_words.join(", "));
    }
    println!(
        "active/total parameters: {} / {}",
        prediction.active_parameters,
        model.vocab_size() * model.hidden_size()
            + model.hidden_size()
            + model.hidden_size() * model.answer_count()
            + model.answer_count()
    );
}
