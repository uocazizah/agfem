# Agfem

Agfem is a tiny question-answering model written in Rust. It takes text in
and returns text out. It trains a small neural network from an embedded
knowledge base every time it starts — no external services, no network access,
and no third-party crates.

## Features

- **Text in, text out** question answering in English.
- **Pure Rust**, `std` only (edition 2024, zero dependencies).
- **Small neural model**: word, word-bigram, and character 3-gram TF-IDF features
  (n-grams downweighted relative to whole words) → 32-unit ReLU hidden layer →
  softmax over answers, trained with Adam and L2 regularization.
- **Evaluation mode**: `--eval` reports accuracy, false-answer rate, fallback
  recall, per-class stats, and over-fallbacks on a built-in eval set
  (`data/eval.txt`, 73 cases). A deterministic stratified train/validation split
  (`src/dataset.rs`) supports honest held-out checks.
- **Embedded knowledge base**: all question/answer pairs live in
  [`data/knowledge.txt`](data/knowledge.txt) and are compiled into the binary.
- **Deterministic training**: fixed seed and sorted vocabulary, so training is
  reproducible.
- **External knowledge and weights**: load a QA file at runtime and save/load
  the trained model as a compact binary file.
- **Graceful fallback**: if no known features are recognized, confidence is
  below 0.5, similarity to the closest training question is below 0.25, or
  word coverage of the closest question is below 0.5, the model says it does
  not know instead of guessing blindly. Questions with unknown or uncovered
  words need stricter confidence (0.9) and similarity (0.85).
- **Simple CLI**: one-shot question, interactive mode, training summary, help.

## Requirements

A recent Rust toolchain that supports edition 2024 (Rust 1.85 or newer).

## Quick Start

```bash
cargo build --release
```

Ask a single question:

```bash
$ cargo run --release -- "What is agfem?"
Agfem is a small question-answering model written in Rust.

$ cargo run --release -- "Where is the capital of Indonesia?"
The capital of Indonesia is Jakarta.

$ cargo run --release -- "How do I bake a cake?"
Sorry, I don't know the answer to that question yet.
```

Start interactive mode (prompt `> ` is printed to stderr; type `exit` or `quit`
or press Ctrl-D to leave):

```bash
$ cargo run --release
> Hello
Hello! How can I help you?
> What is the capital of Japan?
The capital of Japan is Tokyo.
> exit
```

Explain an answer (confidence, cosine similarity, word coverage, closest training
question, unknown words, and active/total parameters):

```bash
$ cargo run --release -- --explain "What is agfem?"
Agfem is a small question-answering model written in Rust.
confidence: 0.994
similarity: 1.000
coverage: 1.000
closest question: What is agfem?
unknown words: (none)
active/total parameters: 2080 / 42656

$ cargo run --release -- --explain "What is agfemm?"
Agfem is a small question-answering model written in Rust.
confidence: 0.991
similarity: 0.884
coverage: 1.000
closest question: What is agfem?
unknown words: (none)
active/total parameters: 2144 / 42656
```

Evaluate against the built-in held-out eval set:

```bash
$ cargo run --release -- --eval
Eval cases: 73
Correct: 57 (78.1%)
False answers: 2
Over-fallback: 13
Wrong answers: 1
False-answer rate: 2.7%
Fallback recall: 92.6%
```

Show a training summary:

```bash
$ cargo run --release -- --train
Samples: 299
Vocabulary: 1266
Answer classes: 64
Final loss: 0.0087
Training accuracy: 100.0%
```

Show help:

```bash
cargo run --release -- --help
```

Unquoted words are joined into one question, e.g.
`cargo run --release -- what is agfem` works too.

## Adding Knowledge

Edit `data/knowledge.txt`, one pair per line:

```
question | answer
```

- Lines starting with `#` and blank lines are ignored.
- Whitespace around `question` and `answer` is trimmed.
- Several questions with the **same answer text** map to the same output class,
  which is a good way to add paraphrases.
- A malformed line stops the program with an error naming the line number.

After editing, rebuild (`cargo build --release`) and run `--train` to check that
the model still reaches high training accuracy.

## External Knowledge and Weights

Use a knowledge file other than the built-in one (same `question | answer`
format):

```bash
cargo run --release -- --knowledge my_knowledge.txt "What is agfem?"
cargo run --release -- --train --knowledge my_knowledge.txt
```

Save the trained model to a compact binary file:

```bash
$ cargo run --release -- --save-weights model.bin
Saved weights to model.bin
```

The file is self-contained: it stores the vocabulary, answers, and neural
network weights, so it can answer without the original knowledge file. Load it
to skip training at startup:

```bash
cargo run --release -- --load-weights model.bin "What is agfem?"
cargo run --release -- --load-weights model.bin
```

`--train --save-weights model.bin` prints the training summary and saves in one
run. `--load-weights` cannot be combined with `--knowledge` or `--train`.
Weight files use a small binary format (magic `AGFEM`, version 5,
little-endian `f32` values, including the IDF table and the training samples
used for similarity checks) with validation on load; corrupted, truncated, or
older version-1/2/3/4 files are rejected with a clear error.

## How It Works

1. **Tokenizer** (`src/tokenizer.rs`): lowercases text, splits on any
   non-alphanumeric character (Unicode-aware), drops English stopwords, and
   applies a conservative suffix stemmer (`ies`, `es`, `s`, `ing`, `ed`).
2. **Knowledge base** (`src/knowledge.rs`): parses and embeds
   `data/knowledge.txt`.
3. **Model** (`src/model.rs`):
   - Features: every content word contributes a word feature (`w:<word>`), its
     character 3-grams (e.g. `c:<ha`, `c:han`, `c:et>`), and adjacent content
     words contribute a word-bigram feature (`b:<first>_<second>`). This
     makes the model tolerant of small typos and word-form variants. At
     prediction time a token that is a near-typo (character-trigram Dice
     similarity at least 0.5, similar length) of a vocabulary word also adds
     that word's `w:` feature.
   - Vocabulary = sorted unique features from training questions.
   - Input = sparse TF-IDF vector: `idf = ln((1 + N) / (1 + df)) + 1` with
     binary term frequency, normalized to unit L2 length. Character 3-gram
     features are scaled by 0.3 so whole-word matches dominate.
   - Network: `V → 32 (ReLU) → K (softmax)`, where `K` is the number of unique
     answers.
   - Training: full-batch Adam (learning rate `0.05`, β1 `0.9`, β2 `0.999`,
     ε `1e-8`) with L2 regularization `1e-4` on weights, up to `100` epochs,
     early stop when loss `< 0.01`; Xavier-style initialization with a
     fixed-seed LCG.
   - Retrieval and reranking: the top-3 nearest training questions by cosine
     similarity are retrieved (`QaModel::retrieve`) and the class vote from
     those neighbors is blended into the classifier's probabilities.
   - Prediction: highest-probability answer is returned only if its
     probability is at least `0.5`, the top-1 vs top-2 probability margin is at
     least `0.2`, the maximum cosine similarity between the input and the
     training questions is at least `0.25`, and the two-way content-word
     coverage with the closest training question is at least `0.5`. If the question contains unknown words or words not covered by
     the closest question, stricter thresholds apply (confidence `0.9`,
     similarity `0.85`). Otherwise the fallback answer is returned.
     `--explain` shows confidence, similarity, coverage, the closest training
     question, and the unknown words.
4. **CLI** (`src/main.rs`): parses arguments, trains once at startup, and
   answers questions.

## Project Structure

```
Cargo.toml            # package agfem, edition 2024, no dependencies
data/knowledge.txt    # embedded question/answer knowledge base
data/eval.txt         # embedded held-out evaluation cases
src/lib.rs            # library modules: tokenizer, knowledge, model, weights, eval
src/tokenizer.rs      # normalization, tokenization, stopwords
src/knowledge.rs      # knowledge file parser
src/model.rs          # tiny MLP training and prediction
src/weights.rs        # binary weight file save and load
src/eval.rs           # evaluation set parser and metrics
src/main.rs           # command-line interface
tests/tokenizer.rs    # tokenizer tests
tests/knowledge.rs    # parser and knowledge base tests
tests/model.rs        # training, prediction, fallback, speed tests
tests/eval.rs         # evaluation set and quality gate tests
tests/cli.rs          # end-to-end CLI tests
docs/superpowers/     # design and implementation notes (original planning docs)
```

## Testing

```bash
cargo test
```

The suite covers tokenization, knowledge parsing, model training accuracy and
speed, fallback behavior, the held-out eval quality gate, and all CLI modes.
You can also run the evaluation directly with `cargo run --release -- --eval`.

## CI, Artifacts, and Releases

Every push and pull request runs `.github/workflows/ci.yml` on GitHub Actions.
The workflow:

1. checks formatting (`cargo fmt --check`) and lints
   (`cargo clippy --all-targets -- -D warnings`),
2. runs `cargo test --locked`,
3. builds the release binary,
4. trains the model and saves `agfem-weights.bin`,
5. smoke-tests the saved weights, and
6. uploads two artifacts (kept for 30 days):
   - `agfem-weights`: `agfem-weights.bin` and `train-summary.txt`,
   - `agfem-linux-x86_64`: `agfem-linux-x86_64.tar.gz` containing the
     release binary, weights, and training summary.

Download artifacts from the **Actions** tab of the repository (select a run,
then **Artifacts**). To use the weights with a local build:

```bash
unzip agfem-weights.zip
cargo run --release -- --load-weights agfem-weights.bin "What is agfem?"
cargo run --release -- --load-weights agfem-weights.bin
```

Or use the binary bundle without building anything:

```bash
tar xzf agfem-linux-x86_64.tar.gz
./agfem-linux-x86_64/agfem --load-weights agfem-linux-x86_64/agfem-weights.bin "What is agfem?"
```

Pushing a tag matching `v*` also triggers `.github/workflows/release.yml`,
which rebuilds everything and publishes a GitHub Release with the binary
tarball, weights file, and training summary as assets. Release titles and notes
are in English, taken from [CHANGELOG.md](CHANGELOG.md) when a matching version
section exists:

```bash
git tag v0.1.0
git push origin v0.1.0
```

## Limitations

- It only knows what is in its knowledge base; it cannot learn new facts at
  runtime and does not call any external AI service.
- It uses a word + word-bigram + character 3-gram TF-IDF bag-of-features model
  with a simple suffix stemmer; it does not learn deep syntax or semantics. New
  paraphrases should be added to `data/knowledge.txt`.
- Out-of-domain questions that share content words or character n-grams with a
  known question may still receive that question's answer. The guard uses
  confidence, cosine similarity, word coverage, and strict thresholds for
  unknown or uncovered words; two adversarial cases in `data/eval.txt` (an
  unknown modifier such as "neighbor" and an underspecified "president"
  question) still pass, while one held-out paraphrase (`How many days...`)
  falls back. `--explain` shows confidence, similarity, coverage, the closest
  training question, and unknown words.
- The model is retrained from scratch on every start. This is fast for the
  bundled knowledge base (about a second in release mode).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
