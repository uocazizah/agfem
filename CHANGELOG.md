# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-25

### Fixed

- `QaModel::predict_proba` now applies the same retrieval reranking blend as
  `predict`/`explain` instead of returning the raw MLP argmax.
- `--explain` labels the parameter line as `active/total parameters:` so the
  value is unambiguous.
- Removed a duplicate knowledge-base test and refreshed README examples and
  metrics for the expanded corpus.

## [0.2.0] - 2026-12-25

### Added

- Expanded the embedded knowledge base to 172 pairs across 43 answer classes and
  the eval set to 73 cases with 32 fallback cases; corpus tests guard against
  conflicting answers and train/eval overlap.
- Deterministic stratified train/validation split (`dataset::split_pairs`).
- `EvalReport` now tracks per-answer accuracy, false-answer rate, and fallback
  recall; `--eval` prints the new metrics and the worst answer class.
- Expanded the knowledge base to 258 pairs with additional paraphrase
  diversity per answer class, plus new computing, geography, health,
  and calendar sections.
- Added `QaModel::retrieve` and a retrieval + reranking blend over the top-3
  nearest training questions.
- `--explain` now reports `active parameters: <used> / <total>` for the
  prediction.
- `examples/check_kb.rs` audits the knowledge base for conflicting or
  single-question answer classes.
- Validation-based early stopping (`QaModel::train_with_validation`) with
  best-weight restore and patience.
- Top-1 vs top-2 probability margin guard in predictions.
- Word-bigram features (`b:<first>_<second>`) and a conservative English
  stemmer in the tokenizer.
- Out-of-domain guard: unknown-word detection with typo tolerance, two-way
  word-coverage check against the closest training question, and stricter
  confidence/similarity thresholds when a question contains unknown or
  uncovered words.
- `--explain` now also prints `coverage:` and `unknown words:`.

### Changed

- Retuned the MLP to 32 hidden units, learning rate 0.05, 100 max epochs, and
  0.01 loss tolerance to keep startup training fast on the larger corpus.
- Character 3-gram features are scaled down (0.3) relative to whole-word
  features, and near-typo query tokens also activate their matched vocabulary
  word feature.
- Upgraded the weight format to version 5; version 1/2/3/4 files are rejected
  and must be regenerated.

## [0.1.0] - 2026-12-22

### Added

- Tiny pure-Rust question-answering model **Agfem** (`agfem`) (text in, text out) with
  an embedded `question | answer` knowledge base (`data/knowledge.txt`), word +
  character 3-gram TF-IDF features, an `V -> 128 -> K` MLP trained with Adam
  and L2 regularization, and a confidence fallback threshold of 0.5.
- CLI modes: one-shot questions, interactive mode, `--train`, and `--help`.
- External knowledge files (`--knowledge <path>`), binary weight saving
  (`--save-weights <path>`), and weight loading (`--load-weights <path>`) using
  a self-contained weight format (version 3: vocabulary, IDF table, weights,
  and training samples).
- Cosine-similarity fallback guard (threshold 0.25) and `--explain` output
  showing confidence, similarity, and the closest training question.
- English tokenizer and knowledge base with deterministic training (fixed seed).
- GitHub Actions CI that checks formatting and clippy, runs tests, builds the
  release binary, trains the model, smoke-tests the weights, uploads weight and
  binary artifacts, and publishes GitHub Releases on `v*` tags.
- Unit, integration, and CLI test suites.
- MIT OR Apache-2.0 dual license and English README.

### Changed

- Switched the model language to English and expanded the built-in knowledge
  base to 36 question/answer pairs.
- Replaced binary bag-of-words features with word + character 3-gram TF-IDF
  features and replaced SGD with momentum with Adam and L2 regularization.
- Upgraded the weight format to version 3; older weight files are rejected and
  must be regenerated.

### Fixed

- Fixed the RNG range so ReLU units are not all dead at initialization.
- Checked remaining bytes before allocating weight entries when loading
  untrusted files.
- Rejected empty models on save and option-like flag values with clear errors.
