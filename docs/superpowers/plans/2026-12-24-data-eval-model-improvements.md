# Data, Evaluation, and Model Improvements Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grow Agfem's knowledge base, make its evaluation honest and measurable, and add word-order and word-variant features to the model.

**Architecture:** Three sequential phases on the existing std-only Rust crate: (1) expand and validate the embedded corpora, (2) add a deterministic stratified train/validation split plus richer metrics and a held-out quality gate, (3) strengthen the bag-of-features model with word bigrams and a conservative English stemmer, bumping the weights format version.

**Tech Stack:** Rust edition 2024, std only (no dependencies), existing `QaModel`/`EvalReport` tests.

**Spec:** No separate spec; this plan implements items 1–3 of the review in the conversation dated 2026-12-24.

## Global Constraints

- No third-party crates; `std` only (see `Cargo.toml`).
- Training and prediction must stay deterministic (fixed `SEED = 42`, sorted vocabulary).
- Keep the `question | answer` and `question | expected/@fallback` file formats unchanged.
- Existing CLI modes and flags (`--train`, `--eval`, `--explain`, `--knowledge`, `--save-weights`, `--load-weights`) must keep working.
- Training on the bundled knowledge base must remain under 5 seconds.

## Review Focus

- A training question appears twice with different answers → reject via test in Task 1.
- An eval question duplicates a training question (inflating scores) → reject via test in Task 1.
- Single-token question produces no bigram features and must still predict → test in Task 5.
- Tiny validation fraction or single-sample answer class produces empty training split for a class → test in Task 2.
- False answers vs wrong answers vs over-fallbacks are counted correctly → test in Task 3.

---

## Phase A — Data (Item 1)

### Task 1: Expand and validate the embedded corpora

**Files:**
- Modify: `data/knowledge.txt`
- Modify: `data/eval.txt`
- Test: `tests/knowledge.rs`
- Test: `tests/eval.rs`

**Interfaces:**
- Consumes: existing `knowledge::parse` and `eval::parse` (`question | answer`, `@fallback`).
- Produces: expanded `data/knowledge.txt` (≥120 pairs, ≥20 distinct answer strings, ≥2 questions per answer) and `data/eval.txt` (≥60 cases, ≥20 `@fallback` cases), with no eval question identical to a training question.

- [ ] **Step 1: Write the failing corpus tests**

In `tests/knowledge.rs`, replace `embedded_knowledge_covers_spec_content`'s upper bound and add:

```rust
#[test]
fn embedded_knowledge_is_large_and_consistent() {
    let pairs = embedded();
    assert!(pairs.len() >= 120, "number of pairs: {}", pairs.len());
    let mut answers: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut seen: std::collections::HashMap<String, &str> = std::collections::HashMap::new();
    for p in &pairs {
        *answers.entry(p.answer.as_str()).or_default() += 1;
        let key = p.question.trim().to_lowercase();
        if let Some(prev) = seen.insert(key, p.answer.as_str()) {
            assert_eq!(prev, p.answer, "conflicting answers for {:?}", p.question);
        }
    }
    assert!(answers.len() >= 20, "answer classes: {}", answers.len());
    assert!(
        answers.values().all(|&count| count >= 2),
        "every answer class needs at least two questions"
    );
}
```

In `tests/eval.rs`, add:

```rust
#[test]
fn embedded_eval_is_large_and_disjoint_from_training() {
    let eval_cases = embedded();
    let train = embedded_knowledge();
    assert!(eval_cases.len() >= 60, "eval cases: {}", eval_cases.len());
    assert!(
        eval_cases
            .iter()
            .filter(|c| c.expected == Expected::Fallback)
            .count()
            >= 20
    );
    let train_questions: std::collections::HashSet<String> = train
        .iter()
        .map(|p| p.question.trim().to_lowercase())
        .collect();
    for case in &eval_cases {
        assert!(
            !train_questions.contains(&case.question.trim().to_lowercase()),
            "eval case overlaps training: {:?}",
            case.question
        );
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test knowledge --test eval`
Expected: FAIL on pair count, eval count, and overlap assertions.

- [ ] **Step 3: Expand `data/knowledge.txt`**

Keep existing entries, then add new topics (geography, history, science, programming, Agfem self-knowledge) until the corpus has ≥120 pairs, ≥20 distinct answers, and ≥2 paraphrases per answer. Do not reuse an existing answer text for a new fact. Then expand `data/eval.txt` to ≥60 cases: add ~20 new held-out paraphrases/typos of training facts, plus ≥20 `@fallback` adversarial cases (unknown entity, wrong country, unanswerable modifier, off-topic). Ensure no eval question text matches any training question.

Update the old test `embedded_knowledge_covers_spec_content` to assert `pairs.len() >= 120` and remove the `<= 40` upper bound.

- [ ] **Step 4: Run the corpus and parser tests**

Run: `cargo test --test knowledge --test eval`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add data/knowledge.txt data/eval.txt tests/knowledge.rs tests/eval.rs
git commit -m "expand knowledge and eval corpora with consistency checks"
```

---

## Phase B — Evaluation (Item 2)

### Task 2: Deterministic stratified train/validation split

**Files:**
- Create: `src/dataset.rs`
- Modify: `src/lib.rs` (add `pub mod dataset;`)
- Test: `tests/dataset.rs`

**Interfaces:**
- Consumes: `crate::knowledge::QaPair { question: String, answer: String }`.
- Produces: `dataset::split_pairs(pairs: &[QaPair], seed: u64, validation_fraction: f32) -> (Vec<QaPair>, Vec<QaPair>)` returning `(train, validation)`.

- [ ] **Step 1: Write the failing tests in `tests/dataset.rs`**

```rust
use agfem::dataset::split_pairs;
use agfem::knowledge::{QaPair, embedded};

fn pair(q: &str, a: &str) -> QaPair {
    QaPair { question: q.into(), answer: a.into() }
}

#[test]
fn split_is_deterministic_disjoint_and_complete() {
    let pairs = embedded();
    let (train, val) = split_pairs(&pairs, 7, 0.2);
    let (train2, val2) = split_pairs(&pairs, 7, 0.2);
    assert_eq!(train.len(), train2.len());
    assert_eq!(val.len(), val2.len());
    assert_eq!(train.len() + val.len(), pairs.len());
    assert!(!val.is_empty());
    let train_q: std::collections::HashSet<_> = train.iter().map(|p| &p.question).collect();
    assert!(val.iter().all(|p| !train_q.contains(&p.question)));
}

#[test]
fn every_answer_class_keeps_a_training_example() {
    let pairs = embedded();
    let (train, _) = split_pairs(&pairs, 42, 0.5);
    let train_answers: std::collections::HashSet<_> = train.iter().map(|p| &p.answer).collect();
    for p in &pairs {
        assert!(train_answers.contains(&p.answer), "class lost from train: {}", p.answer);
    }
}

#[test]
fn tiny_inputs_do_not_panic() {
    let (train, val) = split_pairs(&[pair("a", "x")], 1, 0.5);
    assert_eq!(train.len(), 1);
    assert!(val.is_empty());
    let (train, val) = split_pairs(&[], 1, 0.2);
    assert!(train.is_empty() && val.is_empty());
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test dataset`
Expected: FAIL — module `dataset` does not exist.

- [ ] **Step 3: Implement `src/dataset.rs`**

Group pairs by answer, sort groups by answer so iteration is deterministic, and within each group sort by question then assign using a fixed-seed LCG (`state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)`); move a pair to validation when the generated value is below `validation_fraction` and the class has at least two remaining pairs so every class keeps one training example. Keep the original input order in the returned vectors, or sort by question for stability (tests only require determinism). Register `pub mod dataset;` in `src/lib.rs`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test dataset`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dataset.rs src/lib.rs tests/dataset.rs
git commit -m "add deterministic stratified train/validation split"
```

### Task 3: Richer evaluation metrics

**Files:**
- Modify: `src/eval.rs`
- Test: `tests/eval.rs`

**Interfaces:**
- Extends `EvalReport` with:
  - `pub per_answer: std::collections::BTreeMap<String, ClassStats>`
  - `pub struct ClassStats { pub total: usize, pub correct: usize }`
  - `pub expected_fallbacks: usize`
  - `pub predicted_fallbacks: usize`
  - `EvalReport::false_answer_rate(&self) -> f32`
  - `EvalReport::fallback_recall(&self) -> f32`

- [ ] **Step 1: Write the failing test in `tests/eval.rs`**

```rust
#[test]
fn report_tracks_per_answer_and_fallback_rates() {
    let pairs = vec![agfem::knowledge::QaPair {
        question: "crimson apple".into(),
        answer: "apple fruit".into(),
    }];
    let model = QaModel::train(&pairs);
    let cases = parse(
        "\
crimson apple | apple fruit
crimson apple | banana fruit
zzz yyy | @fallback
crimson apple | @fallback
",
    )
    .unwrap();
    let report = evaluate(&model, &cases);
    assert_eq!(report.expected_fallbacks, 2);
    assert_eq!(report.predicted_fallbacks, 1);
    assert_eq!(report.fallback_recall(), 0.5);
    assert!((report.false_answer_rate() - 0.25).abs() < 1e-6);
    let stats = report.per_answer.get("apple fruit").expect("class present");
    assert_eq!(stats.total, 1);
    assert_eq!(stats.correct, 1);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test eval report_tracks_per_answer_and_fallback_rates`
Expected: FAIL — missing fields/methods.

- [ ] **Step 3: Implement the fields and counters in `src/eval.rs`**

In `evaluate`, increment `expected_fallbacks` for `Expected::Fallback` cases and `predicted_fallbacks` when `prediction.used_fallback`; for `Expected::Answer(expected)` update `per_answer.entry(expected.clone())` with `total += 1` and `correct += 1` when matched. `false_answer_rate` returns `false_answers as f32 / total as f32` (0.0 when total is 0); `fallback_recall` returns `correct_fallbacks / expected_fallbacks` (0.0 when none expected), where correct fallbacks are expected-fallback cases that actually fell back.

- [ ] **Step 4: Run the full eval test file**

Run: `cargo test --test eval`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/eval.rs tests/eval.rs
git commit -m "add per-class and fallback metrics to evaluation report"
```

### Task 4: Held-out quality gate and richer `--eval` output

**Files:**
- Modify: `tests/eval.rs`
- Modify: `src/main.rs`
- Test: `tests/cli.rs`

**Interfaces:**
- Consumes: `dataset::split_pairs`, extended `EvalReport`.
- Produces: a held-out quality-gate test that trains only on the training split and asserts on the validation split; `--eval` prints false-answer rate, fallback recall, and worst per-answer accuracy.

- [ ] **Step 1: Write the failing tests**

In `tests/eval.rs` add:

```rust
#[test]
fn held_out_validation_quality_gate() {
    let (train, val) = agfem::dataset::split_pairs(&embedded_knowledge(), 42, 0.25);
    let model = QaModel::train(&train);
    let cases: Vec<_> = val
        .iter()
        .map(|p| agfem::eval::EvalCase {
            question: p.question.clone(),
            expected: Expected::Answer(p.answer.clone()),
        })
        .collect();
    let report = evaluate(&model, &cases);
    assert!(report.false_answers == 0, "false answers: {:#?}", report.failures);
    assert!(report.accuracy() >= 0.7, "held-out accuracy: {:.3}", report.accuracy());
}
```

In `tests/cli.rs`, extend `eval_flag_prints_report_and_rejects_other_arguments` to assert stdout contains `"false-answer rate:"` and `"fallback recall:"`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test eval held_out_validation_quality_gate --test cli`
Expected: FAIL (missing output lines; gate may fail before model tuning in Task 7).

- [ ] **Step 3: Update `--eval` output in `src/main.rs`**

After the existing counters, print:

```text
False-answer rate: 0.0%
Fallback recall: 100.0%
```

and, when `report.per_answer` is non-empty, the per-answer line with the lowest `correct / total` ratio (ties broken by answer text).

- [ ] **Step 4: Run tests**

Run: `cargo test --test cli eval_flag_prints_report_and_rejects_other_arguments`
Expected: PASS. The held-out gate may still fail until Task 7; record its current numbers and leave it failing only if unavoidable — otherwise adjust splits/thresholds in Task 7.

- [ ] **Step 5: Commit**

```bash
git add src/main.rs tests/cli.rs tests/eval.rs
git commit -m "report richer eval metrics and add held-out quality gate"
```

---

## Phase C — Model (Item 3)

### Task 5: Word-bigram features

**Files:**
- Modify: `src/model.rs`
- Modify: `src/weights.rs`
- Modify: `tests/cli.rs`
- Modify: `tests/weights.rs`
- Test: `tests/model.rs`

**Interfaces:**
- `extract_features` emits `b:<first>_<second>` for each adjacent pair of content tokens.
- New constant `BIGRAM_WEIGHT: f32 = 0.5` used in `feature_value`.
- `weights::VERSION` becomes `5`.

- [ ] **Step 1: Write the failing test in `tests/model.rs`**

```rust
#[test]
fn word_bigrams_distinguish_word_order() {
    let pairs = vec![
        QaPair { question: "man bites dog".into(), answer: "A dog is bitten.".into() },
        QaPair { question: "dog bites man".into(), answer: "A man is bitten.".into() },
    ];
    let model = QaModel::train(&pairs);
    assert_eq!(model.predict("man bites dog"), "A dog is bitten.");
    assert_eq!(model.predict("dog bites man"), "A man is bitten.");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test model word_bigrams_distinguish_word_order`
Expected: FAIL — the two reversed inputs predict the same answer without bigrams.

- [ ] **Step 3: Implement bigrams and bump weight version**

In `extract_features`, collect `let tokens = tokenize(text);`, then for each token push `w:` and char trigrams as before, and for each `pair in tokens.windows(2)` push `format!("b:{}_{}", pair[0], pair[1])`. In `feature_value`, return `idf * BIGRAM_WEIGHT` for `b:` features, `idf` for `w:`, and `idf * CHAR_WEIGHT` otherwise. Change `VERSION` to `5` in `src/weights.rs`. Update `tests/cli.rs`'s hand-built weight buffer at the version offset to `5u32`, and add a `tests/weights.rs` assertion that a version-4 file is rejected with `"unsupported version 4"` (mirroring the existing version-1/2/3 tests).

- [ ] **Step 4: Run tests**

Run: `cargo test --test model --test weights --test cli`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model.rs src/weights.rs tests/model.rs tests/weights.rs tests/cli.rs
git commit -m "add word-bigram features and bump weights version"
```

### Task 6: Conservative English stemmer

**Files:**
- Modify: `src/tokenizer.rs`
- Test: `tests/tokenizer.rs`
- Test: `tests/model.rs`

**Interfaces:**
- `tokenizer::tokenize` applies suffix stripping before returning tokens, so training and prediction share it automatically.
- Rules (applied to tokens of length ≥ 4, stop stem length 3): `ies` → `y`, `es` → drop `es`, `s` (not `ss`) → drop `s`, `ing` → drop `ing`, `ed` → drop `ed`.

- [ ] **Step 1: Write the failing tests**

In `tests/tokenizer.rs`:

```rust
#[test]
fn stems_common_inflections() {
    assert_eq!(tokenize("provinces"), vec!["provinc"]);
    assert_eq!(tokenize("cities"), vec!["city"]);
    assert_eq!(tokenize("islands"), vec!["island"]);
    assert_eq!(tokenize("running"), vec!["runn"]);
}
```

In `tests/model.rs`:

```rust
#[test]
fn word_variants_match_after_stemming() {
    let model = QaModel::train(&embedded());
    assert!(model.predict("How many province does Indonesia have?").contains("38"));
}
```

(The second test already exists as part of `tolerates_typos_and_word_variants`; keep it and add the tokenizer assertions.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test tokenizer stems_common_inflections`
Expected: FAIL — tokens returned unstripped.

- [ ] **Step 3: Implement stemming in `src/tokenizer.rs`**

Add `fn stem(token: &str) -> String` with the rules above using byte-length checks on ASCII suffixes, and chain `.map(stem)` after stopword filtering in `tokenize`. Apply exactly the suffix list so the test expectations (`provinces` → `provinc`, `running` → `runn`) hold.

- [ ] **Step 4: Run tests**

Run: `cargo test --test tokenizer --test model`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/tokenizer.rs tests/tokenizer.rs tests/model.rs
git commit -m "add conservative English stemmer to tokenizer"
```

### Task 7: Retune thresholds and verify held-out quality gate

**Files:**
- Modify: `src/model.rs` (only the constants `CHAR_WEIGHT`, `BIGRAM_WEIGHT`, `MIN_SIMILARITY`, `STRICT_MIN_SIMILARITY`, `HIDDEN` if needed)
- Modify: `README.md`, `CHANGELOG.md`
- Test: `tests/eval.rs`, `tests/model.rs`, `tests/cli.rs`

**Interfaces:**
- Consumes: all prior tasks.
- Produces: all tests green, including `held_out_validation_quality_gate` and the existing `builtin_model_passes_eval_quality_gate`, with documented new feature set and weights version 5.

- [ ] **Step 1: Measure**

Run: `cargo run --release -- --eval` and `cargo test --test eval held_out_validation_quality_gate -- --nocapture`
Record accuracy, false-answer rate, over-fallback count, and any failing cases.

- [ ] **Step 2: Tune only if the gate fails**

If `held_out_validation_quality_gate` fails, adjust the feature weights/thresholds in the named constants (one change at a time), re-running the gate and the full `--eval` after each adjustment; do not weaken the gate assertions. If the gate already passes, skip changes.

- [ ] **Step 3: Update docs**

In `README.md`, mention word bigrams, stemming, the expanded corpus size, the held-out split, and the `EvalReport` metrics; bump the binary weights format description to version 5. Add a `CHANGELOG.md` entry under an unreleased/new version summarizing the data, evaluation, and model changes.

- [ ] **Step 4: Run the full verification**

Run: `cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --locked`
Expected: all checks and tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/model.rs README.md CHANGELOG.md
git commit -m "tune model thresholds, refresh docs, and verify quality gates"
```
