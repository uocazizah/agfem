use std::collections::BTreeMap;

use crate::model::QaModel;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expected {
    Answer(String),
    Fallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalCase {
    pub question: String,
    pub expected: Expected,
}

impl Expected {
    pub fn display(&self) -> &str {
        match self {
            Expected::Answer(answer) => answer,
            Expected::Fallback => "@fallback",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    FalseAnswer,
    OverFallback,
    WrongAnswer,
}

impl FailureKind {
    pub fn label(self) -> &'static str {
        match self {
            FailureKind::FalseAnswer => "false answer",
            FailureKind::OverFallback => "over-fallback",
            FailureKind::WrongAnswer => "wrong answer",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Failure {
    pub question: String,
    pub expected: String,
    pub actual: String,
    pub kind: FailureKind,
    pub confidence: f32,
    pub similarity: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ClassStats {
    pub total: usize,
    pub correct: usize,
}

#[derive(Debug, Default)]
pub struct EvalReport {
    pub total: usize,
    pub correct: usize,
    pub false_answers: usize,
    pub over_fallbacks: usize,
    pub wrong_answers: usize,
    pub expected_fallbacks: usize,
    pub predicted_fallbacks: usize,
    pub per_answer: BTreeMap<String, ClassStats>,
    pub failures: Vec<Failure>,
}

impl EvalReport {
    pub fn accuracy(&self) -> f32 {
        if self.total == 0 {
            return 0.0;
        }
        self.correct as f32 / self.total as f32
    }

    pub fn false_answer_rate(&self) -> f32 {
        if self.total == 0 {
            return 0.0;
        }
        self.false_answers as f32 / self.total as f32
    }

    pub fn fallback_recall(&self) -> f32 {
        if self.expected_fallbacks == 0 {
            return 0.0;
        }
        let correct_fallbacks = self.expected_fallbacks - self.false_answers;
        correct_fallbacks as f32 / self.expected_fallbacks as f32
    }
}

pub fn parse(input: &str) -> Result<Vec<EvalCase>, String> {
    let mut cases = Vec::new();
    for (index, raw_line) in input.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((question, expected)) = line.split_once('|') else {
            return Err(format!("line {line_no}: missing '|' separator"));
        };
        let question = question.trim();
        let expected = expected.trim();
        if question.is_empty() {
            return Err(format!("line {line_no}: empty question"));
        }
        if expected.is_empty() {
            return Err(format!("line {line_no}: empty expected answer"));
        }
        let expected = if expected == "@fallback" {
            Expected::Fallback
        } else {
            Expected::Answer(expected.to_string())
        };
        cases.push(EvalCase {
            question: question.to_string(),
            expected,
        });
    }
    Ok(cases)
}

pub fn embedded() -> Vec<EvalCase> {
    parse(include_str!("../data/eval.txt")).expect("built-in data/eval.txt is invalid")
}

pub fn evaluate(model: &QaModel, cases: &[EvalCase]) -> EvalReport {
    let mut report = EvalReport {
        total: cases.len(),
        ..EvalReport::default()
    };
    for case in cases {
        let prediction = model.explain(&case.question);
        if case.expected == Expected::Fallback {
            report.expected_fallbacks += 1;
        }
        if prediction.used_fallback {
            report.predicted_fallbacks += 1;
        }
        let kind = match &case.expected {
            Expected::Fallback => {
                if prediction.used_fallback {
                    None
                } else {
                    Some(FailureKind::FalseAnswer)
                }
            }
            Expected::Answer(expected) => {
                let stats = report.per_answer.entry(expected.clone()).or_default();
                stats.total += 1;
                if prediction.used_fallback {
                    Some(FailureKind::OverFallback)
                } else if prediction.answer == expected {
                    stats.correct += 1;
                    None
                } else {
                    Some(FailureKind::WrongAnswer)
                }
            }
        };
        match kind {
            None => report.correct += 1,
            Some(kind) => {
                match kind {
                    FailureKind::FalseAnswer => report.false_answers += 1,
                    FailureKind::OverFallback => report.over_fallbacks += 1,
                    FailureKind::WrongAnswer => report.wrong_answers += 1,
                }
                report.failures.push(Failure {
                    question: case.question.clone(),
                    expected: case.expected.display().to_string(),
                    actual: prediction.answer.to_string(),
                    kind,
                    confidence: prediction.confidence,
                    similarity: prediction.similarity,
                });
            }
        }
    }
    report
}
