use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaPair {
    pub question: String,
    pub answer: String,
}

pub fn parse(input: &str) -> Result<Vec<QaPair>, String> {
    let mut pairs = Vec::new();
    for (index, raw_line) in input.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((question, answer)) = line.split_once('|') else {
            return Err(format!("line {line_no}: missing '|' separator"));
        };
        let question = question.trim();
        let answer = answer.trim();
        if question.is_empty() {
            return Err(format!("line {line_no}: empty question"));
        }
        if answer.is_empty() {
            return Err(format!("line {line_no}: empty answer"));
        }
        pairs.push(QaPair {
            question: question.to_string(),
            answer: answer.to_string(),
        });
    }
    Ok(pairs)
}

pub fn load(path: &Path) -> Result<Vec<QaPair>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    parse(&text).map_err(|err| format!("{}: {err}", path.display()))
}

pub fn embedded() -> Vec<QaPair> {
    parse(include_str!("../data/knowledge.txt"))
        .expect("built-in data/knowledge.txt is invalid")
}
