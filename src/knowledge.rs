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
            return Err(format!("baris {line_no}: tanda '|' tidak ditemukan"));
        };
        let question = question.trim();
        let answer = answer.trim();
        if question.is_empty() {
            return Err(format!("baris {line_no}: pertanyaan kosong"));
        }
        if answer.is_empty() {
            return Err(format!("baris {line_no}: jawaban kosong"));
        }
        pairs.push(QaPair {
            question: question.to_string(),
            answer: answer.to_string(),
        });
    }
    Ok(pairs)
}

pub fn embedded() -> Vec<QaPair> {
    parse(include_str!("../data/knowledge.txt"))
        .expect("data/knowledge.txt bawaan tidak valid")
}
