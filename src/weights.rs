use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::model::{QaModel, Sample};

const MAGIC: &[u8; 9] = b"HANAAMOET";
const VERSION: u32 = 3;
const MAX_ENTRIES: u32 = 1_000_000;

fn invalid(reason: impl AsRef<str>) -> String {
    format!("invalid weights file: {}", reason.as_ref())
}

pub fn save_model(model: &QaModel, path: &Path) -> Result<(), String> {
    if model.vocab.is_empty() || model.answers.is_empty() || model.b1.is_empty() {
        return Err(format!("cannot save empty model to {}", path.display()));
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    push_u32(&mut buf, VERSION);
    push_u32(&mut buf, to_u32(model.vocab.len(), "vocabulary size")?);
    for word in &model.vocab {
        push_str(&mut buf, word)?;
    }
    push_u32(&mut buf, to_u32(model.answers.len(), "answer count")?);
    for answer in &model.answers {
        push_str(&mut buf, answer)?;
    }
    push_u32(&mut buf, to_u32(model.b1.len(), "hidden size")?);
    if model.idf.len() != model.vocab.len() {
        return Err(format!(
            "cannot save weights: idf length mismatch for {}",
            path.display()
        ));
    }
    push_floats(&mut buf, &model.idf);
    push_floats(&mut buf, &model.w1);
    push_floats(&mut buf, &model.b1);
    push_floats(&mut buf, &model.w2);
    push_floats(&mut buf, &model.b2);
    push_f32(&mut buf, model.train_loss);
    push_f32(&mut buf, model.train_accuracy);
    push_u32(&mut buf, to_u32(model.samples.len(), "sample count")?);
    for sample in &model.samples {
        if sample.answer_index >= model.answers.len() {
            return Err(format!(
                "cannot save weights: sample answer index out of range for {}",
                path.display()
            ));
        }
        push_str(&mut buf, &sample.question)?;
        push_u32(&mut buf, to_u32(sample.answer_index, "answer index")?);
        push_u32(&mut buf, to_u32(sample.features.len(), "feature count")?);
        for &(idx, value) in &sample.features {
            if idx >= model.vocab.len() {
                return Err(format!(
                    "cannot save weights: sample feature index out of range for {}",
                    path.display()
                ));
            }
            push_u32(&mut buf, to_u32(idx, "feature index")?);
            push_f32(&mut buf, value);
        }
    }

    fs::write(path, &buf).map_err(|err| format!("cannot write {}: {err}", path.display()))
}

pub fn load_model(path: &Path) -> Result<QaModel, String> {
    let bytes = fs::read(path).map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    let mut reader = Reader::new(&bytes);

    if reader.take(MAGIC.len())? != MAGIC {
        return Err(invalid("bad magic"));
    }
    let version = reader.u32()?;
    if version != VERSION {
        return Err(invalid(format!("unsupported version {version}")));
    }

    let vocab_count = reader.count()?;
    reader.ensure_entries(vocab_count)?;
    let mut vocab = Vec::with_capacity(vocab_count);
    let mut vocab_index = HashMap::with_capacity(vocab_count);
    for _ in 0..vocab_count {
        let word = reader.string()?;
        if vocab_index.insert(word.clone(), vocab.len()).is_some() {
            return Err(invalid("duplicate vocabulary word"));
        }
        vocab.push(word);
    }

    let answer_count = reader.count()?;
    reader.ensure_entries(answer_count)?;
    let mut answers = Vec::with_capacity(answer_count);
    for _ in 0..answer_count {
        answers.push(reader.string()?);
    }

    let hidden = reader.count()?;
    if vocab_count == 0 || answer_count == 0 || hidden == 0 {
        return Err(invalid("empty model dimensions"));
    }

    let w1_len = vocab_count
        .checked_mul(hidden)
        .ok_or_else(|| invalid("matrix size overflow"))?;
    let w2_len = answer_count
        .checked_mul(hidden)
        .ok_or_else(|| invalid("matrix size overflow"))?;

    let idf = reader.floats(vocab_count)?;
    let w1 = reader.floats(w1_len)?;
    let b1 = reader.floats(hidden)?;
    let w2 = reader.floats(w2_len)?;
    let b2 = reader.floats(answer_count)?;
    let train_loss = reader.f32()?;
    let train_accuracy = reader.f32()?;

    let sample_count = reader.count()?;
    let min_sample_bytes = sample_count
        .checked_mul(12)
        .ok_or_else(|| invalid("unexpected end of file"))?;
    reader.ensure_bytes(min_sample_bytes)?;
    let mut samples = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let question = reader.string()?;
        let answer_index = reader.u32()? as usize;
        if answer_index >= answer_count {
            return Err(invalid("sample answer index out of range"));
        }
        let active_count = reader.count()?;
        reader.ensure_pairs(active_count)?;
        let mut features = Vec::with_capacity(active_count);
        for _ in 0..active_count {
            let idx = reader.u32()? as usize;
            if idx >= vocab_count {
                return Err(invalid("sample feature index out of range"));
            }
            let value = reader.f32()?;
            features.push((idx, value));
        }
        samples.push(Sample {
            question,
            answer_index,
            features,
        });
    }

    if reader.remaining() != 0 {
        return Err(invalid("trailing data"));
    }

    Ok(QaModel {
        vocab,
        vocab_index,
        idf,
        answers,
        samples,
        w1,
        b1,
        w2,
        b2,
        train_loss,
        train_accuracy,
    })
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(invalid("unexpected end of file"));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn count(&mut self) -> Result<usize, String> {
        let n = self.u32()?;
        if n > MAX_ENTRIES {
            return Err(invalid(format!("entry count {n} exceeds limit")));
        }
        Ok(n as usize)
    }

    fn ensure_bytes(&self, needed: usize) -> Result<(), String> {
        if self.remaining() < needed {
            return Err(invalid("unexpected end of file"));
        }
        Ok(())
    }

    fn ensure_entries(&self, count: usize) -> Result<(), String> {
        let needed = count
            .checked_mul(4)
            .ok_or_else(|| invalid("unexpected end of file"))?;
        self.ensure_bytes(needed)
    }

    fn ensure_pairs(&self, count: usize) -> Result<(), String> {
        let needed = count
            .checked_mul(8)
            .ok_or_else(|| invalid("unexpected end of file"))?;
        self.ensure_bytes(needed)
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.count()?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| invalid("invalid UTF-8 string"))
    }

    fn floats(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let needed = count
            .checked_mul(4)
            .ok_or_else(|| invalid("unexpected end of file"))?;
        if self.remaining() < needed {
            return Err(invalid("unexpected end of file"));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.f32()?);
        }
        Ok(out)
    }
}

fn to_u32(value: usize, what: &str) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("cannot save weights: {what} exceeds u32 limit"))
}

fn push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, value: f32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, value: &str) -> Result<(), String> {
    push_u32(buf, to_u32(value.len(), "string length")?);
    buf.extend_from_slice(value.as_bytes());
    Ok(())
}

fn push_floats(buf: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        push_f32(buf, *value);
    }
}

#[cfg(test)]
mod tests {
    use super::to_u32;

    #[test]
    fn to_u32_rejects_overflow() {
        assert_eq!(to_u32(42, "value").unwrap(), 42);
        let err = to_u32(usize::MAX, "value").unwrap_err();
        assert!(err.contains("exceeds u32 limit"), "error: {err}");
    }

    #[test]
    fn save_rejects_idf_length_mismatch() {
        let mut model = crate::model::QaModel::train(&[crate::knowledge::QaPair {
            question: "crimson apple".into(),
            answer: "apple fruit".into(),
        }]);
        model.idf.pop();
        let path =
            std::env::temp_dir().join(format!("hanaamoet_idf_mismatch_{}.bin", std::process::id()));
        let err = super::save_model(&model, &path).unwrap_err();
        assert!(err.contains("idf length mismatch"), "error: {err}");
        assert!(!path.exists());
    }
}
