pub const STOPWORDS: &[&str] = &[
    "yang", "dan", "di", "ke", "dari", "itu", "ini", "apa", "apakah", "bagaimana", "saya",
    "aku", "kamu", "anda", "adalah", "untuk", "dengan", "pada", "dalam", "bisa", "tolong",
    "dong", "sih", "ya", "kak", "gimana", "tentang", "nih", "deh", "mana", "berapa",
    "jelaskan",
];

pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty() && !STOPWORDS.contains(token))
        .map(str::to_string)
        .collect()
}
