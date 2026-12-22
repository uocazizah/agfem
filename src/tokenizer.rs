pub const STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being", "what", "who",
    "whom", "whose", "where", "when", "why", "how", "which", "do", "does", "did", "i", "you", "me",
    "my", "your", "we", "our", "us", "it", "its", "this", "that", "these", "those", "of", "to",
    "in", "on", "at", "for", "with", "about", "from", "by", "as", "and", "or", "but", "can",
    "could", "will", "would", "should", "shall", "may", "might", "please", "tell", "explain", "s",
    "t",
];

pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty() && !STOPWORDS.contains(token))
        .map(str::to_string)
        .collect()
}
