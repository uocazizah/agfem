use hanaamoet::tokenizer::tokenize;

#[test]
fn lowers_and_splits_on_non_alphanumeric() {
    assert_eq!(tokenize("Apa itu HANAAMOET?!"), vec!["hanaamoet"]);
}

#[test]
fn keeps_numbers_and_unicode_letters() {
    assert_eq!(tokenize("2 + 2 = 4"), vec!["2", "2", "4"]);
    assert_eq!(tokenize("Café!"), vec!["café"]);
}

#[test]
fn drops_stopwords_and_empty_input() {
    assert!(tokenize("").is_empty());
    assert!(tokenize("yang dan di ke itu ini").is_empty());
}
