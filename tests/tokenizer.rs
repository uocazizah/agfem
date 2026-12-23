use agfem::tokenizer::tokenize;

#[test]
fn lowers_and_splits_on_non_alphanumeric() {
    assert_eq!(tokenize("What is AGFEM?!"), vec!["agfem"]);
}

#[test]
fn keeps_numbers_and_unicode_letters() {
    assert_eq!(tokenize("2 + 2 = 4"), vec!["2", "2", "4"]);
    assert_eq!(tokenize("Café!"), vec!["café"]);
}

#[test]
fn drops_stopwords_and_empty_input() {
    assert!(tokenize("").is_empty());
    assert!(tokenize("the and is of to").is_empty());
}

#[test]
fn stems_common_inflections() {
    assert_eq!(tokenize("provinces"), vec!["provinc"]);
    assert_eq!(tokenize("cities"), vec!["city"]);
    assert_eq!(tokenize("islands"), vec!["island"]);
    assert_eq!(tokenize("running"), vec!["runn"]);
}
