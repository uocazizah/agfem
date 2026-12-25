use std::collections::HashMap;
fn main() {
    let content = std::fs::read_to_string("data/knowledge.txt").unwrap();
    let mut answers: HashMap<&str, usize> = HashMap::new();
    let mut seen: HashMap<String, &str> = HashMap::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.splitn(2, '|').collect();
        if parts.len() != 2 {
            continue;
        }
        let q = parts[0].trim();
        let a = parts[1].trim();
        *answers.entry(a).or_default() += 1;
        let key = q.to_lowercase();
        if let Some(prev) = seen.insert(key, a)
            && prev != a
        {
            println!("CONFLICT: {:?} -> {:?} vs {:?}", q, prev, a);
        }
    }
    for (a, count) in &answers {
        if *count < 2 {
            println!("SINGLETON ({}): {}", count, a);
        }
    }
    println!("Total answer classes: {}", answers.len());
    println!(
        "Classes with <2 questions: {}",
        answers.values().filter(|&&c| c < 2).count()
    );
}
