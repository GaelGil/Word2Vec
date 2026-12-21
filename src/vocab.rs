use std::collections::HashMap;
use std::path::Path;

#[derive(Clone)]
pub struct Vocab {
    // The vocab for our corpus
    // word_to_id: dictionary for word to id {"str": id}
    // id_to_word: map a integer to a word id_to_word[id] = "str"
    // word_counts: word counts [word0_freq, word1_freq, ...]
    word_to_id: HashMap<String, u32>,
    id_to_word: Vec<String>,
    word_counts: Vec<u64>,
}

impl Vocab {
    pub fn new() -> Self {
        // define and return a empty vocab
        return Self {
            word_to_id: HashMap::new(),
            id_to_word: Vec::new(),
            word_counts: Vec::new(),
        };
    }

    pub fn build_from_tokens(&self, tokens: &[String], min_count: u32) -> Self {
        // hold word counts
        let mut word_counts: HashMap<String, u64> = HashMap::new();
        // count words
        for token in tokens {
            *word_counts.entry(token.clone()).or_insert(0) += 1;
        }

        // remove words whos word count is below min_count
        word_counts.retain(|_, count| *count >= min_count as u64);

        // create empty vocab
        let mut vocab = Self::new();
        // add unk token to vocab
        vocab.word_to_id.insert("<unk>".to_string(), 0);
        // add string to map integer to unk
        vocab.id_to_word.push("<unk>".to_string());
        // add [0] for unk frequency
        vocab.word_counts.push(0);

        for (word, count) in word_counts {
            let id = vocab.id_to_word.len() as u32;
            // add token to vocab
            vocab.word_to_id.insert(word.clone(), id);
            // add string to map integer
            vocab.id_to_word.push(word.clone());
            // add token count
            vocab.word_counts.push(count);
        }

        vocab
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        return text
            .to_lowercase()
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
    }

    pub fn get_id(&self, word: &str) -> u32 {
        // get the id of a word
        self.word_to_id.get(word).copied().unwrap_or(0)
    }

    pub fn get_word(&self, id: u32) -> &str {
        // get word from id
        return self
            .id_to_word
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("<unk>");
    }

    pub fn word_count(&self, word: &str) -> Option<u64> {
        self.word_to_id
            .get(word)
            .map(|&id| self.word_counts[id as usize])
    }

    pub fn size(&self) -> usize {
        self.id_to_word.len()
    }

    pub fn total_words(&self) -> u64 {
        self.word_counts.iter().sum()
    }
}
