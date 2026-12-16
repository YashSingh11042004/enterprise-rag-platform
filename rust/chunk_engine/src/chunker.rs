//! Multiple chunking strategies: fixed-size, sentence-aware, paragraph, semantic.

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Chunk {
    pub index: usize,
    pub text: String,
    pub word_count: usize,
    pub char_count: usize,
    pub strategy: String,
    pub start_word: usize,
    pub end_word: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChunkStrategy {
    Fixed { size: usize, overlap: usize },
    Sentence { per_chunk: usize, overlap: usize },
    Paragraph { max_words: usize },
    Semantic { target_size: usize },
}

/// Maximum word overlap between pieces of an oversized paragraph.
const OVERSIZED_OVERLAP: usize = 50;

pub fn chunk_text(text: &str, strategy: &ChunkStrategy, min_words: usize) -> Vec<Chunk> {
    match strategy {
        ChunkStrategy::Fixed { size, overlap } => fixed_chunks(text, *size, *overlap, min_words),
        ChunkStrategy::Sentence { per_chunk, overlap } => sentence_chunks(text, *per_chunk, *overlap, min_words),
        ChunkStrategy::Paragraph { max_words } => paragraph_chunks(text, *max_words, min_words),
        ChunkStrategy::Semantic { target_size } => semantic_chunks(text, *target_size, min_words),
    }
}

fn fixed_chunks(text: &str, size: usize, overlap: usize, min_words: usize) -> Vec<Chunk> {
    // The window advances by size - overlap; it must be positive or the loop never ends.
    assert!(
        size >= 1 && overlap < size,
        "overlap must be smaller than size (got overlap={overlap}, size={size})"
    );
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut idx = 0usize;

    while start < words.len() {
        let end = (start + size).min(words.len());
        let slice = &words[start..end];
        if slice.len() >= min_words {
            let chunk_text = slice.join(" ");
            chunks.push(Chunk {
                index: idx,
                char_count: chunk_text.len(),
                word_count: slice.len(),
                text: chunk_text,
                strategy: "fixed".to_string(),
                start_word: start,
                end_word: end,
            });
            idx += 1;
        }
        if end == words.len() { break; }
        start += size.saturating_sub(overlap);
    }
    chunks
}

fn sentence_chunks(text: &str, per_chunk: usize, overlap: usize, min_words: usize) -> Vec<Chunk> {
    // The window advances by per_chunk - overlap; it must be positive or the loop never ends.
    assert!(
        per_chunk >= 1 && overlap < per_chunk,
        "overlap must be smaller than per_chunk (got overlap={overlap}, per_chunk={per_chunk})"
    );
    let sentences: Vec<String> = split_sentences(text);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut idx = 0usize;

    while start < sentences.len() {
        let end = (start + per_chunk).min(sentences.len());
        let group = sentences[start..end].join(" ");
        let word_count = group.split_whitespace().count();
        if word_count >= min_words {
            chunks.push(Chunk {
                index: idx,
                char_count: group.len(),
                word_count,
                text: group,
                strategy: "sentence".to_string(),
                start_word: start,
                end_word: end,
            });
            idx += 1;
        }
        if end == sentences.len() { break; }
        start += per_chunk.saturating_sub(overlap);
    }
    chunks
}

fn paragraph_chunks(text: &str, max_words: usize, min_words: usize) -> Vec<Chunk> {
    assert!(max_words >= 1, "max_words must be at least 1, got {max_words}");
    // The overlap must stay below max_words, or fixed_chunks never advances.
    let overlap = OVERSIZED_OVERLAP.min(max_words / 2);
    let mut chunks = Vec::new();
    let mut idx = 0usize;

    for para in text.split("\n\n") {
        let trimmed = para.trim();
        if trimmed.is_empty() { continue; }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        if words.len() < min_words { continue; }

        if words.len() <= max_words {
            chunks.push(Chunk {
                index: idx,
                char_count: trimmed.len(),
                word_count: words.len(),
                text: trimmed.to_string(),
                strategy: "paragraph".to_string(),
                start_word: 0,
                end_word: words.len(),
            });
            idx += 1;
        } else {
            // Split oversized paragraph with fixed chunking
            let sub = fixed_chunks(trimmed, max_words, overlap, min_words);
            for mut c in sub {
                c.index = idx;
                c.strategy = "paragraph_split".to_string();
                chunks.push(c);
                idx += 1;
            }
        }
    }
    chunks
}

fn semantic_chunks(text: &str, target_size: usize, min_words: usize) -> Vec<Chunk> {
    // Semantic chunking: split at topic shifts detected by sentence length changes
    // and transition words. Falls back to fixed if no transitions found.
    let sentences = split_sentences(text);
    let transition_words = ["however", "therefore", "furthermore", "additionally",
                            "in conclusion", "first", "second", "finally", "next",
                            "meanwhile", "consequently", "in contrast", "on the other hand"];

    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();

    for sent in &sentences {
        let lower = sent.to_lowercase();
        let is_transition = transition_words.iter().any(|&tw| lower.starts_with(tw));
        let current_words: usize = current.iter().map(|s| s.split_whitespace().count()).sum();

        if (is_transition && current_words >= min_words) || current_words >= target_size {
            if !current.is_empty() { groups.push(std::mem::take(&mut current)); }
        }
        current.push(sent.clone());
    }
    if !current.is_empty() { groups.push(current); }

    groups.into_iter().enumerate().filter_map(|(idx, sents)| {
        let text = sents.join(" ");
        let word_count = text.split_whitespace().count();
        if word_count < min_words { return None; }
        Some(Chunk {
            index: idx,
            char_count: text.len(),
            word_count,
            strategy: "semantic".to_string(),
            start_word: 0,
            end_word: word_count,
            text,
        })
    }).collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut buf = String::new();
    for ch in text.chars() {
        buf.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let s = buf.trim().to_string();
            if !s.is_empty() { sentences.push(s); }
            buf.clear();
        }
    }
    if !buf.trim().is_empty() { sentences.push(buf.trim().to_string()); }
    sentences
}
