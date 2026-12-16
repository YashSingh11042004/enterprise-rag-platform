use chunk_engine_lib::chunker::{chunk_text, ChunkStrategy};

fn words(n: usize) -> String {
    (0..n).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ")
}

#[test]
fn fixed_chunks_advance_by_size_minus_overlap() {
    let chunks = chunk_text(&words(10), &ChunkStrategy::Fixed { size: 4, overlap: 1 }, 1);
    assert_eq!(chunks.iter().map(|c| c.start_word).collect::<Vec<_>>(), vec![0, 3, 6]);
    assert_eq!(chunks.iter().map(|c| c.end_word).collect::<Vec<_>>(), vec![4, 7, 10]);
    assert!(chunks.iter().all(|c| c.strategy == "fixed"));
}

#[test]
fn fixed_chunks_report_word_and_char_counts() {
    let chunks = chunk_text("alpha beta gamma", &ChunkStrategy::Fixed { size: 10, overlap: 0 }, 1);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].text, "alpha beta gamma");
    assert_eq!(chunks[0].word_count, 3);
    assert_eq!(chunks[0].char_count, "alpha beta gamma".len());
    assert_eq!(chunks[0].index, 0);
}

#[test]
fn fixed_chunks_drop_a_short_tail_below_min_words() {
    let chunks = chunk_text(&words(5), &ChunkStrategy::Fixed { size: 4, overlap: 0 }, 2);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].word_count, 4);
}

#[test]
fn sentence_chunks_group_sentences_with_overlap() {
    let text = "One two three. Four five six. Seven eight nine. Ten eleven twelve.";
    let chunks = chunk_text(text, &ChunkStrategy::Sentence { per_chunk: 2, overlap: 1 }, 1);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].text, "One two three. Four five six.");
    assert_eq!(chunks[1].text, "Four five six. Seven eight nine.");
    assert!(chunks.iter().all(|c| c.strategy == "sentence"));
}

#[test]
fn paragraph_chunks_split_on_blank_lines_and_drop_short_paragraphs() {
    let text = "Alpha beta gamma delta.\n\nShort.\n\nEpsilon zeta eta theta iota.";
    let chunks = chunk_text(text, &ChunkStrategy::Paragraph { max_words: 20 }, 3);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].text, "Alpha beta gamma delta.");
    assert_eq!(chunks[1].text, "Epsilon zeta eta theta iota.");
    assert!(chunks.iter().all(|c| c.strategy == "paragraph"));
}

#[test]
fn semantic_chunks_start_a_new_group_at_transition_words() {
    let text = "First sentence is here now. However this starts new topic here. Finally end sentence goes here.";
    let chunks = chunk_text(text, &ChunkStrategy::Semantic { target_size: 1000 }, 3);
    assert_eq!(chunks.len(), 3);
    assert!(chunks[1].text.starts_with("However"));
    assert!(chunks[2].text.starts_with("Finally"));
    assert!(chunks.iter().all(|c| c.strategy == "semantic"));
}

#[test]
fn empty_input_produces_no_chunks() {
    assert!(chunk_text("", &ChunkStrategy::Fixed { size: 4, overlap: 1 }, 1).is_empty());
    assert!(chunk_text("", &ChunkStrategy::Sentence { per_chunk: 2, overlap: 1 }, 1).is_empty());
    assert!(chunk_text("", &ChunkStrategy::Paragraph { max_words: 10 }, 1).is_empty());
}

#[test]
#[should_panic(expected = "overlap must be smaller than size")]
fn fixed_rejects_overlap_not_smaller_than_size() {
    // Used to hang forever: the step was zero.
    chunk_text(&words(200), &ChunkStrategy::Fixed { size: 50, overlap: 50 }, 1);
}

#[test]
#[should_panic(expected = "overlap must be smaller than per_chunk")]
fn sentence_rejects_overlap_not_smaller_than_window() {
    let text = "One two three. Four five six. Seven eight nine. Ten eleven twelve.";
    chunk_text(text, &ChunkStrategy::Sentence { per_chunk: 3, overlap: 3 }, 1);
}

#[test]
fn paragraph_oversized_with_small_max_words_terminates() {
    // Used to hang forever: the fixed split used a hardcoded overlap of 50.
    let chunks = chunk_text(&words(60), &ChunkStrategy::Paragraph { max_words: 40 }, 1);
    assert!(!chunks.is_empty());
    assert!(chunks.iter().all(|c| c.word_count <= 40));
    assert!(chunks.iter().all(|c| c.strategy == "paragraph_split"));
}
