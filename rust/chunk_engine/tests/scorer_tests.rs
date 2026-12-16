use chunk_engine_lib::chunker::Chunk;
use chunk_engine_lib::scorer::rank_chunks;

fn make_chunk(index: usize, text: &str) -> Chunk {
    Chunk {
        index,
        text: text.to_string(),
        word_count: text.split_whitespace().count(),
        char_count: text.len(),
        strategy: "fixed".to_string(),
        start_word: 0,
        end_word: text.split_whitespace().count(),
    }
}

#[test]
fn keyword_weight_ranks_the_matching_chunk_first() {
    let chunks = vec![make_chunk(0, "weather today"), make_chunk(1, "invoice total")];
    let ranked = rank_chunks("invoice", &chunks, &[0.9, 0.1], 1.0, 0.0, 2);
    assert_eq!(ranked[0].chunk.index, 1);
    assert_eq!(ranked[0].matched_terms, vec!["invoice"]);
    assert_eq!(ranked[0].combined_score, 1.0);
}

#[test]
fn semantic_weight_ranks_by_semantic_score_when_keyword_weight_is_zero() {
    let chunks = vec![make_chunk(0, "invoice total"), make_chunk(1, "weather today")];
    let ranked = rank_chunks("invoice", &chunks, &[0.2, 0.9], 0.0, 1.0, 2);
    assert_eq!(ranked[0].chunk.index, 1);
    assert_eq!(ranked[0].combined_score, 0.9);
}

#[test]
fn top_k_truncates_the_result() {
    let chunks = vec![make_chunk(0, "alpha"), make_chunk(1, "beta"), make_chunk(2, "gamma")];
    let ranked = rank_chunks("alpha", &chunks, &[0.1, 0.2, 0.3], 0.5, 0.5, 1);
    assert_eq!(ranked.len(), 1);
}

#[test]
fn query_with_no_matching_terms_gives_zero_keyword_scores() {
    let chunks = vec![make_chunk(0, "alpha beta")];
    let ranked = rank_chunks("zebra", &chunks, &[0.5], 0.5, 0.5, 1);
    assert_eq!(ranked[0].bm25_score, 0.0);
    assert!(ranked[0].matched_terms.is_empty());
    assert_eq!(ranked[0].combined_score, 0.25);
}

#[test]
fn missing_semantic_scores_default_to_zero() {
    let chunks = vec![make_chunk(0, "invoice total"), make_chunk(1, "other text")];
    let ranked = rank_chunks("invoice", &chunks, &[], 0.5, 0.5, 2);
    assert_eq!(ranked[0].semantic_score, 0.0);
    assert_eq!(ranked[0].chunk.index, 0);
}
