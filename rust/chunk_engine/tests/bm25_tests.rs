use chunk_engine_lib::bm25::{tokenize, BM25Index};

#[test]
fn tokenize_lowercases_and_strips_punctuation() {
    assert_eq!(tokenize("Vector, DATABASE!"), vec!["vector", "database"]);
}

#[test]
fn tokenize_drops_short_words_and_stopwords() {
    assert_eq!(tokenize("the cat is on a mat"), vec!["cat", "mat"]);
}

#[test]
fn tokenize_returns_nothing_for_empty_or_symbol_only_input() {
    assert!(tokenize("").is_empty());
    assert!(tokenize("!!! ... 123 --").is_empty());
}

#[test]
fn build_records_document_lengths_frequencies_and_average() {
    let idx = BM25Index::build(&["vector search", "vector vector database"]);
    assert_eq!(idx.doc_count, 2);
    assert_eq!(idx.doc_lengths, vec![2, 3]);
    assert_eq!(idx.doc_freq["vector"], 2);
    assert_eq!(idx.doc_freq["database"], 1);
    assert!((idx.avg_doc_len - 2.5).abs() < 1e-9);
}

#[test]
fn build_on_empty_corpus_has_no_terms() {
    let idx = BM25Index::build(&[]);
    assert_eq!(idx.doc_count, 0);
    assert!(idx.doc_freq.is_empty());
    assert_eq!(idx.avg_doc_len, 1.0);
}

#[test]
fn score_query_gives_document_with_query_term_the_top_score() {
    let idx = BM25Index::build(&[
        "invoice totals for march",
        "weather report for london",
        "london office lease",
    ]);
    let scores = idx.score_query("invoice");
    assert_eq!(scores[0].chunk_index, 0);
    assert!(scores[0].score > 0.0);
    assert_eq!(scores[0].matched_terms, vec!["invoice"]);
    assert_eq!(scores.last().unwrap().score, 0.0);
}

#[test]
fn score_query_ranks_document_matching_more_query_terms_higher() {
    let idx = BM25Index::build(&["vector database search", "vector only", "unrelated words here"]);
    let scores = idx.score_query("vector database");
    assert_eq!(scores[0].chunk_index, 0);
    assert_eq!(scores[0].matched_terms, vec!["vector", "database"]);
    assert!(scores[0].score > scores[1].score);
}

#[test]
fn score_query_with_no_matching_terms_scores_zero() {
    let idx = BM25Index::build(&["alpha beta gamma"]);
    let scores = idx.score_query("zebra");
    assert_eq!(scores.len(), 1);
    assert_eq!(scores[0].score, 0.0);
    assert!(scores[0].matched_terms.is_empty());
}
