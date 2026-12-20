//! Hybrid chunk ranking: combine BM25 keyword score with semantic similarity score.

use crate::{Chunk, BM25Index};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct RankedChunk {
    pub chunk: Chunk,
    pub bm25_score: f64,
    pub semantic_score: f64,   // placeholder (passed in from Python embeddings)
    pub combined_score: f64,
    pub matched_terms: Vec<String>,
}

/// Rank chunks by hybrid BM25 + semantic score.
/// `semantic_scores`: cosine similarity scores from Python embedding layer, same order as chunks.
pub fn rank_chunks(
    query: &str,
    chunks: &[Chunk],
    semantic_scores: &[f64],
    bm25_weight: f64,
    semantic_weight: f64,
    top_k: usize,
) -> Vec<RankedChunk> {
    let docs: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    let index = BM25Index::build(&docs);
    let bm25_scores = index.score_query(query);

    // Normalize BM25 scores to [0, 1].
    // score_query returns results sorted by score, so store each value at its chunk_index,
    // not at its position in the sorted list.
    let max_bm25 = bm25_scores.iter().map(|s| s.score).fold(0.0f64, f64::max);
    let mut norm_bm25 = vec![0.0f64; chunks.len()];
    for s in &bm25_scores {
        if let Some(slot) = norm_bm25.get_mut(s.chunk_index) {
            *slot = if max_bm25 > 0.0 { s.score / max_bm25 } else { 0.0 };
        }
    }

    let mut ranked: Vec<RankedChunk> = chunks.iter().enumerate().map(|(i, chunk)| {
        let bm25 = norm_bm25.get(i).copied().unwrap_or(0.0);
        let sem = semantic_scores.get(i).copied().unwrap_or(0.0);
        let combined = bm25_weight * bm25 + semantic_weight * sem;
        let bm25_entry = bm25_scores.iter().find(|s| s.chunk_index == i);
        RankedChunk {
            chunk: chunk.clone(),
            bm25_score: round4(bm25),
            semantic_score: round4(sem),
            combined_score: round4(combined),
            matched_terms: bm25_entry.map(|e| e.matched_terms.clone()).unwrap_or_default(),
        }
    }).collect();

    ranked.sort_by(|a, b| {
        b.combined_score.partial_cmp(&a.combined_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked.truncate(top_k);
    ranked
}

fn round4(v: f64) -> f64 { (v * 10000.0).round() / 10000.0 }
