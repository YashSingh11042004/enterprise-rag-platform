//! Enterprise RAG Platform — Rust Chunk Engine CLI
//!
//! Modes:
//!   chunk   — split text into chunks (stdin → JSON)
//!   bm25    — score chunks against a query
//!   rank    — hybrid BM25 + semantic ranking
//!
//! Usage:
//!   echo "long text..." | chunk_engine chunk --strategy fixed --size 200 --overlap 20
//!   chunk_engine bm25  --query "machine learning" < chunks.json
//!   chunk_engine rank  --query "AI" --bm25-weight 0.4 --semantic-weight 0.6 < input.json

use std::io::{self, Read};
use chunk_engine_lib::{
    chunker::{chunk_text, ChunkStrategy},
    bm25::BM25Index,
    scorer::rank_chunks,
};

fn read_stdin() -> String {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap_or_default();
    buf
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: chunk_engine <chunk|bm25|rank|help> [OPTIONS]");
        std::process::exit(1);
    }

    match args[1].as_str() {
        "chunk" => cmd_chunk(&args[2..]),
        "bm25"  => cmd_bm25(&args[2..]),
        "rank"  => cmd_rank(&args[2..]),
        "help" | "--help" | "-h" => print_help(),
        cmd => { eprintln!("Unknown command: {cmd}"); std::process::exit(1); }
    }
}

fn get_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn cmd_chunk(args: &[String]) {
    let strategy_name = get_flag(args, "--strategy").unwrap_or_else(|| "fixed".to_string());
    let size: usize = get_flag(args, "--size").and_then(|v| v.parse().ok()).unwrap_or(500);
    let overlap: usize = get_flag(args, "--overlap").and_then(|v| v.parse().ok()).unwrap_or(50);
    let min_words: usize = get_flag(args, "--min-words").and_then(|v| v.parse().ok()).unwrap_or(20);
    let pretty = has_flag(args, "--pretty");

    let text = read_stdin();
    let strategy = match strategy_name.as_str() {
        "sentence"  => ChunkStrategy::Sentence { per_chunk: size, overlap },
        "paragraph" => ChunkStrategy::Paragraph { max_words: size },
        "semantic"  => ChunkStrategy::Semantic { target_size: size },
        _           => ChunkStrategy::Fixed { size, overlap },
    };

    let chunks = chunk_text(&text, &strategy, min_words);
    let result = serde_json::json!({
        "strategy": strategy_name,
        "chunk_count": chunks.len(),
        "total_words": chunks.iter().map(|c| c.word_count).sum::<usize>(),
        "chunks": chunks,
    });

    let out = if pretty { serde_json::to_string_pretty(&result) } else { serde_json::to_string(&result) };
    println!("{}", out.unwrap());
}

fn cmd_bm25(args: &[String]) {
    let query = get_flag(args, "--query").unwrap_or_default();
    let pretty = has_flag(args, "--pretty");

    // Read JSON array of chunk texts from stdin
    let input = read_stdin();
    let docs: Vec<String> = serde_json::from_str(&input).unwrap_or_else(|_| {
        // Try as plain text lines
        input.lines().map(|l| l.to_string()).collect()
    });

    let doc_refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    let index = BM25Index::build(&doc_refs);
    let scores = index.score_query(&query);

    let result = serde_json::json!({ "query": query, "scores": scores });
    let out = if pretty { serde_json::to_string_pretty(&result) } else { serde_json::to_string(&result) };
    println!("{}", out.unwrap());
}

fn cmd_rank(args: &[String]) {
    let query = get_flag(args, "--query").unwrap_or_default();
    let bm25_w: f64 = get_flag(args, "--bm25-weight").and_then(|v| v.parse().ok()).unwrap_or(0.4);
    let sem_w: f64 = get_flag(args, "--semantic-weight").and_then(|v| v.parse().ok()).unwrap_or(0.6);
    let top_k: usize = get_flag(args, "--top-k").and_then(|v| v.parse().ok()).unwrap_or(5);
    let pretty = has_flag(args, "--pretty");

    // Input: { "chunks": [...], "semantic_scores": [...] }
    let input = read_stdin();
    let payload: serde_json::Value = serde_json::from_str(&input).unwrap_or(serde_json::Value::Null);

    let chunks: Vec<chunk_engine_lib::Chunk> = serde_json::from_value(
        payload["chunks"].clone()
    ).unwrap_or_default();
    let sem_scores: Vec<f64> = serde_json::from_value(
        payload["semantic_scores"].clone()
    ).unwrap_or_else(|_| vec![0.0; chunks.len()]);

    let ranked = rank_chunks(&query, &chunks, &sem_scores, bm25_w, sem_w, top_k);
    let result = serde_json::json!({
        "query": query,
        "top_k": top_k,
        "bm25_weight": bm25_w,
        "semantic_weight": sem_w,
        "results": ranked,
    });

    let out = if pretty { serde_json::to_string_pretty(&result) } else { serde_json::to_string(&result) };
    println!("{}", out.unwrap());
}

fn print_help() {
    println!(
        "chunk_engine — Rust-powered RAG chunk processing engine\n\
         \n\
         COMMANDS:\n\
         \x20\x20chunk   Split text into chunks\n\
         \x20\x20bm25    Score chunk list against a query using BM25\n\
         \x20\x20rank    Hybrid BM25 + semantic ranking\n\
         \n\
         CHUNK OPTIONS:\n\
         \x20\x20--strategy  fixed|sentence|paragraph|semantic  [default: fixed]\n\
         \x20\x20--size      Chunk size in words                [default: 500]\n\
         \x20\x20--overlap   Overlap in words (fixed/sentence)  [default: 50]\n\
         \x20\x20--min-words Minimum words per chunk            [default: 20]\n\
         \x20\x20--pretty    Pretty-print JSON\n\
         \n\
         BM25 OPTIONS:\n\
         \x20\x20--query     Search query string\n\
         \x20\x20--pretty    Pretty-print JSON\n\
         \n\
         RANK OPTIONS:\n\
         \x20\x20--query           Search query\n\
         \x20\x20--bm25-weight     BM25 score weight    [default: 0.4]\n\
         \x20\x20--semantic-weight Semantic score weight [default: 0.6]\n\
         \x20\x20--top-k           Results to return     [default: 5]\n\
         \x20\x20--pretty          Pretty-print JSON"
    );
}
