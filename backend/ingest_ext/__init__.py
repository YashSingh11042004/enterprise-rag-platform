"""Ingestion helpers: near-duplicate detection, incremental manifests, language and metadata hints."""
from ingest_ext.dedupe import DedupeResult, SimhashIndex, SimilarDocument, simhash
from ingest_ext.language import LanguageGuess, detect_language
from ingest_ext.manifest import (
    ChangeSet,
    FileRecord,
    Manifest,
    ManifestError,
    ManifestStore,
    diff_manifests,
    load_manifest,
    save_manifest,
    scan_directory,
)
from ingest_ext.metadata import DocumentMetadata, count_pages, extract_metadata

__all__ = [
    "ChangeSet",
    "DedupeResult",
    "DocumentMetadata",
    "FileRecord",
    "LanguageGuess",
    "Manifest",
    "ManifestError",
    "ManifestStore",
    "SimhashIndex",
    "SimilarDocument",
    "count_pages",
    "detect_language",
    "diff_manifests",
    "extract_metadata",
    "load_manifest",
    "save_manifest",
    "scan_directory",
    "simhash",
]
