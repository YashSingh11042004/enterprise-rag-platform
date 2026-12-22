"""Tests for backend/ingest_ext: simhash dedupe, incremental manifests, language and metadata hints."""
import hashlib
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ingest_ext.dedupe import (  # noqa: E402
    SimhashIndex,
    band_ranges,
    fingerprint_similarity,
    hamming_distance,
    is_near_duplicate,
    shingles,
    simhash,
)
from ingest_ext.language import detect_language, script_shares, trigram_profile  # noqa: E402
from ingest_ext.manifest import (  # noqa: E402
    FileRecord,
    Manifest,
    ManifestError,
    ManifestStore,
    diff_manifests,
    hash_file,
    load_manifest,
    save_manifest,
    scan_directory,
)
from ingest_ext.metadata import (  # noqa: E402
    count_pages,
    extract_date,
    extract_metadata,
    extract_title,
    extract_version,
    parse_date_fragment,
)

BASE_REPORT = (
    "The committee met on Tuesday to review the annual budget and discussed the cost of "
    "repairs to the old bridge before the winter. Residents asked whether the new library "
    "would stay open on weekends, and the director explained the schedule for next month "
    "together with the plans for reducing waste across the town and improving bus routes."
)
NEAR_COPY = BASE_REPORT.replace("Tuesday", "Wednesday").replace("old bridge", "old river bridge")
UNRELATED = (
    "Quarterly revenue figures show strong growth in cloud services, while hardware sales "
    "declined in the northern region because of supply shortages and currency swings in "
    "several export markets that the finance team is still analysing in detail."
)


# ---------------------------------------------------------------- simhash


def test_shingles_handle_short_empty_and_regular_text():
    assert shingles("") == []
    assert shingles("   ?! ") == []
    assert shingles("one two") == ["one two"]
    assert shingles("a b c d", size=2) == ["a b", "b c", "c d"]
    with pytest.raises(ValueError):
        shingles("abc", size=0)


def test_simhash_is_deterministic_and_fits_width():
    fp = simhash(BASE_REPORT, bits=64)
    assert fp == simhash(BASE_REPORT, bits=64)
    assert 0 <= fp < 2 ** 64
    assert simhash(BASE_REPORT, bits=16) < 2 ** 16


def test_simhash_of_empty_text_is_zero():
    assert simhash("") == 0


def test_simhash_rejects_invalid_width():
    with pytest.raises(ValueError):
        simhash("text", bits=4)
    with pytest.raises(ValueError):
        simhash("text", bits=200)


def test_near_duplicate_has_small_distance_and_unrelated_text_large():
    fp = simhash(BASE_REPORT)
    near = hamming_distance(fp, simhash(NEAR_COPY))
    unrelated = hamming_distance(fp, simhash(UNRELATED))
    assert near <= 8
    assert unrelated >= 16
    assert near < unrelated


def test_is_near_duplicate_threshold_behaviour():
    assert is_near_duplicate(BASE_REPORT, NEAR_COPY, max_distance=8)
    assert not is_near_duplicate(BASE_REPORT, UNRELATED, max_distance=8)
    assert not is_near_duplicate("", BASE_REPORT)


def test_hamming_distance_and_similarity():
    assert hamming_distance(0b1011, 0b0001, bits=8) == 2
    assert hamming_distance(5, 5) == 0
    assert hamming_distance(0b1000_0000, 0, bits=8) == 1
    # Bits above the width are ignored: only the low 8 bits are compared.
    assert hamming_distance(0b1_0000_0001, 0, bits=8) == 1
    assert fingerprint_similarity(7, 7, bits=8) == 1.0
    assert fingerprint_similarity(0, 0xFF, bits=8) == 0.0
    assert fingerprint_similarity(0b0011, 0b0000, bits=8) == pytest.approx(0.75)


def test_band_ranges_cover_all_bits_with_balanced_widths():
    ranges = band_ranges(64, 4)
    assert ranges == [(0, 16), (16, 16), (32, 16), (48, 16)]
    uneven = band_ranges(10, 3)
    assert [w for _, w in uneven] == [4, 3, 3]
    assert sum(w for _, w in uneven) == 10
    with pytest.raises(ValueError):
        band_ranges(4, 5)
    with pytest.raises(ValueError):
        band_ranges(4, 0)


def test_index_rejects_bad_configuration():
    with pytest.raises(ValueError):
        SimhashIndex(bits=64, max_distance=64)
    with pytest.raises(ValueError):
        SimhashIndex(shingle_size=0)


def test_index_add_query_and_remove():
    index = SimhashIndex(max_distance=8)
    fp = index.add("report-a", BASE_REPORT)
    assert fp == index.fingerprint(BASE_REPORT)
    index.add("report-b", NEAR_COPY)
    index.add("finance", UNRELATED)
    assert len(index) == 3 and "report-a" in index
    assert index.fingerprint_of("finance") == index.fingerprint(UNRELATED)

    matches = index.query(BASE_REPORT)
    ids = [m.doc_id for m in matches]
    assert ids[0] == "report-a" and matches[0].distance == 0
    assert "report-b" in ids and "finance" not in ids
    assert matches[0].similarity == 1.0
    assert [m.distance for m in matches] == sorted(m.distance for m in matches)

    assert index.remove("report-b") is True
    assert index.remove("report-b") is False
    assert "report-b" not in [m.doc_id for m in index.query(BASE_REPORT)]


def test_index_rejects_duplicate_ids_and_skips_tokenless_text():
    index = SimhashIndex()
    index.add("doc", BASE_REPORT)
    with pytest.raises(ValueError):
        index.add("doc", UNRELATED)
    assert index.add("blank", "  ?? !! ") is None
    assert "blank" not in index
    assert index.query("   ") == []


def test_index_query_limit_cannot_exceed_index_limit():
    index = SimhashIndex(max_distance=4)
    index.add("doc", BASE_REPORT)
    with pytest.raises(ValueError):
        index.query(BASE_REPORT, max_distance=5)
    with pytest.raises(ValueError):
        index.query(BASE_REPORT, max_distance=-1)
    assert index.query(BASE_REPORT, max_distance=0)[0].doc_id == "doc"


def _random_text(rng: random.Random, vocab: list[str], length: int) -> str:
    return " ".join(rng.choice(vocab) for _ in range(length))


def test_banded_lookup_matches_brute_force_scan():
    """Pigeonhole banding must never miss a document within the distance limit."""
    rng = random.Random(7)
    vocab = [f"term{i}" for i in range(400)]
    docs = {f"doc{i:03d}": _random_text(rng, vocab, 120) for i in range(60)}
    # Plant near-duplicates of a few documents by swapping a handful of words.
    for i in range(5):
        words = docs[f"doc{i:03d}"].split()
        words[rng.randrange(len(words))] = rng.choice(vocab)
        docs[f"near{i}"] = " ".join(words)
    index = SimhashIndex(max_distance=6)
    fingerprints = {doc_id: index.add(doc_id, text) for doc_id, text in docs.items()}
    matched_pairs = 0
    for doc_id in docs:
        fp = fingerprints[doc_id]
        brute = sorted(
            other for other, other_fp in fingerprints.items()
            if other != doc_id and hamming_distance(fp, other_fp) <= 6
        )
        found = sorted(m.doc_id for m in index.query_fingerprint(fp, exclude=doc_id))
        assert found == brute
        matched_pairs += len(brute)
    # The planted near-duplicates must produce real matches, so the comparison is not vacuous.
    assert matched_pairs >= 6


def test_near_duplicate_groups_link_close_pairs_and_skip_singletons():
    index = SimhashIndex(max_distance=8)
    index.add("c", BASE_REPORT)
    index.add("a", NEAR_COPY)
    index.add("x", UNRELATED)
    groups = index.near_duplicate_groups()
    assert groups == [["a", "c"]]


def test_deduplicate_keeps_first_occurrence_and_reports_matches():
    index = SimhashIndex(max_distance=8)
    result = index.deduplicate([
        ("first", BASE_REPORT),
        ("finance", UNRELATED),
        ("copy", NEAR_COPY),
        ("blank", "  "),
    ])
    assert result.kept == ["first", "finance", "blank"]
    assert result.duplicates == {"copy": "first"}
    assert result.duplicate_count == 1
    assert result.distances["copy"] <= 8
    assert "copy" not in index


def test_deduplicate_rejects_repeated_ids():
    index = SimhashIndex()
    with pytest.raises(ValueError):
        index.deduplicate([("same", BASE_REPORT), ("same", UNRELATED)])


# ---------------------------------------------------------------- manifest


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    _write(root / "policy.txt", "Refunds are issued within 30 days.")
    _write(root / "guides" / "setup.md", "# Setup\nInstall the agent.")
    _write(root / "guides" / "UPPER.TXT", "Shouting file name.")
    _write(root / "scans" / "invoice.pdf", "%PDF-1.4 fake bytes")
    _write(root / "notes.csv", "not ingested")
    _write(root / ".hidden" / "secret.txt", "hidden")
    _write(root / "__pycache__" / "cached.txt", "skip me")
    return root


def test_scan_directory_finds_supported_files_recursively(corpus):
    manifest = scan_directory(corpus)
    assert sorted(manifest.files) == [
        "guides/UPPER.TXT",
        "guides/setup.md",
        "policy.txt",
        "scans/invoice.pdf",
    ]
    record = manifest.get("policy.txt")
    assert record.sha256 == hashlib.sha256(b"Refunds are issued within 30 days.").hexdigest()
    assert record.size == len(b"Refunds are issued within 30 days.")
    assert manifest.total_bytes() > 0
    assert "policy.txt" in manifest


def test_scan_directory_accepts_custom_extensions(corpus):
    manifest = scan_directory(corpus, extensions=["csv"])
    assert list(manifest.files) == ["notes.csv"]


def test_scan_directory_rejects_missing_and_non_directory_paths(corpus, tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_directory(tmp_path / "missing")
    with pytest.raises(NotADirectoryError):
        scan_directory(corpus / "policy.txt")
    with pytest.raises(ValueError):
        scan_directory(corpus, extensions=["  ", ""])


def test_hash_file_matches_hashlib_for_multi_chunk_files(tmp_path):
    payload = os.urandom(100_000)
    target = tmp_path / "blob.bin"
    target.write_bytes(payload)
    assert hash_file(target, chunk_size=4096) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError):
        hash_file(target, chunk_size=0)


def test_diff_detects_new_changed_unchanged_and_deleted(corpus):
    previous = scan_directory(corpus)
    (corpus / "policy.txt").write_text("Refunds are now issued within 14 days.", encoding="utf-8")
    (corpus / "scans" / "invoice.pdf").unlink()
    _write(corpus / "guides" / "new-page.md", "Brand new content.")
    current = scan_directory(corpus)

    changes = diff_manifests(previous, current)
    assert changes.new == ["guides/new-page.md"]
    assert changes.changed == ["policy.txt"]
    assert changes.deleted == ["scans/invoice.pdf"]
    assert sorted(changes.unchanged) == ["guides/UPPER.TXT", "guides/setup.md"]
    assert changes.to_process == ["guides/new-page.md", "policy.txt"]
    assert changes.has_changes
    assert changes.counts() == {"new": 1, "changed": 1, "unchanged": 2, "deleted": 1}


def test_diff_of_identical_manifests_has_no_changes(corpus):
    manifest = scan_directory(corpus)
    changes = diff_manifests(manifest, scan_directory(corpus))
    assert not changes.has_changes
    assert changes.to_process == []
    assert len(changes.unchanged) == len(manifest)


def test_manifest_round_trip_through_json(tmp_path, corpus):
    manifest = scan_directory(corpus)
    target = tmp_path / "state" / "manifest.json"
    assert save_manifest(manifest, target) == target
    restored = load_manifest(target)
    assert restored.files == manifest.files
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert list(payload["files"]) == sorted(payload["files"])


def test_save_manifest_leaves_no_temporary_files(tmp_path, corpus):
    target = tmp_path / "manifest.json"
    save_manifest(scan_directory(corpus), target)
    save_manifest(scan_directory(corpus), target)  # overwrite is atomic
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus", "manifest.json"]


def test_load_missing_manifest_gives_empty_manifest(tmp_path):
    manifest = load_manifest(tmp_path / "absent.json")
    assert len(manifest) == 0


@pytest.mark.parametrize("content", [
    "{not json",
    json.dumps([1, 2]),
    json.dumps({"version": 2, "files": {}}),
    json.dumps({"version": 1, "files": []}),
    json.dumps({"version": 1, "files": {"a.txt": {"sha256": "xyz", "size": 1}}}),
    json.dumps({"version": 1, "files": {"a.txt": {"sha256": "0" * 64, "size": -1}}}),
    json.dumps({"version": 1, "files": {"a.txt": {"sha256": "0" * 64}}}),
    json.dumps({"version": 1, "files": {"a.txt": {"sha256": "0" * 64, "size": "10"}}}),
    json.dumps({"version": 1, "files": {"/abs.txt": {"sha256": "0" * 64, "size": 1}}}),
])
def test_load_rejects_corrupt_manifests(tmp_path, content):
    target = tmp_path / "manifest.json"
    target.write_text(content, encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(target)


def test_file_record_rejects_backslash_paths():
    with pytest.raises(ValueError):
        FileRecord(path="dir\\file.txt", sha256="0" * 64, size=0)


def test_manifest_store_plan_then_commit_cycle(tmp_path, corpus):
    state = tmp_path / "state" / "manifest.json"
    store = ManifestStore(state, corpus)
    with pytest.raises(RuntimeError):
        store.commit()

    first = store.plan()
    assert len(first.new) == 4 and not first.unchanged
    store.commit()
    assert state.exists()

    second = ManifestStore(state, corpus).plan()
    assert not second.has_changes

    (corpus / "policy.txt").write_text("Updated policy text.", encoding="utf-8")
    third_store = ManifestStore(state, corpus)
    third = third_store.plan()
    assert third.changed == ["policy.txt"]
    committed = third_store.commit()
    assert committed.get("policy.txt").sha256 == hash_file(corpus / "policy.txt")


def test_manifest_store_does_not_commit_when_plan_is_abandoned(tmp_path, corpus):
    state = tmp_path / "manifest.json"
    ManifestStore(state, corpus).plan()
    assert not state.exists()


def test_manifest_store_rejects_empty_extension_list(tmp_path, corpus):
    with pytest.raises(ValueError):
        ManifestStore(tmp_path / "m.json", corpus, extensions=[])


def test_manifest_from_dict_builds_sorted_output():
    manifest = Manifest(files={"b.txt": FileRecord("b.txt", "1" * 64, 2),
                               "a.txt": FileRecord("a.txt", "2" * 64, 1)})
    assert list(manifest.to_dict()["files"]) == ["a.txt", "b.txt"]
    assert Manifest.from_dict(manifest.to_dict()).files == manifest.files


# ---------------------------------------------------------------- language


SAMPLES = {
    "en": "The team reviewed the proposal carefully and decided that the new schedule "
          "should start next spring, after the holidays and the planned inspections.",
    "es": "El equipo revisó la propuesta con cuidado y decidió que el nuevo horario "
          "debería empezar la próxima primavera, después de las vacaciones y las inspecciones.",
    "fr": "L'équipe a examiné la proposition avec soin et a décidé que le nouveau calendrier "
          "devrait commencer le printemps prochain, après les vacances et les inspections.",
    "de": "Das Team hat den Vorschlag sorgfältig geprüft und beschlossen, dass der neue Zeitplan "
          "nächsten Frühling beginnen soll, nach den Feiertagen und den geplanten Kontrollen.",
    "hi": "टीम ने प्रस्ताव की सावधानी से समीक्षा की और तय किया कि नया कार्यक्रम अगले वसंत से "
          "शुरू होना चाहिए, छुट्टियों और निर्धारित निरीक्षणों के बाद।",
}


@pytest.mark.parametrize("expected", ["en", "es", "fr", "de", "hi"])
def test_language_detection_for_each_supported_language(expected):
    guess = detect_language(SAMPLES[expected])
    assert guess.language == expected
    assert guess.is_supported
    assert 0.0 <= guess.confidence <= 1.0
    assert guess.confidence > 0.0


def test_hindi_detection_is_script_based_with_full_confidence():
    guess = detect_language(SAMPLES["hi"])
    assert guess.confidence == pytest.approx(1.0)
    assert set(guess.scores) == {"hi"}


def test_latin_detection_scores_cover_all_latin_languages():
    guess = detect_language(SAMPLES["fr"])
    assert set(guess.scores) == {"en", "es", "fr", "de"}
    assert guess.scores["fr"] == max(guess.scores.values())


def test_too_little_text_is_undetermined():
    guess = detect_language("hi there")
    assert guess.language == "und" and guess.confidence == 0.0
    assert not guess.is_supported
    assert detect_language("12345 67890 !!!").language == "und"


def test_non_latin_non_devanagari_text_is_undetermined():
    guess = detect_language("Это предложение написано на русском языке без латиницы")
    assert guess.language == "und"


def test_devanagari_majority_wins_over_embedded_latin():
    text = "यह एक हिंदी वाक्य है जिसमें कुछ शब्द English words भी हैं ताकि जांच हो सके"
    assert detect_language(text).language == "hi"


def test_detect_language_rejects_bad_minimum():
    with pytest.raises(ValueError):
        detect_language("text", min_letters=0)


def test_script_shares_and_profile_helpers():
    # Combining vowel signs are not letters, so "abc हि" has four letters: three Latin, one Devanagari.
    shares = script_shares("abc हि")
    assert shares["latin"] == pytest.approx(0.75)
    assert shares["devanagari"] == pytest.approx(0.25)
    assert script_shares("123")["latin"] == 0.0
    grams = trigram_profile("ab cd")
    assert grams[" ab"] == 1 and grams["cd "] == 1


# ---------------------------------------------------------------- metadata


def test_count_pages_uses_form_feed_separators():
    assert count_pages("page one\fpage two\fpage three") == 3
    assert count_pages("page one\fpage two\f") == 2
    assert count_pages("only page") == 1
    assert count_pages("") == 0
    assert count_pages("  \n\t ") == 0


def test_extract_title_from_label_and_heading():
    assert extract_title(["Title: Annual Budget 2024", "other"]) == ("Annual Budget 2024", "label")
    assert extract_title(["12/03/2020", "Quarterly Operations Review", "body"]) == (
        "Quarterly Operations Review", "heading")


def test_extract_title_skips_sentences_labels_and_dates():
    lines = [
        "Date: 2021-05-01",
        "This line is a full sentence that ends with a period.",
        "Version 4.2",
        "Q3 Results",
    ]
    assert extract_title(lines) == ("Q3 Results", "heading")


def test_extract_title_returns_none_when_nothing_looks_like_a_heading():
    assert extract_title(["12", "ok.", "2020-01-01"]) is None


def test_extract_date_iso_and_written_forms():
    assert extract_date(["Released 2024-03-15 for review"]) == ("2024-03-15", "Released 2024-03-15 for review")
    assert parse_date_fragment("15 March 2024") == "2024-03-15"
    assert parse_date_fragment("March 15, 2024") == "2024-03-15"
    assert parse_date_fragment("3rd Feb 2023") == "2023-02-03"
    assert parse_date_fragment("25/12/2020") == "2020-12-25"
    assert parse_date_fragment("12/25/2020") == "2020-12-25"
    assert parse_date_fragment("07.07.2019") == "2019-07-07"


def test_extract_date_prefers_labelled_line_and_rejects_bad_dates():
    lines = ["Published 2010-01-01", "Date: 5 June 2022"]
    assert extract_date(lines)[0] == "2022-06-05"
    assert parse_date_fragment("31 February 2024") is None
    assert parse_date_fragment("04/05/2021") is None  # ambiguous day/month order
    assert parse_date_fragment("1 January 1850") is None  # outside the accepted year range
    assert parse_date_fragment("no date here") is None


def test_extract_version_forms():
    assert extract_version(["Version 2.1 of the handbook"]) == ("2.1", "Version 2.1")
    assert extract_version(["Rev. B changes"]) == ("B", "Rev. B")
    assert extract_version(["Edition 3"]) == ("3", "Edition 3")
    assert extract_version(["release v3.0.1 notes"]) == ("3.0.1", "v3.0.1")
    assert extract_version(["no version mentioned"]) is None


def test_extract_metadata_combines_fields_and_counts_pages():
    text = (
        "Employee Handbook\n"
        "Version 5.0\n"
        "Effective 4 April 2023\n"
        "body text here\f"
        "second page body"
    )
    metadata = extract_metadata(text)
    assert metadata.title == "Employee Handbook"
    assert metadata.version == "5.0"
    assert metadata.date == "2023-04-04"
    assert metadata.page_count == 2
    assert metadata.found_fields() == ["title", "date", "version"]
    assert metadata.evidence["date"] == "Effective 4 April 2023"


def test_extract_metadata_respects_head_limit_and_empty_input():
    text = "\n".join(["filler line number %d" % i for i in range(10)] + ["Version 9.9"])
    assert extract_metadata(text, head_lines=5).version is None
    assert extract_metadata(text, head_lines=20).version == "9.9"
    empty = extract_metadata("")
    assert empty.found_fields() == [] and empty.page_count == 0
    with pytest.raises(ValueError):
        extract_metadata(text, head_lines=0)


# ---------------------------------------------------------------- additional coverage


def test_index_remove_clears_candidates_and_fingerprint():
    index = SimhashIndex(max_distance=4)
    fp = index.add("only", BASE_REPORT)
    assert index.candidates(fp) == {"only"}
    assert index.remove("only") is True
    assert index.candidates(fp) == set()
    assert index.fingerprint_of("only") is None
    assert len(index) == 0


def test_index_is_duplicate_respects_the_distance_limit():
    index = SimhashIndex(max_distance=3)
    index.add("base", BASE_REPORT)
    assert index.is_duplicate(BASE_REPORT)
    assert not index.is_duplicate(UNRELATED)
    assert not index.is_duplicate("   ")


def test_near_duplicate_groups_respects_a_tighter_distance():
    index = SimhashIndex(max_distance=8)
    index.add("a", BASE_REPORT)
    index.add("b", NEAR_COPY)
    distance = hamming_distance(index.fingerprint(BASE_REPORT), index.fingerprint(NEAR_COPY))
    assert distance >= 1
    assert index.near_duplicate_groups(max_distance=distance) == [["a", "b"]]
    assert index.near_duplicate_groups(max_distance=distance - 1) == []


def test_deduplicate_of_empty_input_is_empty():
    result = SimhashIndex().deduplicate([])
    assert result.kept == [] and result.duplicate_count == 0


def test_simhash_shingle_size_changes_the_fingerprint():
    assert simhash(BASE_REPORT, shingle_size=1) != simhash(BASE_REPORT, shingle_size=5)


def test_scan_directory_honours_custom_exclusions_and_extensions(corpus):
    without_guides = scan_directory(corpus, excluded_dirs=["guides"])
    assert "policy.txt" in without_guides and "guides/setup.md" not in without_guides
    text_only = scan_directory(corpus, extensions=[".txt"])
    assert sorted(text_only.files) == ["guides/UPPER.TXT", "policy.txt"]


def test_manifest_accessors_and_change_counts(corpus):
    manifest = scan_directory(corpus)
    assert manifest.get("nope") is None
    assert len(manifest) == 4
    first_run = diff_manifests(Manifest(), manifest)
    assert first_run.counts()["new"] == 4
    assert first_run.to_process == sorted(manifest.files)
    assert first_run.unchanged == [] and first_run.deleted == []
    assert diff_manifests(manifest, Manifest()).counts()["deleted"] == 4


def test_manifest_store_accepts_extensions_without_leading_dot(tmp_path, corpus):
    store = ManifestStore(tmp_path / "m.json", corpus, extensions=["CSV"])
    assert store.plan().new == ["notes.csv"]


def test_detect_language_min_letters_parameter_is_honoured():
    short = "Hello world friend"
    assert detect_language(short, min_letters=40).language == "und"
    assert detect_language(short, min_letters=5).language in {"en", "es", "fr", "de"}


def test_latin_text_with_a_little_devanagari_is_still_latin():
    text = "The committee reviewed the budget carefully today और कुछ"
    assert detect_language(text).language == "en"


def test_undetermined_guess_has_no_scores():
    assert detect_language("12 34").scores == {}


def test_title_rejects_overlong_heading_but_accepts_the_limit():
    assert extract_title(["A" * 121]) is None
    assert extract_title(["A" * 120]) == ("A" * 120, "heading")


def test_parse_date_fragment_rejects_impossible_calendar_dates():
    assert parse_date_fragment("2024-02-30") is None
    assert parse_date_fragment("2024-02-29") == "2024-02-29"
    assert parse_date_fragment("2023-02-29") is None


def test_count_pages_of_a_lone_separator_is_zero():
    assert count_pages("\f") == 0
    assert count_pages("single page") == 1


def test_metadata_reads_lines_after_form_feeds():
    text = "Intro\fVersion 7.3 release notes\fbody"
    metadata = extract_metadata(text)
    assert metadata.version == "7.3"
    assert metadata.page_count == 3


def test_extract_version_accepts_short_ver_prefix():
    assert extract_version(["ver 2 of the spec"]) == ("2", "ver 2")
