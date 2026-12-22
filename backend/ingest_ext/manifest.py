"""Incremental ingestion manifest: content hashes of source files between runs.

A manifest maps each source file, keyed by its POSIX path relative to a root
directory, to the SHA-256 digest and size of its content. Comparing the current
directory scan with the manifest saved by the previous run tells the pipeline
which files are new, which changed content, which are unchanged and which were
deleted. Only new and changed files need to be re-ingested.

Manifests are stored as JSON. Writes go to a temporary file in the same
directory and are moved into place with ``os.replace``, so a crash never leaves
a half-written manifest behind.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
DEFAULT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".html"})
DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset({"__pycache__", "node_modules", "venv", ".venv"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """Raised when a manifest file exists but cannot be understood."""


@dataclass(frozen=True)
class FileRecord:
    """Content fingerprint of one source file."""

    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        if not self.path or self.path.startswith("/") or "\\" in self.path:
            raise ValueError(f"file path must be a relative POSIX path, got {self.path!r}")
        if not _SHA256_RE.match(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex characters, got {self.sha256!r}")
        if self.size < 0:
            raise ValueError(f"size must not be negative, got {self.size}")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form of the record."""
        return {"sha256": self.sha256, "size": self.size}

    @classmethod
    def from_dict(cls, path: str, data: Mapping[str, Any]) -> FileRecord:
        """Rebuild a record from its JSON form, validating the fields."""
        try:
            sha256 = data["sha256"]
            size = data["size"]
        except (KeyError, TypeError) as exc:
            raise ManifestError(f"record for {path!r} is missing a field") from exc
        if not isinstance(size, int) or isinstance(size, bool):
            raise ManifestError(f"size for {path!r} must be an integer")
        try:
            return cls(path=path, sha256=sha256, size=size)
        except ValueError as exc:
            raise ManifestError(str(exc)) from exc


@dataclass
class Manifest:
    """A set of file records keyed by relative path."""

    files: dict[str, FileRecord] = field(default_factory=dict)
    version: int = MANIFEST_VERSION

    def __len__(self) -> int:
        return len(self.files)

    def __contains__(self, path: object) -> bool:
        return path in self.files

    def get(self, path: str) -> FileRecord | None:
        """The record for ``path``, or None."""
        return self.files.get(path)

    def total_bytes(self) -> int:
        """Sum of the sizes of every recorded file."""
        return sum(record.size for record in self.files.values())

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form with files in sorted path order."""
        return {
            "version": self.version,
            "files": {path: self.files[path].to_dict() for path in sorted(self.files)},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Manifest:
        """Rebuild a manifest from parsed JSON, rejecting unknown versions and bad shapes."""
        if not isinstance(data, Mapping):
            raise ManifestError("manifest root must be a JSON object")
        version = data.get("version")
        if version != MANIFEST_VERSION:
            raise ManifestError(f"unsupported manifest version {version!r}")
        raw_files = data.get("files")
        if not isinstance(raw_files, Mapping):
            raise ManifestError("manifest 'files' must be a JSON object")
        files = {
            path: FileRecord.from_dict(path, record)
            for path, record in raw_files.items()
        }
        return cls(files=files, version=MANIFEST_VERSION)


@dataclass
class ChangeSet:
    """Difference between two manifests, with every path in sorted order."""

    new: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        """True if anything is new, changed or deleted."""
        return bool(self.new or self.changed or self.deleted)

    @property
    def to_process(self) -> list[str]:
        """Paths that must be (re-)ingested: new and changed files, sorted."""
        return sorted([*self.new, *self.changed])

    def counts(self) -> dict[str, int]:
        """How many paths fall into each category."""
        return {
            "new": len(self.new),
            "changed": len(self.changed),
            "unchanged": len(self.unchanged),
            "deleted": len(self.deleted),
        }


def hash_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """Hex SHA-256 of a file's bytes, read in ``chunk_size`` pieces."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_extensions(extensions: Iterable[str]) -> frozenset[str]:
    normalised = set()
    for ext in extensions:
        ext = ext.strip().lower()
        if not ext:
            continue
        normalised.add(ext if ext.startswith(".") else f".{ext}")
    if not normalised:
        raise ValueError("at least one file extension is required")
    return frozenset(normalised)


def scan_directory(
    root: str | os.PathLike[str],
    extensions: Iterable[str] = DEFAULT_EXTENSIONS,
    excluded_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRS,
) -> Manifest:
    """Hash every matching file under ``root`` (recursively) and return a manifest.

    Hidden directories, ``excluded_dirs`` and symbolic links are skipped. Extension
    matching is case-insensitive. Raises ``NotADirectoryError`` when ``root`` is not
    a directory.
    """
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"source directory does not exist: {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"source path is not a directory: {base}")
    wanted = _normalise_extensions(extensions)
    skipped = set(excluded_dirs)
    files: dict[str, FileRecord] = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in skipped and not d.startswith("."))
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.suffix.lower() not in wanted or full.is_symlink() or not full.is_file():
                continue
            relative = full.relative_to(base).as_posix()
            files[relative] = FileRecord(
                path=relative,
                sha256=hash_file(full),
                size=full.stat().st_size,
            )
    logger.debug("scanned %d files under %s", len(files), base)
    return Manifest(files=files)


def diff_manifests(previous: Manifest, current: Manifest) -> ChangeSet:
    """Compare two manifests. A file is changed only when its SHA-256 differs."""
    changes = ChangeSet()
    for path in sorted(current.files):
        old = previous.files.get(path)
        if old is None:
            changes.new.append(path)
        elif old.sha256 != current.files[path].sha256:
            changes.changed.append(path)
        else:
            changes.unchanged.append(path)
    changes.deleted = sorted(path for path in previous.files if path not in current.files)
    return changes


def save_manifest(manifest: Manifest, path: str | os.PathLike[str]) -> Path:
    """Write ``manifest`` to ``path`` atomically and return the target path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise
    logger.info("saved manifest with %d files to %s", len(manifest), target)
    return target


def load_manifest(path: str | os.PathLike[str]) -> Manifest:
    """Read a manifest from ``path``. A missing file yields an empty manifest.

    Raises ``ManifestError`` if the file exists but is not valid JSON or does not
    match the expected layout.
    """
    source = Path(path)
    if not source.exists():
        return Manifest()
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest {source} is not valid JSON: {exc}") from exc
    return Manifest.from_dict(data)


class ManifestStore:
    """Two-phase incremental ingestion: ``plan`` against the saved manifest, then ``commit``.

    ``plan`` scans the source directory and reports what changed since the last
    commit, without writing anything. ``commit`` saves the scan just planned.
    Commit only after the changed files have been ingested successfully, so a
    failed run is retried next time instead of being silently skipped.
    """

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        source_root: str | os.PathLike[str],
        extensions: Iterable[str] = DEFAULT_EXTENSIONS,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.source_root = Path(source_root)
        self.extensions = tuple(sorted(_normalise_extensions(extensions)))
        self._pending: Manifest | None = None

    def plan(self) -> ChangeSet:
        """Scan the source directory and return the changes since the saved manifest."""
        previous = load_manifest(self.manifest_path)
        current = scan_directory(self.source_root, self.extensions)
        self._pending = current
        changes = diff_manifests(previous, current)
        logger.info("ingestion plan: %s", changes.counts())
        return changes

    def commit(self) -> Manifest:
        """Persist the manifest from the last ``plan`` call and return it.

        Raises ``RuntimeError`` if ``plan`` has not been called.
        """
        if self._pending is None:
            raise RuntimeError("commit() called before plan()")
        save_manifest(self._pending, self.manifest_path)
        committed = self._pending
        self._pending = None
        return committed
