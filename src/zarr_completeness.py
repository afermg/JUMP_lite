"""Chunk-completeness checks for local Zarr v2/v3 directory stores.

Zarr treats an absent chunk object as "all fill_value". For image stores this
means an interrupted write (array metadata created, chunk never written) reads
back as a black image instead of failing. That is how 119 JUMP-lite MQ sites
became silent zero images. These helpers derive the full chunk-key set from
each array's metadata and require every key to exist as a non-empty file.

Usage (read-only, nonzero exit if anything is incomplete)::

    python src/zarr_completeness.py STORE.zarr [STORE.zarr ...] [--json report.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class IncompleteZarrError(RuntimeError):
    """A Zarr array is missing chunk objects (would silently read as fill)."""


@dataclass
class ArrayReport:
    path: str
    zarr_format: int | None
    expected_chunks: int = 0
    missing_chunks: list[str] = field(default_factory=list)
    empty_chunks: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def complete(self) -> bool:
        return not (self.missing_chunks or self.empty_chunks or self.error)


def _read_json(path: Path) -> dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)


def array_metadata(path: Path) -> tuple[int, dict[str, Any]] | None:
    """Return ``(zarr_format, metadata)`` if ``path`` is an array node."""
    v2 = path / ".zarray"
    if v2.is_file():
        return 2, _read_json(v2)
    v3 = path / "zarr.json"
    if v3.is_file():
        metadata = _read_json(v3)
        if metadata.get("node_type") == "array":
            return 3, metadata
    return None


def is_group(path: Path) -> bool:
    if (path / ".zgroup").is_file():
        return True
    v3 = path / "zarr.json"
    return v3.is_file() and _read_json(v3).get("node_type") == "group"


def expected_chunk_keys(zarr_format: int, metadata: dict[str, Any]) -> Iterator[str]:
    """Yield every chunk key (relative to the array dir) implied by metadata."""
    shape = tuple(metadata["shape"])
    if zarr_format == 2:
        chunks = tuple(metadata["chunks"])
        separator = metadata.get("dimension_separator") or "."
        prefix = ""
    elif zarr_format == 3:
        grid = metadata["chunk_grid"]
        if grid.get("name") != "regular":
            raise ValueError(f"unsupported chunk grid: {grid.get('name')}")
        chunks = tuple(grid["configuration"]["chunk_shape"])
        encoding = metadata.get("chunk_key_encoding", {"name": "default"})
        config = encoding.get("configuration", {})
        if encoding.get("name") == "default":
            separator = config.get("separator", "/")
            prefix = "c" + separator
        elif encoding.get("name") == "v2":
            separator = config.get("separator", ".")
            prefix = ""
        else:
            raise ValueError(f"unsupported chunk key encoding: {encoding}")
    else:
        raise ValueError(f"unsupported zarr_format: {zarr_format}")
    if len(chunks) != len(shape):
        raise ValueError(f"chunk rank {chunks} does not match shape {shape}")
    if not shape:
        yield "c" if prefix else "0"
        return
    grid_shape = [math.ceil(s / c) if s else 0 for s, c in zip(shape, chunks)]
    for index in itertools.product(*(range(n) for n in grid_shape)):
        yield prefix + separator.join(str(i) for i in index)


def check_array(path: Path | str) -> ArrayReport:
    """Check one array directory; never raises for data defects."""
    path = Path(path)
    try:
        found = array_metadata(path)
    except (OSError, ValueError) as error:
        return ArrayReport(str(path), None, error=f"unreadable metadata: {error}")
    if found is None:
        return ArrayReport(str(path), None, error="no array metadata")
    zarr_format, metadata = found
    report = ArrayReport(str(path), zarr_format)
    try:
        keys = list(expected_chunk_keys(zarr_format, metadata))
    except (KeyError, TypeError, ValueError) as error:
        report.error = f"invalid array metadata: {error}"
        return report
    report.expected_chunks = len(keys)
    flat = all("/" not in key for key in keys)
    if flat:
        # One directory listing instead of one stat per chunk.
        try:
            with os.scandir(path) as entries:
                sizes = {
                    entry.name: entry.stat().st_size
                    for entry in entries
                    if entry.is_file(follow_symlinks=False)
                }
        except OSError as error:
            report.error = f"cannot list array: {error}"
            return report
        for key in keys:
            size = sizes.get(key)
            if size is None:
                report.missing_chunks.append(key)
            elif size == 0:
                report.empty_chunks.append(key)
    else:
        for key in keys:
            try:
                size = (path / key).stat().st_size
            except FileNotFoundError:
                report.missing_chunks.append(key)
                continue
            if size == 0:
                report.empty_chunks.append(key)
    return report


def require_complete_array(path: Path | str) -> None:
    """Raise :class:`IncompleteZarrError` unless every chunk is present."""
    report = check_array(path)
    if not report.complete:
        raise IncompleteZarrError(
            f"incomplete Zarr array {report.path}: "
            f"missing={report.missing_chunks[:5]} "
            f"({len(report.missing_chunks)}/{report.expected_chunks}), "
            f"empty={report.empty_chunks[:5]}, error={report.error}"
        )


def open_array_strict(path: Path | str, **kwargs: Any):
    """``zarr.open_array(mode='r')`` that refuses arrays with missing chunks."""
    import zarr

    require_complete_array(path)
    return zarr.open_array(str(path), mode="r", **kwargs)


def require_complete_position(position: Any) -> None:
    """Guard an aliby MonoZarr position ``{"path": store, "key": site}``.

    aliby opens the site lazily through zarr/dask, which zero-fills absent
    chunks; call this before segmentation/featurization so a missing chunk
    raises instead of producing empty masks and zero-row profiles. Positions
    that are not Zarr sites (raw TIFF inputs) are ignored.
    """
    if not isinstance(position, dict) or "key" not in position:
        return
    store = position.get("path")
    if store is None:
        return
    site = Path(store) / str(position["key"])
    if site.is_dir() or Path(store).suffix == ".zarr":
        require_complete_array(site)


def iter_arrays(store: Path | str, names: Iterable[str] | None = None) -> Iterator[Path]:
    """Yield array directories in a store (recursing through groups).

    If ``names`` is given, yield exactly ``store/name`` for each name so that a
    missing site directory is reported too.
    """
    store = Path(store)
    if names is not None:
        for name in names:
            yield store / name
        return
    if array_metadata(store) is not None:
        yield store
        return
    with os.scandir(store) as entries:
        children = sorted(
            entry.name
            for entry in entries
            if entry.is_dir(follow_symlinks=False) and not entry.name.startswith(".")
        )
    for name in children:
        child = store / name
        if is_group(child):
            yield from iter_arrays(child)
        else:
            # Arrays, and directories without metadata (reported as errors).
            yield child


def audit_store(
    store: Path | str, names: Iterable[str] | None = None
) -> dict[str, Any]:
    """Return a JSON-serialisable completeness report for a store."""
    store = Path(store)
    arrays = 0
    expected = 0
    incomplete: list[dict[str, Any]] = []
    for path in iter_arrays(store, names):
        arrays += 1
        if names is not None and not path.is_dir():
            report = ArrayReport(str(path), None, error="array directory missing")
        else:
            report = check_array(path)
        expected += report.expected_chunks
        if not report.complete:
            item = asdict(report)
            item["path"] = os.path.relpath(report.path, store)
            incomplete.append(item)
    return {
        "store": str(store),
        "arrays": arrays,
        "expected_chunks": expected,
        "incomplete_arrays": len(incomplete),
        "missing_chunks": sum(len(i["missing_chunks"]) for i in incomplete),
        "empty_chunks": sum(len(i["empty_chunks"]) for i in incomplete),
        "errors": sum(i["error"] is not None for i in incomplete),
        "incomplete": incomplete,
    }


def require_complete_store(
    store: Path | str, names: Iterable[str] | None = None
) -> dict[str, Any]:
    report = audit_store(store, names)
    if report["incomplete_arrays"]:
        sample = [item["path"] for item in report["incomplete"][:5]]
        raise IncompleteZarrError(
            f"{report['incomplete_arrays']} incomplete array(s) in {store} "
            f"({report['missing_chunks']} missing, {report['empty_chunks']} empty "
            f"chunks, {report['errors']} errors); e.g. {sample}"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stores", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="write the full report here")
    args = parser.parse_args(argv)
    reports = []
    for store in args.stores:
        report = audit_store(store)
        reports.append(report)
        print(
            f"{store}: arrays={report['arrays']} "
            f"incomplete={report['incomplete_arrays']} "
            f"missing_chunks={report['missing_chunks']} "
            f"empty_chunks={report['empty_chunks']} errors={report['errors']}",
            flush=True,
        )
        for item in report["incomplete"][:20]:
            print(
                f"  {item['path']}: missing={item['missing_chunks'][:4]} "
                f"empty={item['empty_chunks'][:4]} error={item['error']}"
            )
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1) + "\n")
    return 1 if any(r["incomplete_arrays"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
