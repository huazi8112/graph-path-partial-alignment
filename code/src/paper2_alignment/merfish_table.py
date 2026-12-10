"""Stream explicitly classified MERFISH tables without derived-coordinate leakage.

No gene selection, normalization, row filtering, cross-table ID join, alignment
or landmark access is performed. Sparse count columns follow the supplied roles.
"""

from __future__ import annotations

import csv
import gzip
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

Diagnostics: TypeAlias = dict[str, int | float | str]
_INT64_MAX = int(np.iinfo(np.int64).max)
_DECIMAL_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


@dataclass(frozen=True)
class TableRoles:
    """Explicit disjoint column roles, independent of any observed count values.

    Count matrices follow gene_columns and blank_columns in exactly that order.
    coordinate_columns is (original_x, original_y), in unconverted stored units.
    An explicitly empty id_column is permitted for an anonymous CSV index header.
    All other names must be nonempty. Excluded columns are read only as CSV text;
    none of their strings are converted numerically or retained in parsed output.
    """

    id_column: str
    coordinate_columns: tuple[str, str]
    gene_columns: tuple[str, ...]
    blank_columns: tuple[str, ...]
    excluded_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        groups = (
            self.coordinate_columns,
            self.gene_columns,
            self.blank_columns,
            self.excluded_columns,
        )
        if (
            not isinstance(self.id_column, str)
            or any(not isinstance(group, tuple) for group in groups)
            or len(self.coordinate_columns) != 2
            or not self.gene_columns
            or any(not isinstance(name, str) or not name for group in groups for name in group)
        ):
            raise ValueError("Require explicit tuple roles, two coordinate columns and >=1 gene.")
        all_names = [self.id_column, *(name for group in groups for name in group)]
        if len(set(all_names)) != len(all_names):
            raise ValueError("Column roles must be disjoint and contain no duplicate names.")


@dataclass(frozen=True)
class ParsedMerfish:
    """Raw observation arrays; original cell-ID identity is not independently verified.

    coordinates is float64 (rows,2), cell_id_tokens is Unicode (rows,), and
    gene_counts/blank_counts are CSR int64 with columns ordered by TableRoles.
    Duplicate IDs and zero-library rows remain in their original row order.
    No strings from excluded columns occur in these outputs.
    """

    coordinates: NDArray[np.float64]
    cell_id_tokens: NDArray[np.str_]
    gene_counts: csr_matrix
    blank_counts: csr_matrix
    diagnostics: Diagnostics


def _count(token: str, row: int, column: str) -> int:
    """Parse a finite nonnegative integer exactly, without float intermediates."""
    text = token.strip()
    if text in ("0", "0.0"):
        return 0
    if text.isascii() and text.isdecimal():
        value = int(text)
        if value <= _INT64_MAX:
            return value
        raise ValueError(f"Count exceeds int64 at CSV row {row}, column {column!r}.")
    if not _DECIMAL_PATTERN.fullmatch(text):
        raise ValueError(f"Invalid count syntax at CSV row {row}, column {column!r}.")
    try:
        decimal = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid count at CSV row {row}, column {column!r}.") from exc
    if (
        not decimal.is_finite()
        or decimal < 0
        or decimal > _INT64_MAX
        or decimal != decimal.to_integral_value()
    ):
        raise ValueError(f"Count must be a nonnegative int64 at CSV row {row}, column {column!r}.")
    return int(decimal)


def parse_merfish_table(path: Path, roles: TableRoles) -> ParsedMerfish:
    """Stream a CSV or gzip CSV into raw coordinates, IDs and sparse integer counts.

    Header names must uniquely and exactly cover all explicit roles; extra,
    missing, duplicate or overlapping columns raise ValueError. Each data row
    must have the header's width. Original coordinates must be finite floats.
    Counts may use decimal/exponent notation only if their exact value is an
    integer in [0,int64_max]. Every per-row and combined gene+blank total is
    accumulated as Python integers and must also fit int64.

    Original ID strings, including leading zeros, whitespace and empty tokens,
    are retained. Repeated tokens are diagnosed, never joined or removed. Gene
    and blank zero-library rows are retained. The only dense arrays created are
    row-by-two coordinates and row-length IDs/CSR pointers; no dense count table
    is materialized. The path is not copied into public diagnostics.
    """
    if not isinstance(path, Path) or not isinstance(roles, TableRoles):
        raise ValueError("Require a pathlib.Path and validated TableRoles.")
    expected = {
        roles.id_column,
        *roles.coordinate_columns,
        *roles.gene_columns,
        *roles.blank_columns,
        *roles.excluded_columns,
    }
    coordinates: list[tuple[float, float]] = []
    identifiers: list[str] = []
    seen_ids: set[str] = set()
    duplicate_ids, empty_ids = 0, 0
    gene_data: list[int] = []
    gene_indices: list[int] = []
    gene_indptr = [0]
    blank_data: list[int] = []
    blank_indices: list[int] = []
    blank_indptr = [0]
    gene_total, blank_total = 0, 0
    zero_gene_rows, zero_all_rows = 0, 0
    is_gzip = path.suffix.lower() == ".gz"
    stream = (
        gzip.open(path, "rt", encoding="utf-8-sig", newline="")
        if is_gzip
        else path.open("rt", encoding="utf-8-sig", newline="")
    )
    with stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("The table is empty and has no CSV header.") from exc
        if len(set(header)) != len(header) or set(header) != expected:
            raise ValueError("CSV header must uniquely and exactly cover the explicit roles.")
        position = {name: i for i, name in enumerate(header)}
        id_index = position[roles.id_column]
        x_index, y_index = (position[name] for name in roles.coordinate_columns)
        gene_positions = [(position[name], name) for name in roles.gene_columns]
        blank_positions = [(position[name], name) for name in roles.blank_columns]
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row {row_number} has a different field count than the header."
                )
            try:
                xy = float(row[x_index]), float(row[y_index])
            except ValueError as exc:
                raise ValueError(f"Invalid original coordinates at CSV row {row_number}.") from exc
            if not np.isfinite(xy).all():
                raise ValueError(f"Original coordinates must be finite at CSV row {row_number}.")
            row_gene, row_blank = 0, 0
            for columns, data, indices, label in (
                (gene_positions, gene_data, gene_indices, "gene"),
                (blank_positions, blank_data, blank_indices, "blank"),
            ):
                subtotal = 0
                for matrix_column, (csv_column, name) in enumerate(columns):
                    value = _count(row[csv_column], row_number, name)
                    subtotal += value
                    if value:
                        data.append(value)
                        indices.append(matrix_column)
                if label == "gene":
                    row_gene = subtotal
                else:
                    row_blank = subtotal
            gene_total += row_gene
            blank_total += row_blank
            if gene_total + blank_total > _INT64_MAX:
                raise ValueError(f"Combined count total exceeds int64 at CSV row {row_number}.")
            token = row[id_index]
            duplicate_ids += int(token in seen_ids)
            empty_ids += int(token == "")
            seen_ids.add(token)
            identifiers.append(token)
            coordinates.append(xy)
            zero_gene_rows += int(row_gene == 0)
            zero_all_rows += int(row_gene + row_blank == 0)
            gene_indptr.append(len(gene_data))
            blank_indptr.append(len(blank_data))
    if not identifiers:
        raise ValueError("The CSV table has a header but no observation rows.")
    n = len(identifiers)
    gene_counts = csr_matrix(
        (
            np.asarray(gene_data, dtype=np.int64),
            np.asarray(gene_indices, dtype=np.int64),
            np.asarray(gene_indptr, dtype=np.int64),
        ),
        shape=(n, len(roles.gene_columns)),
        dtype=np.int64,
    )
    blank_counts = csr_matrix(
        (
            np.asarray(blank_data, dtype=np.int64),
            np.asarray(blank_indices, dtype=np.int64),
            np.asarray(blank_indptr, dtype=np.int64),
        ),
        shape=(n, len(roles.blank_columns)),
        dtype=np.int64,
    )
    diagnostics: Diagnostics = {
        "rows": n,
        "gene_columns": len(roles.gene_columns),
        "blank_columns": len(roles.blank_columns),
        "excluded_columns": len(roles.excluded_columns),
        "gene_nnz": int(gene_counts.nnz),
        "blank_nnz": int(blank_counts.nnz),
        "gene_count_total": gene_total,
        "blank_count_total": blank_total,
        "combined_count_total": gene_total + blank_total,
        "zero_gene_library_rows": zero_gene_rows,
        "zero_gene_and_blank_library_rows": zero_all_rows,
        "unique_id_tokens": len(seen_ids),
        "duplicate_id_occurrences_after_first": duplicate_ids,
        "empty_id_tokens": empty_ids,
        "table_format": "gzip_csv" if is_gzip else "csv",
        "id_identity_status": (
            "Raw tokens retained; biological identity not independently verified."
        ),
        "row_policy": "All original rows retained; no ID join or zero-library filtering.",
    }
    return ParsedMerfish(
        coordinates=np.asarray(coordinates, dtype=np.float64),
        cell_id_tokens=np.asarray(identifiers, dtype=np.str_),
        gene_counts=gene_counts,
        blank_counts=blank_counts,
        diagnostics=diagnostics,
    )
