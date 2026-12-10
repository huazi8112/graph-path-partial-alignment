"""Small invented CSVs only; no source files or anatomical references are opened."""

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr  # type: ignore[import-untyped]

from paper2_alignment.merfish_table import TableRoles, parse_merfish_table


def _roles() -> TableRoles:
    return TableRoles(
        id_column="cell",
        coordinate_columns=("x", "y"),
        gene_columns=("g_b", "g_a"),
        blank_columns=("Blank",),
        excluded_columns=("STalign_x", "STalign_y", "affine_x", "affine_y"),
    )


def _write(path: Path, rows: list[list[str]], header: list[str] | None = None) -> Path:
    columns = header or [
        "cell",
        "x",
        "y",
        "g_a",
        "g_b",
        "Blank",
        "STalign_x",
        "STalign_y",
        "affine_x",
        "affine_y",
    ]
    stream = (
        gzip.open(path, "wt", encoding="utf-8", newline="")
        if path.suffix == ".gz"
        else path.open("wt", encoding="utf-8", newline="")
    )
    with stream as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def _row(cell: str = "0001", gene: str = "2.0") -> list[str]:
    return [cell, "1.5", "-3", gene, "0.0", "1", "NaN", "invalid", "Infinity", "not_numeric"]


def test_stream_gzip_sparse_roles_ids_zero_rows_and_excluded_text(tmp_path: Path) -> None:
    rows = [
        _row("001"),
        ["0001", "2", "4", "0", "0.0", "0", "bad", "bad", "bad", "bad"],
        _row("001", "3e0"),
    ]
    parsed = parse_merfish_table(_write(tmp_path / "invented.csv.gz", rows), _roles())
    assert isspmatrix_csr(parsed.gene_counts) and isspmatrix_csr(parsed.blank_counts)
    assert parsed.gene_counts.dtype == np.int64
    assert parsed.coordinates.dtype == np.float64 and parsed.coordinates.shape == (3, 2)
    assert parsed.cell_id_tokens.dtype.kind == "U"
    assert parsed.cell_id_tokens.tolist() == ["001", "0001", "001"]
    np.testing.assert_array_equal(parsed.gene_counts.toarray(), [[0, 2], [0, 0], [0, 3]])
    np.testing.assert_array_equal(parsed.blank_counts.toarray(), [[1], [0], [1]])
    assert parsed.diagnostics["duplicate_id_occurrences_after_first"] == 1
    assert parsed.diagnostics["zero_gene_library_rows"] == 1
    assert parsed.diagnostics["zero_gene_and_blank_library_rows"] == 1
    assert parsed.diagnostics["combined_count_total"] == 7
    assert "not independently verified" in str(parsed.diagnostics["id_identity_status"])
    assert not hasattr(parsed, "excluded_values")


def test_count_larger_than_float_exact_integer_range_is_not_rounded(tmp_path: Path) -> None:
    row = _row(gene="9007199254740993.0")
    row[5] = "0"
    result = parse_merfish_table(_write(tmp_path / "exact.csv", [row]), _roles())
    assert result.gene_counts[0, 1] == 9007199254740993


@pytest.mark.parametrize(
    "token", ["0.5", "-1", "NaN", "Infinity", "1.000000000000000000001", "9223372036854775808"]
)
def test_invalid_count_is_rejected_exactly(tmp_path: Path, token: str) -> None:
    with pytest.raises(ValueError, match="count|Count"):
        parse_merfish_table(_write(tmp_path / "bad.csv.gz", [_row(gene=token)]), _roles())


@pytest.mark.parametrize("coordinate", ["NaN", "inf", "not_a_number"])
def test_invalid_original_coordinate_raises(tmp_path: Path, coordinate: str) -> None:
    row = _row()
    row[1] = coordinate
    with pytest.raises(ValueError, match="coordinate"):
        parse_merfish_table(_write(tmp_path / "coords.csv", [row]), _roles())


def test_combined_count_total_is_checked_before_sparse_integer_arithmetic(tmp_path: Path) -> None:
    row = _row(gene=str(2**63 - 1))
    row[5] = "0"
    result = parse_merfish_table(_write(tmp_path / "maximum.csv", [row]), _roles())
    assert result.diagnostics["combined_count_total"] == 2**63 - 1
    with pytest.raises(ValueError, match="total exceeds int64"):
        parse_merfish_table(_write(tmp_path / "overflow.csv", [row, _row(gene="0")]), _roles())


def test_header_covers_roles_exactly_and_row_lengths_match(tmp_path: Path) -> None:
    normal = [
        "cell",
        "x",
        "y",
        "g_a",
        "g_b",
        "Blank",
        "STalign_x",
        "STalign_y",
        "affine_x",
        "affine_y",
    ]
    for label, header in (
        ("missing", normal[:-1]),
        ("extra", normal + ["extra"]),
        ("duplicate", normal[:-1] + ["affine_x"]),
    ):
        with pytest.raises(ValueError, match="header"):
            parse_merfish_table(_write(tmp_path / (label + ".csv"), [], header), _roles())
    with pytest.raises(ValueError, match="field count"):
        parse_merfish_table(_write(tmp_path / "width.csv", [_row()[:-1]]), _roles())


def test_duplicate_role_names_and_empty_gene_role_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        TableRoles("cell", ("x", "y"), ("g", "g"), (), ())
    with pytest.raises(ValueError, match="disjoint"):
        TableRoles("cell", ("x", "y"), ("g",), ("g",), ())
    with pytest.raises(ValueError, match=">=1 gene"):
        TableRoles("cell", ("x", "y"), (), (), ())


def test_empty_table_and_header_only_table_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no CSV header"):
        parse_merfish_table(empty, _roles())
    with pytest.raises(ValueError, match="no observation"):
        parse_merfish_table(_write(tmp_path / "header.csv", []), _roles())


def test_anonymous_id_header_empty_tokens_and_no_blanks_are_preserved(tmp_path: Path) -> None:
    roles = TableRoles("", ("x", "y"), ("gene",), (), ())
    path = _write(tmp_path / "anonymous.csv", [["", "0", "0", "0"]], ["", "x", "y", "gene"])
    parsed = parse_merfish_table(path, roles)
    assert parsed.cell_id_tokens.tolist() == [""]
    assert parsed.blank_counts.shape == (1, 0)
    assert parsed.diagnostics["empty_id_tokens"] == 1
    assert parsed.diagnostics["zero_gene_library_rows"] == 1
