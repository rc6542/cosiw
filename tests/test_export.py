"""The release export refuses text; the public tables reproduce the paper's tables."""

from __future__ import annotations

import pytest
from conftest import load_script

export = load_script("90_export_release")


def test_accepts_ids_labels_numbers_and_short_spans():
    columns = ("tweet_id", "label", "p_yes", "span_a")
    rows = [{"tweet_id": "1595604388038737921", "label": "YES", "p_yes": "7.3e-05", "span_a": "their own actions"}]
    export.check_table("t", columns, rows)


@pytest.mark.parametrize(
    "value",
    ["a whole sentence of a post", "これはテストの文章です", "YES\nNO", "naïve"],
)
def test_rejects_free_text_outside_span_columns(value):
    with pytest.raises(ValueError):
        export.check_table("t", ("label",), [{"label": value}])


@pytest.mark.parametrize(
    "column",
    [
        "original_ja",
        "grok_translation",
        "text",
        "ja_reason",
        "annotation_raw",
        "text_sha256",
        "ja_chars",
        "delta_has_link",
    ],
)
def test_rejects_text_and_text_derived_columns(column):
    with pytest.raises(ValueError):
        export.check_table("t", (column,), [{column: "0"}])


def test_rejects_long_spans():
    with pytest.raises(ValueError):
        export.check_table("t", ("span_a",), [{"span_a": "x" * (export.MAX_SPAN_CHARS + 1)}])


def test_every_schema_passes_its_own_column_check():
    for name, (columns, _) in export.SCHEMAS.items():
        assert not [c for c in columns if export.DENIED_COLUMN.search(c)], name
        assert set(export.BUILDERS) == set(export.SCHEMAS)


def test_export_and_public_reproduction(data_root, tmp_path):
    """Build every public table from the study data and recompute two paper tables from them."""
    tables = {
        name: export.select(export.BUILDERS[name](data_root), cols, name) for name, (cols, _) in export.SCHEMAS.items()
    }

    # write every table to a temporary public folder
    for name, rows in tables.items():
        export.check_table(name, export.SCHEMAS[name][0], rows)
        (tmp_path / f"{name}.csv").write_bytes(
            export.csv_bytes(rows, list(export.SCHEMAS[name][0]), bom=False, lineterminator="\n")
        )

    # phrase-change counts and two ap values from the paper
    reproduce = load_script("91_reproduce_from_public")
    changes = {
        (r["sample"], r["provider"]): (r["posts_changed"], r["posts"]) for r in reproduce.phrase_changes(tmp_path)
    }
    assert changes == {
        ("phrase16", "gpt"): (2, 16),
        ("phrase16", "gemini"): (4, 16),
        ("followup20", "gpt"): (3, 20),
        ("followup20", "gemini"): (2, 20),
    }
    ap = {(r["provider"], r["inputs"]): round(r["average_precision"], 3) for r in reproduce.prediction_ap(tmp_path)}
    assert ap[("gpt", "style_and_qi")] == 0.208 and ap[("gemini", "constant")] == 0.089
