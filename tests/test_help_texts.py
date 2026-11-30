"""Textes d'aide (``ui/help_texts.py``) : source unique, sans Streamlit, glossaires complets."""

import ast
from pathlib import Path

from core.drt_peaks import PEAK_COLUMNS, REPRODUCIBILITY_COLUMNS
from ui import help_texts as H

REPO = Path(__file__).resolve().parents[1]


def test_help_texts_import_nothing_but_the_standard_library():
    """Lu aussi par les exports (rapport HTML) : ni Streamlit ni calcul."""
    tree = ast.parse((REPO / "ui" / "help_texts.py").read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__"}, mods


def test_every_table_column_has_an_explanation_and_a_unit():
    assert set(PEAK_COLUMNS) == set(H.PEAK_GLOSSARY)
    assert set(REPRODUCIBILITY_COLUMNS) == set(H.REPRODUCIBILITY_GLOSSARY)
    for g in (H.PEAK_GLOSSARY, H.REPRODUCIBILITY_GLOSSARY, H.PEAK_TABLE_SUMMARY_GLOSSARY):
        for col, (meaning, unit) in g.items():
            assert meaning.strip() and unit.strip(), col


def test_how_to_read_menus_cover_the_required_points():
    """Chaque menu : ce que montre…, comment c'est calculé, comment lire, (surveiller), limites."""
    for text in (H.PEAKS_HOW_TO_READ, H.REPRODUCIBILITY_HOW_TO_READ, H.KK_HOW_TO_READ):
        assert text["title"].startswith("ℹ️")
        titles = [t for t, _ in text["sections"]]
        assert titles[0].startswith("Ce que montre") and "calcul" in titles[1]
        assert any(t.startswith(("Comment la lire", "Comment le lire")) for t in titles)
        assert titles[-1] == "Limites"
        md = H.how_to_read_markdown(text)
        assert all(f"**{t}.**" in md for t in titles)
    rows = H.glossary_rows(H.PEAK_GLOSSARY)
    assert rows[0] == {"Colonne": "Peak", "Signification": H.PEAK_GLOSSARY["Peak"][0], "Unité": "—"}


def test_kk_glossary_covers_the_kk_table_indicators():
    from core.report_tables import kk_rows
    from tests.v3_data import build_session

    _e, _m, res = build_session()
    cols = set(kk_rows(res)[0])
    assert set(H.KK_GLOSSARY) <= cols
    assert {"Verdict KK", "M", "µ", "RMS (%)", "max (%)"} == set(H.KK_GLOSSARY)

