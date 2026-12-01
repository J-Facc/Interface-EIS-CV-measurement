"""Rapports PDF et HTML v4 (phase 7) : sections de l'analyse DRT seulement si les résultats existent.

Pics, KK, PFRT, dual fit, comparaison des étapes, familles, étalonnage par famille ; textes d'aide
de l'application en sections repliables dans le HTML ; une archive v3 (sans données v4) ne produit
aucune section v4.
"""

import copy
import re
from pathlib import Path

import numpy as np
import pytest

from core.report_tables import drt_report_sections
from exports.archive import read_archive
from exports.report_html import build_html
from exports.report_pdf import build_pdf, pdf_plan
from tests.test_archive_v4 import V3_ARCHIVE
from tests.test_drt_optional import _fake_pfrt
from tests.test_process_families import _drifting


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf))


def v4_figure_count(experiment, results) -> int:
    """Nombre de figures Plotly que le rapport HTML consacre à l'analyse DRT v4."""
    from core.drt_comparison import comparison_view, decomposition_all_view, dispersion_view, family_steps_view
    from core.process_families import track_families
    n = 0
    eis = results.eis
    for kind, arg in drt_report_sections(results, experiment):
        if kind == "peaks":
            n += sum(1 for s in eis.spectra.values() if s.is_mean and (s.channel_id, s.electrode) == arg
                     and s.drt is not None and s.drt.peaks is not None and s.drt.peaks.rows)
        elif kind == "kk":
            n += sum(1 for s in eis.spectra.values() if s.is_mean and (s.channel_id, s.electrode) == arg
                     and (s.kk_details or {}).get("res_re_pct") is not None)
        elif kind == "pfrt":
            n += 3
        elif kind == "dual":
            n += 2
        elif kind == "comparison":
            bio = next(c.biomarker for c in experiment.channels if c.id == arg[0])
            v = comparison_view(results, *arg, tracking=track_families(results, experiment, bio))
            n += 3 + (1 if v["diffs"] else 0)
        elif kind == "families":
            bio, ch, el = arg
            tr = track_families(results, experiment, bio)
            n += sum(v is not None for v in (dispersion_view(results, tr, ch, el), family_steps_view(results, tr, ch, el),
                                             decomposition_all_view(results, tr, ch, el)))
        elif kind == "cal_family":
            n += 2
    return n


@pytest.fixture(scope="module")
def _session():
    from tests.v3_data import build_session
    return build_session()


@pytest.fixture
def full(_session):
    exp, ms, res = copy.deepcopy(_session)
    _drifting(res, el=1)
    sp = res.eis.spectra["EIS_C1_E1_probe_mean"]
    p = _fake_pfrt()(sp, factors=tuple(np.logspace(-1, 1, 11)))
    p.update(curve_norm=[0.5] * len(p["tau"]), gamma_base=[1.0] * len(p["tau"]), tau_ensemble=p["tau"],
             ensemble=[list(np.linspace(0, 1, len(p["tau"])))] * 11, weights_rel=list(np.linspace(0, 1, 11)))
    sp.drt.extras["pfrt"] = p
    return exp, ms, res


def test_v4_sections_appear_only_with_their_results(full, _session):
    exp, ms, res = full
    kinds = [k for k, _a in drt_report_sections(res, exp)]
    for k in ("peaks", "kk", "pfrt", "dual", "comparison", "families", "cal_family"):
        assert k in kinds, k
    assert ("pfrt", "EIS_C1_E1_probe_mean") in drt_report_sections(res, exp)
    assert sum(k == "dual" for k in kinds) == 4                         # 4 moyennes de C1·E1 seulement
    assert ("families", ("miR-21", 1, 1)) in drt_report_sections(res, exp)
    _e, _m, bare = copy.deepcopy(_session)
    bare_kinds = {k for k, _a in drt_report_sections(bare, _e)}
    assert bare_kinds <= {"peaks", "kk", "comparison"}                 # sans calcul optionnel : rien de plus


def test_pdf_has_one_page_per_planned_v4_page(full):
    exp, ms, res = full
    plan = pdf_plan(exp, ms, res)
    v4 = [k for k, _a in plan if k in ("peaks", "kk", "pfrt", "dual", "comparison", "families", "cal_family")]
    assert {"peaks", "kk", "pfrt", "dual", "comparison", "families", "cal_family"} <= set(v4)
    pdf = build_pdf(exp, ms, res)
    assert pdf.startswith(b"%PDF") and _pages(pdf) == len(plan)


def test_html_has_the_v4_figures_tables_and_help_sections(full):
    exp, ms, res = full
    page = build_html(exp, ms, res)
    assert page.count("* plotly.js v") == 1
    for sid in ("drt-guide", "pics-c1e1", "kk-c1e1", "pfrt-EIS_C1_E1_probe_mean", "dual-EIS_C1_E1_probe_mean",
                "cmp-c1e1", "fam-miR-21-c1e1", "calfam-miR-21"):
        assert f'id="{sid}"' in page and f'href="#{sid}"' in page, sid
    assert "<details><summary>📘 Guide de lecture de la DRT</summary>" in page
    assert page.count("<details>") >= 20
    import json
    for words in ("Dispersion des τ0", "Dual fit : plausibilité", "Carte des DRT", "Étalonnage par famille",
                  "Forme et position des DRT", "Pics de γ(τ)", "résidus Kramers-Kronig"):
        assert json.dumps(words)[1:-1] in page, words           # titres Plotly (JSON, accents échappés)


def test_a_v3_archive_gives_only_what_its_data_allow():
    """Archive v3 : ni pics, ni KK, ni calculs optionnels, ni familles enregistrés ; seule la comparaison
    des étapes (qui ne lit que les courbes DRT, présentes en v3) est produite."""
    exp, ms, res = read_archive(Path(V3_ARCHIVE).read_bytes())
    kinds = {k for k, _a in drt_report_sections(res, exp)}
    assert kinds == {"comparison"}
    plan = pdf_plan(exp, ms, res)
    assert {k for k, _a in plan} & {"peaks", "kk", "pfrt", "dual", "families", "cal_family"} == set()
    assert _pages(build_pdf(exp, ms, res)) == len(plan)
    page = build_html(exp, ms, res)
    assert 'id="cmp-c1e1"' in page and 'id="pics-c1e1"' not in page and 'id="kk-c1e1"' not in page
