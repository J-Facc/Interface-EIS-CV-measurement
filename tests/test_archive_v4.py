"""Archive v4 (phase 7) : nouvelles données relues SANS recalcul, CSV lisibles, archive v3 relue.

* aller-retour STRICT de la table des pics, des indicateurs KK et des calculs optionnels (PFRT,
  dual fit, recoupement), aucune fonction de calcul appelée pendant la relecture ;
* CSV v4 lisibles hors de l'application, tous listés dans le manifeste avec leur SHA-256 ;
* une VRAIE archive v3 (produite par le code de main, ``tests/data/archive_v3_from_main.zip``) se
  relit et s'affiche ; une archive corrompue lève ``ArchiveError``.
"""

import copy
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from core.drt_optional import CROSSCHECK, DUAL_FIT, PFRT
from exports.archive import MANIFEST, ArchiveError, read_archive, write_archive
from tests.synthetic_data import make_config
from tests.test_drt_optional import _fake_pfrt
from tests.test_process_families import _drifting

V3_ARCHIVE = Path(__file__).parent / "data" / "archive_v3_from_main.zip"


@pytest.fixture(scope="module")
def _session():
    from tests.v3_data import build_session
    return build_session()


@pytest.fixture
def full(_session):
    """Session v4 complète : pics, KK, PFRT, dual fit (familles qui dérivent), recoupement."""
    exp, ms, res = copy.deepcopy(_session)
    _drifting(res, el=1)
    key = "EIS_C1_E1_probe_mean"
    sp = res.eis.spectra[key]
    p = _fake_pfrt()(sp, factors=tuple(np.logspace(-1, 1, 11)))
    rng = np.random.default_rng(0)
    p.update(curve_abs=list(rng.random(len(p["tau"]))), curve_norm=list(rng.random(len(p["tau"]))),
             gamma_base=list(rng.random(len(p["tau"]))), tau_ensemble=p["tau"],
             ensemble=[list(rng.random(len(p["tau"]))) for _ in range(11)], weights_rel=list(rng.random(11)))
    sp.drt.extras[PFRT] = p
    sp.drt.extras[CROSSCHECK] = {"peak_tau": [3e-3], "mode": "optimize", "tau": list(np.logspace(-6, 1, 50)),
                                 "gamma": list(rng.random(50)), "duration_s": 1.5}
    sp.drt.extras["optional_errors"] = {"pfrt": "ancien échec"}
    return exp, ms, res


def _forbid_computations(monkeypatch):
    import core.analysis
    import core.pipeline
    import drt.engine
    import drt.engine_bayes
    import drt.engine_hybdrt
    import fits.orazem_fit

    def forbidden(*a, **k):
        raise AssertionError("un calcul a été relancé au rechargement")
    for mod, name in ((fits.orazem_fit, "fit_spectrum"), (drt.engine, "fit_drt"), (drt.engine, "run_pfrt"),
                      (drt.engine, "run_dual_fit"), (drt.engine_bayes, "fit_drt"), (drt.engine_hybdrt, "fit_drt"),
                      (drt.engine_hybdrt, "fit_base"), (core.pipeline, "_analyze_group"),
                      (core.analysis, "drt_task"), (core.analysis, "drt_extras_task"),
                      (core.analysis, "eis_group_task")):
        monkeypatch.setattr(mod, name, forbidden)


def test_v4_round_trip_is_strict_and_recomputes_nothing(full, monkeypatch):
    exp, ms, res = full
    data = write_archive(exp, ms, res, make_config())
    _forbid_computations(monkeypatch)
    _e, _m, back = read_archive(data)
    assert set(back.eis.spectra) == set(res.eis.spectra)
    for k, sp in res.eis.spectra.items():
        b = back.eis.spectra[k]
        assert b.meta() == sp.meta(), k                             # extras, kk_details, pics… à l'identique
        if sp.drt is None:
            continue
        for kind in (PFRT, DUAL_FIT, CROSSCHECK):
            if kind in sp.drt.extras:
                a, c = sp.drt.extras[kind], b.drt.extras[kind]
                for field, val in a.items():
                    if isinstance(val, list) and val and isinstance(val[0], (float, int)):
                        assert np.allclose(c[field], val, rtol=0, atol=0), (k, kind, field)
        if sp.drt.peaks is not None:
            assert b.drt.peaks.rows == sp.drt.peaks.rows and b.drt.peaks.bounds_idx == sp.drt.peaks.bounds_idx
        assert b.kk_details == sp.kk_details
    # Les vues relues donnent les mêmes familles et le même étalonnage par famille.
    from core.calibration import family_calibration
    from core.process_families import track_families
    a = family_calibration(res, exp, track_families(res, exp, "miR-21"))
    b = family_calibration(back, _e, track_families(back, _e, "miR-21"))
    assert [c.label for c in a] == [c.label for c in b]
    num = (lambda cs: np.array([[np.nan if v is None else v for v in (c.slope, c.r2)] for c in cs], dtype=float))
    assert np.allclose(num(a), num(b), equal_nan=True, rtol=0, atol=0)
    assert np.allclose([lv.std for c in a for lv in c.levels], [lv.std for c in b for lv in c.levels],
                       equal_nan=True, rtol=0, atol=0)


def test_v4_csv_are_listed_checksummed_and_readable(full):
    exp, ms, res = full
    data = write_archive(exp, ms, res, make_config())
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        man = json.loads(zf.read(MANIFEST))
        listed = {f["path"] for f in man["files"]}
        assert man["schema_version"] == 4
        expected = {"results/drt_peaks_all.csv", "results/drt_peaks_summary.csv", "results/kk_indicators.csv",
                    "results/optional_status.csv", "results/pfrt/EIS_C1_E1_probe_mean.csv",
                    "results/pfrt/EIS_C1_E1_probe_mean_ensemble.csv",
                    "results/dual_fit/EIS_C1_E1_probe_mean_candidates.csv",
                    "results/dual_fit/EIS_C1_E1_probe_mean_processes.csv",
                    "results/dual_fit/EIS_C1_E1_probe_mean_gamma.csv",
                    "results/crosscheck/EIS_C1_E1_probe_mean.csv", "results/families/miR-21_processes.csv",
                    "results/families/miR-21_stats.csv", "results/calibration_family.csv"}
        assert expected <= listed and listed <= set(zf.namelist())
        assert any(p.startswith("results/kk/") for p in listed)

        def rows(path):
            return list(csv.DictReader(io.StringIO(zf.read(path).decode("utf-8"))))
        peaks = rows("results/drt_peaks_all.csv")
        n_peaks = sum(len(s.drt.peaks.rows) for s in res.eis.spectra.values() if s.drt is not None and s.drt.peaks)
        assert len(peaks) == n_peaks and {"tau_peak_s", "R_peak_Ohm", "R_fit_Ohm"} <= set(peaks[0])
        pf = rows("results/pfrt/EIS_C1_E1_probe_mean.csv")
        assert float(pf[0]["PFRT_prob"]) == res.eis.spectra["EIS_C1_E1_probe_mean"].drt.extras[PFRT]["curve_abs"][0]
        ens = rows("results/pfrt/EIS_C1_E1_probe_mean_ensemble.csv")
        assert sum(c.startswith("gamma_factor") for c in ens[0]) == 11
        kk = rows("results/kk_indicators.csv")
        assert len(kk) == len(res.eis.spectra) and {"Verdict KK", "M", "RMS (%)"} <= set(kk[0])
        cal = rows("results/calibration_family.csv")
        assert {r["Grandeur"] for r in cal} == {"log10(R / R_probe)", "(R − R_probe) / R_probe"}
        assert {r["Vue"] for r in cal} == {"biomarker", "electrode"}


def test_a_corrupted_v4_file_is_refused_cleanly(full):
    exp, ms, res = full
    data = write_archive(exp, ms, res, make_config())
    src = zipfile.ZipFile(io.BytesIO(data))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n in src.namelist():
            b = src.read(n)
            if n == "results/pfrt/EIS_C1_E1_probe_mean.csv":
                b = b.replace(b"0.", b"1.", 1)
            zf.writestr(n, b)
    with pytest.raises(ArchiveError, match="Somme de contrôle"):
        read_archive(buf.getvalue())
    with pytest.raises(ArchiveError):
        read_archive(data[: len(data) // 2])
    man = json.loads(src.read(MANIFEST))
    man["schema_version"] = 5
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n in src.namelist():
            zf.writestr(n, json.dumps(man) if n == MANIFEST else src.read(n))
    with pytest.raises(ArchiveError, match="versions 3, 4"):
        read_archive(buf.getvalue())


def test_a_real_v3_archive_from_main_is_still_readable(monkeypatch):
    """Archive produite par le code de main (avant v4) : relue sans recalcul, données v4 absentes."""
    data = V3_ARCHIVE.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert json.loads(zf.read(MANIFEST))["schema_version"] == 3
    _forbid_computations(monkeypatch)
    exp, ms, res = read_archive(data)
    assert exp.name == "essai" and len(ms) > 0 and res is not None
    drts = [s.drt for s in res.eis.spectra.values() if s.drt is not None]
    assert drts and all(d.extras == {} and d.peaks is None and d.engine == "bayes_drt2" for d in drts)
    assert all(s.kk_details == {} for s in res.eis.spectra.values())
    # Les vues v4 s'en accommodent (rien à montrer, aucune erreur).
    from core.drt_views import kk_view, peaks_view, pfrt_view
    sp = next(s for s in res.eis.spectra.values() if s.drt is not None)
    assert peaks_view(sp) is None and pfrt_view(sp) is None and kk_view(sp) is None
    # Et se réécrivent en v4.
    _e, _m, again = read_archive(write_archive(exp, ms, res, make_config()))
    assert set(again.eis.spectra) == set(res.eis.spectra)


def test_the_analysis_page_shows_a_v3_archive_without_error():
    from streamlit.testing.v1 import AppTest

    from core import app_state as S
    exp, ms, res = read_archive(V3_ARCHIVE.read_bytes())
    at = AppTest.from_string("import streamlit as st\nfrom core import app_state as S\nfrom ui import page_analysis\n"
                             "S.init_state(st.session_state)\npage_analysis.render()\n", default_timeout=120)
    state = {}
    S.init_state(state)
    S.load_archive_state(state, exp, ms, res)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception
