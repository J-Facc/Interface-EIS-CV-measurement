# -*- coding: utf-8 -*-
"""Outils de validation (``tools/``) : regroupement des fichiers W15 et rapport de l'étude hybdrt."""

from pathlib import Path

import numpy as np
import pytest

from drt import engine as E
from tools.compare_engines import group_of, main as compare_main
from tools.run_hybdrt_study import report

ROOT = Path(__file__).resolve().parents[1]
_HAVE_HYBDRT, _WHY_HYB = E.engine_available("hybdrt")


@pytest.mark.parametrize("name, group", [
    ("test03 TF5283 ch8 W15 bare_03_PEIS_C02.txt", "test03 TF5283 ch8 W15 bare"),
    ("test07 TF5283 ch8 W15 target 18_06_PEIS_C02.txt", "test07 TF5283 ch8 W15 target 18"),
    ("D:/data/W15 probe_12_peis_c01.txt", "W15 probe"),
    ("sans_suffixe.txt", "sans_suffixe"),
])
def test_group_of_strips_eclab_tail(name, group):
    assert group_of(name) == group


def test_report_on_stored_results():
    text = report(ROOT / "drt" / "validation" / "results_hybdrt.jsonl")
    assert "A3" in text and "A4" in text


def _write_randles(folder: Path, step: str, rct: float, rep: int) -> None:
    f = np.logspace(5, -1, 50)
    z = 50 + rct / (1 + 1j * 2 * np.pi * f * rct * 1e-6)
    lines = ["freq/Hz\tRe(Z)/Ohm\t-Im(Z)/Ohm"] + [f"{a}\t{b.real}\t{-b.imag}" for a, b in zip(f, z)]
    (folder / f"W15 {step}_0{rep}_PEIS_C02.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.skipif(not _HAVE_HYBDRT, reason=f"hybrid-drt réel : {_WHY_HYB} (extra requirements-drt.txt)")
def test_compare_engines_hybdrt_only(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for step, rct in (("probe", 400.0), ("target 18", 600.0)):
        for rep in (1, 2):
            _write_randles(data, step, rct, rep)
    out = tmp_path / "out"
    compare_main(["--files", str(data / "*.txt"), "--out", str(out), "--engines", "hybdrt", "--means-only"])
    means = (out / "moyennes.csv").read_text(encoding="utf-8").splitlines()
    assert means[0].startswith("groupe,Rct_DRT_hybdrt_Ohm")
    rows = {line.split(",")[0]: [float(x) for x in line.split(",")[1:]] for line in means[1:]}
    assert rows["W15 probe"][0] == pytest.approx(400, rel=0.02)
    assert rows["W15 target 18"][0] == pytest.approx(600, rel=0.02)
    assert rows["W15 probe"][1] == 0.0
    assert rows["W15 target 18"][1] == pytest.approx(np.log10(1.5), abs=0.01)
    assert sorted(p.name for p in (out / "figures").iterdir()) == ["W15_probe.png", "W15_target_18.png"]
    assert (out / "erreurs.txt").read_text(encoding="utf-8") == ""
