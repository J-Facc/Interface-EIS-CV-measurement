# -*- coding: utf-8 -*-
"""Validation du moteur hybrid-drt sur la matrice synthétique A3/A4 — comparaison à bayes_drt2.

Rejoue les cas de ``drt/validation/run_matrix.build_cases`` (Annexe A.3 : deux RC idéaux,
R0 = 10, R1 = 50 Ω à τ1 = 1 ms, R2 = 80 Ω à τ2 = 0,1 s, Rp = 130 Ω ; Annexe A.4 : Randles
complet, Rct = 3000 à 5200 Ω, R_D = 0,3·Rct, Rp = 20 + 1,3·Rct) avec le moteur ``hybdrt`` de
l'application (``drt.engine.fit_drt(engine="hybdrt")``, défauts du moteur), puis le
post-traitement de l'application :

* Rp et Rct « moteur » (pic pénultième ±3 ln τ, MÊME règle que bayes_drt2 : comparaison directe
  avec ``drt/validation/results_engine_final_{optimize,sample}.jsonl``, réglage nonneg+ridge) ;
* Rct_DRT = aire du pic principal (``core/drt_peak.py``, fenêtre τ de la configuration) ;
* table des pics (``core/drt_peaks.py``) : R de chaque pic ;
* dual fit (Q retenu, R de chaque processus) et PFRT (probabilité de chaque pic) ;
* erreur de reconstruction, convergence, durées.

Les cas « -seedN » ne diffèrent que par la graine STAN : hybrid-drt est déterministe (aucun
tirage), ils donnent donc le même résultat que « A3-60pts-bruit0.5% » — ils sont tout de même
rejoués pour le démontrer.

Usage (racine du dépôt, extra requirements-drt.txt installé, CmdStan inutile) ::

    python -m tools.run_hybdrt_study --out drt/validation/results_hybdrt.jsonl
    python -m tools.run_hybdrt_study --report drt/validation/results_hybdrt.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from core.drt_optional import annotate_peaks, dual_process_rows
from core.drt_peak import main_peak
from core.drt_peaks import PeakSettings
from core.analysis import peak_table_of
from core.config import config_to_dict, load_config
from core.models import EISSpectrum
from drt import engine as E
from drt.validation.run_matrix import build_cases

ROOT = Path(__file__).resolve().parents[1]
BAYES_FILES = {"optimize": ROOT / "drt/validation/results_engine_final_optimize.jsonl",
               "sample": ROOT / "drt/validation/results_engine_final_sample.jsonl"}


def environment() -> dict:
    """Versions utiles à la reproduction (sans CmdStan : hybrid-drt n'en a pas besoin)."""
    import platform
    import subprocess
    from datetime import datetime, timezone

    import cvxopt
    import scipy
    import sklearn
    import skimage
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "cvxopt": cvxopt.__version__, "scikit-learn": sklearn.__version__,
            "scikit-image": skimage.__version__, "hybdrt": E.engine_hybdrt.HYBDRT_COMMIT[:7], "repo_head": head,
            "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _targets(case_id: str) -> dict:
    """Résistances VRAIES des processus, par τ croissant."""
    if case_id.startswith("A3"):
        return {"rct": 50.0, "processes": [50.0, 80.0]}
    rct = float(case_id.split("Rct")[1])
    return {"rct": rct, "processes": [rct, 0.3 * rct]}


def run_case(case_id: str, builder) -> dict:
    f, Z, rp_true = builder()
    sp = EISSpectrum(label=case_id, f=np.asarray(f, float), Zre=Z.real, Zim=-Z.imag, concentration=0.0,
                     step="probe", n_points=len(f))
    tw = config_to_dict(load_config())["fit"]["drt"]["tau_window"]
    t0 = time.time()
    fr = E.fit_drt(sp, engine="hybdrt")
    t_fit = time.time() - t0
    t0 = time.time()
    pf = E.run_pfrt(sp)
    t_pfrt = time.time() - t0
    t0 = time.time()
    dual = E.run_dual_fit(sp)
    t_dual = time.time() - t0
    table = annotate_peaks(peak_table_of(fr, sp.f, sp.Zre, sp.Zim, PeakSettings()), pfrt=pf)
    mp = main_peak(fr.drt_tau, fr.drt_gamma, tw)
    procs = dual_process_rows(dual)
    tg = _targets(case_id)
    return {
        "case": case_id, "engine": "hybdrt", "rp_true": rp_true, "rp": fr.params["Rp"],
        "rct_target": tg["rct"], "rct_engine": fr.target_value, "rct_main_peak": mp.rct if mp.ok else None,
        "true_processes": tg["processes"], "converged": fr.converged, "alerts": [a["code"] for a in
                                                                                fr.drt_diagnostics["alerts"]],
        "recon_max": fr.reconstruction_error_relative, "recon_rms": fr.reconstruction_error,
        "peaks": [{"tau": r["tau_peak_s"], "R": r["R_peak_Ohm"], "R_fit": r.get("R_fit_Ohm"),
                   "PFRT_p": r.get("PFRT_p")} for r in table.rows],
        "dual_best_q": dual["best_q"], "dual_processes": [{"tau0": r["tau0_s"], "R": r["R_Ohm"],
                                                           "beta": r["beta_broadening"]} for r in procs],
        "time_fit_s": t_fit, "time_pfrt_s": t_pfrt, "time_dual_s": t_dual, "env": environment(),
    }


def _pct(a, b):
    return 100.0 * (a / b - 1.0) if a is not None and b else float("nan")


def report(path: Path) -> str:
    """Tableaux Markdown de drt/VALIDATION_HYBDRT.md (hybdrt vs bayes_drt2 nonneg+ridge)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bayes = {}
    for mode, p in BAYES_FILES.items():
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(line.replace("NaN", "null"))
                if r.get("setting") == "nonneg+ridge":
                    bayes[(mode, r["case"])] = r
    out = ["| Cas | Rp vrai (Ω) | Rp hybdrt (écart) | Rp bayes MAP | Rp bayes HMC | Rct cible | Rct moteur hybdrt "
           "| Rct bayes MAP | Rct bayes HMC | Rct_DRT pic principal (hybdrt) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bo, bs = bayes.get(("optimize", r["case"])), bayes.get(("sample", r["case"]))

        def cell(v, ref):
            return "—" if v is None else f"{v:.4g} ({_pct(v, ref):+.1f} %)"
        out.append(f"| {r['case']} | {r['rp_true']:.4g} | {cell(r['rp'], r['rp_true'])} "
                   f"| {cell(bo and bo['rp'], r['rp_true'])} | {cell(bs and bs['rp'], r['rp_true'])} "
                   f"| {r['rct_target']:.4g} | {cell(r['rct_engine'], r['rct_target'])} "
                   f"| {cell(bo and bo['rct'], r['rct_target'])} | {cell(bs and bs['rct'], r['rct_target'])} "
                   f"| {cell(r['rct_main_peak'], r['rct_target'])} |")
    out += ["", "| Cas | R vrais (Ω) | R des pics (aire) | R fit RC | PFRT_p | Dual fit : Q, R (β) | "
            "reconstr. max | convergé | durée DRT / PFRT / dual (s) | bayes MAP / HMC (s) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bo, bs = bayes.get(("optimize", r["case"])), bayes.get(("sample", r["case"]))
        pk = " / ".join(f"{p['R']:.4g}" for p in r["peaks"])
        rf = " / ".join("—" if p["R_fit"] is None else f"{p['R_fit']:.4g}" for p in r["peaks"])
        pp = " / ".join("—" if p["PFRT_p"] is None else f"{p['PFRT_p']:.2f}" for p in r["peaks"])
        du = f"Q = {r['dual_best_q']} : " + " / ".join(f"{p['R']:.4g} ({p['beta']:.2f})" for p in r["dual_processes"])
        tb = (f"{bo['time_s']:.1f}" if bo else "—") + " / " + (f"{bs['time_s']:.0f}" if bs else "—")
        out.append(f"| {r['case']} | {' / '.join(f'{x:.4g}' for x in r['true_processes'])} | {pk} | {rf} | {pp} "
                   f"| {du} | {100 * r['recon_max']:.2f} % | {'oui' if r['converged'] else 'NON'} "
                   f"| {r['time_fit_s']:.2f} / {r['time_pfrt_s']:.1f} / {r['time_dual_s']:.1f} | {tb} |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            for case_id, _desc, _seed, builder in build_cases():
                r = run_case(case_id, builder)
                fh.write(json.dumps(r, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x) + "\n")
                print(f"{case_id}: Rp {r['rp']:.4g} (vrai {r['rp_true']:.4g}), Rct moteur {r['rct_engine']:.4g}, "
                      f"pics {[round(p['R'], 1) for p in r['peaks']]}, dual Q={r['dual_best_q']}, "
                      f"{r['time_fit_s']:.2f} s", flush=True)
    if args.report:
        print(report(Path(args.report)))


if __name__ == "__main__":
    main()
