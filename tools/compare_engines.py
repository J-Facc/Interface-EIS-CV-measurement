# -*- coding: utf-8 -*-
"""Comparaison hybrid-drt / bayes_drt2 sur VOS fichiers EC-Lab (ex. la série W15).

À lancer sur la machine où se trouvent les mesures (CmdStan requis pour les colonnes bayes_drt2).
Rien n'est écrit ailleurs que dans le dossier ``--out``. Chaque fichier est lu par le chargeur de
l'application (``core.loader.load_spectrum`` : séparateurs, virgule décimale, signe de Im(Z),
50/100 Hz, tri HF→BF) ; les fichiers sont regroupés par nom, la fin EC-Lab ``_<NN>_PEIS_C<nn>``
retirée (``… W15 target 18_03_PEIS_C02.txt`` → groupe ``… W15 target 18``), et le spectre MOYEN
de chaque groupe est calculé comme dans l'application (``core.loader.average_replicates``).

Pour chaque spectre (réplicats et moyenne) et chaque moteur demandé :
R_pol, Rct_DRT = aire du pic principal (``fit.drt.tau_window``, signal des étalonnages DRT),
Rct « moteur » (pic pénultième, contrôle), R et τ de chaque pic (``core/drt_peaks.py``),
convergence, erreur de reconstruction, durée.

Sorties dans ``--out`` :

* ``comparaison.csv`` — une ligne par spectre × moteur ;
* ``moyennes.csv`` — spectres moyens : Rct_DRT de chaque moteur, écart relatif hybdrt / bayes,
  et log10(Rct / Rct_probe) quand un groupe contient « probe » ;
* ``figures/<groupe>.png`` — DRT des moteurs superposées pour le spectre moyen ;
* ``erreurs.txt`` — moteurs ou fichiers en échec (le reste continue).

Exemples ::

    python -m tools.compare_engines --out comparaison_W15 --files "D:/Data EC Lab/*W15*PEIS*.txt"
    python -m tools.compare_engines --out comparaison_W15 --files "…/*.txt" --hmc     # + bayes_drt2 HMC (lent)
    python -m tools.compare_engines --out essai --files "…/*.txt" --engines hybdrt     # sans CmdStan
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import time
import traceback
from pathlib import Path

import numpy as np

from core.analysis import peak_table_of
from core.config import config_to_dict, load_config
from core.drt_peak import main_peak
from core.drt_peaks import PeakSettings
from core.loader import average_replicates, load_spectrum
from drt import engine as E

ENGINES = {"hybdrt": {"engine": "hybdrt"},
           "bayes_map": {"engine": "bayes_drt2", "mode": "optimize"},
           "bayes_hmc": {"engine": "bayes_drt2", "mode": "sample"}}
_TAIL = re.compile(r"_\d+_(?:PEIS|GEIS|EIS)_C\d+$", re.IGNORECASE)


def group_of(path: str) -> str:
    """Nom du groupe de réplicats : nom du fichier sans extension ni fin EC-Lab ``_NN_PEIS_Cnn``."""
    return _TAIL.sub("", Path(path).stem).strip()


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def analyse(sp, engine_kwargs: dict, tau_window, settings: PeakSettings) -> dict:
    t0 = time.time()
    fr = E.fit_drt(sp, **engine_kwargs)
    dt = time.time() - t0
    mp = main_peak(fr.drt_tau, fr.drt_gamma, tau_window)
    table = peak_table_of(fr, sp.f, sp.Zre, sp.Zim, settings)
    return {"fr": fr, "R_pol": fr.params.get("Rp"), "Rct_main": mp.rct if mp.ok else float("nan"),
            "tau_main": mp.tau_peak if mp.ok else float("nan"), "Rct_engine": fr.target_value,
            "converged": fr.converged, "recon_rms_pct": 100 * (fr.reconstruction_error or float("nan")),
            "recon_max_pct": 100 * (fr.reconstruction_error_relative or float("nan")),
            "peaks_tau": [r["tau_peak_s"] for r in table.rows], "peaks_R": [r["R_peak_Ohm"] for r in table.rows],
            "alerts": [a["code"] for a in (fr.drt_diagnostics or {}).get("alerts", [])], "duration_s": dt}


def _figure(path: Path, title: str, runs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in runs.items():
        fr = r["fr"]
        o = np.argsort(fr.drt_tau)
        ax.semilogx(np.asarray(fr.drt_tau)[o], np.asarray(fr.drt_gamma)[o], lw=1.5,
                    label=f"{name} : Rct_DRT = {r['Rct_main']:.4g} Ω, R_pol = {r['R_pol']:.4g} Ω")
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--files", nargs="+", required=True, help="motifs de fichiers EC-Lab (guillemets conseillés)")
    ap.add_argument("--out", required=True, help="dossier de sortie (créé)")
    ap.add_argument("--engines", nargs="+", default=["hybdrt", "bayes_map"], choices=list(ENGINES))
    ap.add_argument("--hmc", action="store_true", help="ajoute bayes_drt2 HMC (2 à 5 min par spectre)")
    ap.add_argument("--means-only", action="store_true", help="seulement les spectres moyens")
    args = ap.parse_args(argv)
    engines = list(dict.fromkeys(args.engines + (["bayes_hmc"] if args.hmc else [])))
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    config = config_to_dict(load_config())
    tau_window = config["fit"]["drt"]["tau_window"]
    settings = PeakSettings.from_config(config)
    errors = []
    available = {}
    for name in engines:
        ok, why = E.engine_available(ENGINES[name]["engine"])
        available[name] = ok
        if not ok:
            errors.append(f"moteur {name} indisponible : {why}")

    paths = sorted({p for pat in args.files for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("Aucun fichier ne correspond aux motifs donnés.")
    groups: dict = {}
    for p in paths:
        try:
            sp = load_spectrum(Path(p).read_bytes(), Path(p).name, config=config)
        except Exception as exc:  # noqa: BLE001 — un fichier illisible n'arrête pas les autres
            errors.append(f"{p} : illisible ({type(exc).__name__}: {exc})")
            continue
        groups.setdefault(group_of(p), []).append(sp)

    rows, means = [], {}
    for g, reps in sorted(groups.items()):
        spectra = [] if args.means_only else [(s.label, s) for s in reps]
        try:
            spectra.append((f"{g} — moyenne", average_replicates(reps) if len(reps) > 1 else reps[0]))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{g} : moyenne impossible ({exc})")
        for label, sp in spectra:
            runs = {}
            for name in engines:
                if not available[name]:
                    continue
                try:
                    runs[name] = analyse(sp, ENGINES[name], tau_window, settings)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{label} [{name}] : {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                    continue
                r = runs[name]
                rows.append({"groupe": g, "spectre": label, "moteur": name, "n_points": len(sp.f),
                             "R_pol_Ohm": r["R_pol"], "Rct_DRT_pic_principal_Ohm": r["Rct_main"],
                             "tau_pic_principal_s": r["tau_main"], "Rct_moteur_penultieme_Ohm": r["Rct_engine"],
                             "pics_tau_s": " ; ".join(f"{t:.3e}" for t in r["peaks_tau"]),
                             "pics_R_Ohm": " ; ".join(f"{x:.4g}" for x in r["peaks_R"]),
                             "converge": r["converged"], "reconstruction_rms_pct": r["recon_rms_pct"],
                             "reconstruction_max_pct": r["recon_max_pct"], "alertes": " ; ".join(r["alerts"]),
                             "duree_s": r["duration_s"]})
                print(f"{label} [{name}] Rct_DRT = {r['Rct_main']:.4g} Ω, R_pol = {r['R_pol']:.4g} Ω, "
                      f"{r['duration_s']:.1f} s", flush=True)
            if label.endswith("— moyenne") and runs:
                means[g] = {n: r["Rct_main"] for n, r in runs.items()}
                _figure(out / "figures" / f"{_safe(g)}.png", label, runs)

    with open(out / "comparaison.csv", "w", newline="", encoding="utf-8") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    probe = next((g for g in means if "probe" in g.lower()), None)
    with open(out / "moyennes.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["groupe"] + [f"Rct_DRT_{n}_Ohm" for n in engines] + [f"log10_Rct_sur_probe_{n}" for n in engines]
        if "hybdrt" in engines and "bayes_map" in engines:
            cols.append("ecart_hybdrt_vs_bayes_map_pct")
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for g, vals in sorted(means.items()):
            row = {"groupe": g}
            for n in engines:
                v = vals.get(n, float("nan"))
                row[f"Rct_DRT_{n}_Ohm"] = v
                ref = means.get(probe, {}).get(n, float("nan")) if probe else float("nan")
                row[f"log10_Rct_sur_probe_{n}"] = np.log10(v / ref) if v > 0 and ref > 0 else float("nan")
            if "ecart_hybdrt_vs_bayes_map_pct" in cols:
                a, b = vals.get("hybdrt", float("nan")), vals.get("bayes_map", float("nan"))
                row["ecart_hybdrt_vs_bayes_map_pct"] = 100 * (a / b - 1) if b > 0 else float("nan")
            w.writerow(row)
    (out / "erreurs.txt").write_text("\n".join(errors) + ("\n" if errors else ""), encoding="utf-8")
    print(f"\n{len(rows)} analyses, {len(errors)} message(s) d'erreur — résultats dans {out.resolve()}")


if __name__ == "__main__":
    main()
