"""Figures matplotlib du rapport PDF — mêmes données que les figures Plotly, aucun calcul.

Backend ``Agg`` (aucune fenêtre). Chaque fonction dessine dans des ``Axes`` fournis par
``exports/report_pdf.py`` : groupes d'affichage de ``core.display``, ``DRTRecord`` de
``core.results``, courbes de ``core.calibration``, lignes de ``core.report_tables``.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CMAP = plt.get_cmap("plasma")
_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


def _step_color(step: str, conc, c_min: float, c_max: float):
    if conc and conc > 0:
        t = 0.5 if c_min >= c_max else (math.log10(conc) - math.log10(c_min)) / (math.log10(c_max) - math.log10(c_min))
        return _CMAP(0.85 * float(np.clip(t, 0, 1)))
    return "#6b7280" if step == "bare" else "black"


def _range(values):
    v = [c for c in values if c and c > 0]
    return (min(v), max(v)) if v else (1.0, 1.0)


def cv_axes(ax, groups: list, title: str = "", peaks: list = None) -> None:
    """``groups`` : sortie de ``core.display.cv_display_groups`` ; I affiché en µA."""
    c_min, c_max = _range([g.get("concentration") for g in groups])
    for g in groups:
        color = _step_color(g["step"], g.get("concentration"), c_min, c_max)
        for i, (_name, E, I) in enumerate(g["curves"]):
            ax.plot(E, np.asarray(I) * 1e6, color=color, lw=1.0 if len(g["curves"]) > 1 else 1.5,
                    alpha=0.8, label=g["label"] if i == 0 else None)
    for _n, e, i in peaks or []:
        ax.plot([e], [i * 1e6], "x", color="red", ms=6)
    ax.set_xlabel("E (V)")
    ax.set_ylabel("I (µA)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    if groups:
        ax.legend(fontsize=6, loc="best")


def nyquist_axes(ax, groups: list, title: str = "") -> None:
    """``groups`` : ``DisplayGroup`` de ``core.display.eis_display_groups`` (réplicats)."""
    c_min, c_max = _range([g.concentration for g in groups])
    for g in groups:
        color = _step_color(g.step, g.concentration, c_min, c_max)
        for i, sp in enumerate(g.replicates):
            ax.plot(sp.Zre, sp.Zim, "o-", color=color, ms=2, lw=0.8, alpha=0.8, label=g.label if i == 0 else None)
    ax.set_xlabel("Re(Z) (Ω)")
    ax.set_ylabel("−Im(Z) (Ω)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    if groups:
        ax.legend(fontsize=6, loc="best")


def bode_axes(ax_mod, ax_phase, groups: list, title: str = "") -> None:
    c_min, c_max = _range([g.concentration for g in groups])
    for g in groups:
        color = _step_color(g.step, g.concentration, c_min, c_max)
        for sp in g.replicates:
            zr, zi = np.asarray(sp.Zre, float), np.asarray(sp.Zim, float)
            ax_mod.loglog(sp.f, np.hypot(zr, zi), "-", color=color, lw=0.8, alpha=0.8)
            ax_phase.semilogx(sp.f, np.degrees(np.arctan2(zi, zr)), "-", color=color, lw=0.8, alpha=0.8)
    ax_mod.set_ylabel("|Z| (Ω)")
    ax_mod.set_title(title, fontsize=9)
    ax_phase.set_ylabel("−φ (°)")
    ax_phase.set_xlabel("f (Hz)")
    for a in (ax_mod, ax_phase):
        a.grid(alpha=0.3, which="both")


def drt_axes(ax, items: list, title: str = "") -> None:
    """``items`` : ``[(label, DRTRecord)]`` ; pic principal (★) et zone intégrée ombrée."""
    for k, (label, d) in enumerate(items):
        if d is None or d.tau is None:
            continue
        color = _COLORS[k % len(_COLORS)]
        order = np.argsort(d.tau)
        tau, g = np.asarray(d.tau)[order], np.asarray(d.gamma)[order]
        if d.gamma_lo is not None and d.gamma_hi is not None:
            ax.fill_between(tau, np.asarray(d.gamma_lo)[order], np.asarray(d.gamma_hi)[order], color=color, alpha=0.12)
        pk = d.peak
        if pk is not None and pk.ok:
            m = (tau >= pk.tau_lo) & (tau <= pk.tau_hi)
            ax.fill_between(tau[m], 0, g[m], color=color, alpha=0.3)
            ax.plot([pk.tau_peak], [pk.gamma_peak], "*", color=color, ms=9, mec="k", mew=0.5)
            label = f"{label} : Rct_DRT = {pk.rct:.4g} Ω"
        ax.semilogx(tau, g, color=color, lw=1.2, label=label)
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, which="both")
    if items:
        ax.legend(fontsize=6, loc="best")


def calibration_axes(ax, curves: list, title: str = "", y_title: str = "") -> None:
    """Moyennes ± écart-type (ddof = 1), réplicats pâles, régression et R²."""
    for k, c in enumerate(curves):
        color = _COLORS[k % len(_COLORS)]
        inc = [p for p in c.points if p.included and np.isfinite(p.y)]
        if inc:
            ax.plot([math.log10(p.concentration) for p in inc], [p.y for p in inc], "o", color=color, alpha=0.3, ms=3)
        if not c.levels:
            continue
        x = np.array([lv.log_c for lv in c.levels])
        y = np.array([lv.mean for lv in c.levels])
        e = np.array([lv.std if np.isfinite(lv.std) else 0.0 for lv in c.levels])
        label = c.label + (f" (R² = {c.r2:.4f})" if c.has_regression else "")
        ax.errorbar(x, y, yerr=e, fmt="o", color=color, ms=5, capsize=3, label=label)
        if c.has_regression:
            xx = np.linspace(x.min() - 0.2, x.max() + 0.2, 20)
            ax.plot(xx, c.slope * xx + c.intercept, "--", color=color, lw=1)
    ax.set_xlabel("log10([c] / (mol/L))")
    ax.set_ylabel(y_title)
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    if curves:
        ax.legend(fontsize=6, loc="best")


def _cell(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return "—" if not math.isfinite(v) else f"{v:.4g}"
    return str(v)


def table_axes(ax, rows: list, columns: list, title: str = "", fontsize: float = 6.0,
               max_chars: int = 40) -> None:
    """Tableau (lignes de ``core.report_tables``) dans un axe sans repère."""
    ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")
    if not rows:
        ax.text(0.0, 0.9, "Aucune ligne.", fontsize=8)
        return
    cells = [[_cell(r.get(c))[:max_chars] for c in columns] for r in rows]
    t = ax.table(cellText=cells, colLabels=columns, loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    t.scale(1.0, 1.15)
    for (i, _j), cell in t.get_celld().items():
        if i == 0:
            cell.set_facecolor(mcolors.to_rgba("#dde3ea"))


def text_axes(ax, lines: list, title: str = "") -> None:
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=14, loc="left", fontweight="bold")
    y = 0.95
    for line in lines:
        ax.text(0.0, y, line, fontsize=9, va="top", family="DejaVu Sans")
        y -= 0.035


# ═════════════════════════════════════════════════════════════════════════════
# v4 — analyse DRT complète (mêmes vues que plotting/drt_plots.py : core/drt_views.py,
# core/drt_comparison.py), version matplotlib pour le rapport PDF. Aucun calcul.
# ═════════════════════════════════════════════════════════════════════════════

_PEAK_COLORS = ["#ff3333", "#ff9919", "#3366ff", "#8c4026", "#b34de6", "#33cc33", "#1acccc", "#4d4db3"]
_FAMILY_COLORS = ["#8c4026", "#b34de6", "#ff3333", "#3366ff", "#ff9919", "#33cc33", "#1acccc", "#8c8c8c"]


def _family_color(index):
    return "#bfbfbf" if index is None else _FAMILY_COLORS[(int(index) - 1) % len(_FAMILY_COLORS)]


def _grey_outside(ax, tau, window) -> None:
    lo, hi = window
    ax.axvspan(float(np.min(tau)), lo, color="0.85", lw=0, zorder=0)
    ax.axvspan(hi, float(np.max(tau)), color="0.85", lw=0, zorder=0)


def peaks_area_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_views.peaks_view`` : aire de chaque pic colorée, τ en pointillé, R en légende."""
    tau, g = view["tau"], view["gamma"]
    for k, p in enumerate(view["peaks"]):
        c = _PEAK_COLORS[k % len(_PEAK_COLORS)]
        sl = slice(p["i0"], p["i1"] + 1)
        ax.fill_between(tau[sl], 0, np.clip(g[sl], 0, None), color=c, alpha=0.45, lw=0,
                        label=f"{p['label']} : R = {p['R']:.4g} Ω")
        ax.axvline(p["tau_peak"], color=c, ls="--", lw=0.9)
    ax.semilogx(tau, g, color="k", lw=1.2)
    _grey_outside(ax, tau, view["window"])
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_ylim(bottom=0)
    ax.set_title(title or view["label"], fontsize=8)
    ax.grid(alpha=0.3, which="both")
    if view["peaks"]:
        ax.legend(fontsize=5.5, loc="best")


def kk_residuals_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_views.kk_view`` : résidus Lin-KK Re et Im (% de |Z|) vs f."""
    o = np.argsort(view["f"])
    ax.semilogx(view["f"][o], view["res_re_pct"][o], "o-", ms=2.5, lw=0.8, label="Re")
    ax.semilogx(view["f"][o], view["res_im_pct"][o], "s-", ms=2.5, lw=0.8, label="Im")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("(Z − Z_KK)/|Z| (%)")
    ax.set_title((title or view["label"]) + f"\nM = {view['M']} · µ = {view['mu']:.2f} · RMS = {view['rms_pct']:.2f} % "
                 f"· max = {view['max_pct']:.2f} % — {view['verdict']}", fontsize=7)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)


def pfrt_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_views.pfrt_view`` : DRT (gauche) et PFRT (droite)."""
    t = view["tau"]
    if view.get("gamma_lo") is not None:
        ax.fill_between(t, view["gamma_lo"], view["gamma_hi"], color="0.6", alpha=0.35, lw=0)
    ax.semilogx(t, view["gamma"], color="k", lw=1.3, label="DRT")
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_ylim(bottom=0)
    ax2 = ax.twinx()
    ax2.semilogx(t, view["curve"], color="#1f77b4", lw=1.3)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("PFRT (relatif)" if view["normalized"] else "PFRT (probabilité)", color="#1f77b4")
    _grey_outside(ax, t, view["window"])
    ax.set_title(title or f"DRT et PFRT — {view['label']}", fontsize=8)
    ax.grid(alpha=0.3, which="both")


def pfrt_ensemble_axes(ax, view: dict, title: str = "") -> None:
    """Membres de l'ensemble PFRT colorés par la force de régularisation (forte = jaune)."""
    lf = -np.log10(view["factors"])
    span = float(np.ptp(lf)) or 1.0
    cmap = plt.get_cmap("viridis")
    for f, gk, u in zip(view["factors"], view["ensemble"], (lf - lf.min()) / span):
        ax.semilogx(view["tau_ensemble"], gk, color=cmap(u), lw=0.9, label=f"× {1 / f:.3g}")
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_ylim(bottom=0)
    ax.set_title(title or "Ensemble PFRT (couleur = force de régularisation)", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=5, ncol=2, title="régularisation", title_fontsize=5)


def bayes_factors_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_views.dual_view`` : facteurs de Bayes vs Q, critère utilisé en gras."""
    for k, (crit, b) in enumerate(view["bayes"].items()):
        used = crit == view["criterion"]
        ax.semilogy(view["q"], np.clip(b, 1e-300, None), "o-" if used else "o:", lw=2.5 if used else 1.0,
                    ms=6 if used else 4, color=_COLORS[k], label=crit.upper() + (" (utilisé)" if used else ""))
    ax.axhline(0.05, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("Q (nombre de processus)")
    ax.set_ylabel("Facteur de Bayes normalisé")
    ax.set_xticks(view["q"])
    ax.set_title(title or f"Dual fit — Q retenu = {view['best_q']}", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)


def dual_decomposition_axes(ax, view: dict, title: str = "") -> None:
    """Meilleur modèle du dual fit décomposé ; axe γ plafonné, pics coupés signalés."""
    tau = view["tau"]
    for k, (row, g) in enumerate(zip(view["processes"], view["process_gammas"])):
        if g is None:
            continue
        c = _PEAK_COLORS[k % len(_PEAK_COLORS)]
        ax.fill_between(tau, 0, g, color=c, alpha=0.35, lw=0)
        ax.semilogx(tau, g, color=c, lw=0.9, label=f"P{row['Process']} : τ0 = {row['tau0_s']:.2g} s, R = {row['R_Ohm']:.3g} Ω")
    if view.get("total") is not None:
        ax.semilogx(tau, view["total"], color="0.4", ls="--", lw=1.2, label="total")
    if view.get("drt") is not None:
        ax.semilogx(tau, view["drt"], color="k", lw=1.3, label="DRT")
    if view.get("ylim"):
        ax.set_ylim(0, view["ylim"])
        if view["cut"]:
            ax.text(0.01, 0.97, "pic(s) coupé(s) : " + ", ".join(map(str, view["cut"])), transform=ax.transAxes,
                    fontsize=6, va="top")
    ax.set_xlabel("τ (s)")
    ax.set_ylabel("γ(τ) (Ω)")
    ax.set_title(title or "Dual fit — meilleur modèle", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=5.5)


def comparison_normalized_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_comparison.comparison_view`` : DRT normalisées de toutes les étapes."""
    n = len(view["curves"])
    cmap = plt.get_cmap("viridis")
    for k, c in enumerate(view["curves"]):
        color = "#d62728" if k == 0 else cmap(0.82 * (k - 1) / max(n - 2, 1))
        ax.semilogx(view["grid"], c["normalized"], color=color, lw=1.4, label=c["label"])
    ax.set_xlabel("τ (s)")
    ax.set_ylabel(view["norm_label"])
    ax.set_ylim(bottom=0)
    ax.set_title(title or "Forme et position des DRT", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)


def drt_map_axes(ax, view: dict, title: str = "") -> None:
    """Carte : une ligne par étape, couleur = γ normalisée ; processus du dual fit marqués."""
    z = np.array([c["normalized"] for c in view["curves"]])
    lg = np.log10(view["grid"])
    ax.imshow(np.nan_to_num(z), aspect="auto", cmap="magma_r", extent=(lg[0], lg[-1], len(z) - 0.5, -0.5),
              interpolation="nearest")
    for m in view["markers"]:
        if view["grid"][0] <= m["tau"] <= view["grid"][-1]:
            col = _family_color(m["family"]) if m["kind"] == "dual_fit" else "white"
            ax.plot([np.log10(m["tau"])] * 2, [m["row"] - 0.42, m["row"] + 0.42], color=col, lw=2.5)
    ax.set_yticks(range(len(z)), [c["label"] for c in view["curves"]], fontsize=6)
    ax.set_xlabel("log10 τ (s)")
    ax.set_title(title or "Carte des DRT", fontsize=8)


def dispersion_axes(ax, view: dict, title: str = "") -> None:
    """Vue ``core.drt_comparison.dispersion_view`` : bandes par famille, trait noir à τ0."""
    n = len(view["rows"])
    seen = {}
    for i, row in enumerate(view["rows"]):
        y = n - 1 - i
        for p in row["processes"]:
            col = _family_color(p["family"])
            h = ax.fill_betweenx([y - 0.21, y + 0.21], p["lo"], p["hi"], color=col, alpha=0.55, lw=0)
            seen.setdefault(p["family_name"], h)
            ax.plot([p["tau0"]] * 2, [y - 0.21, y + 0.21], color="k", lw=1.2)
    ax.set_xscale("log")
    ax.set_yticks(range(n), [r["label"] for r in view["rows"]][::-1], fontsize=6)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("τ0 (s)")
    ax.set_title(title or "Dispersion des τ0 (couleur = famille)", fontsize=8)
    ax.grid(alpha=0.3, which="both", axis="x")
    if seen:
        ax.legend(list(seen.values()), list(seen), fontsize=5.5, loc="best")


def family_steps_axes(ax_r, ax_t, view: dict) -> None:
    """Vue ``core.drt_comparison.family_steps_view`` : R et τ0 de chaque famille selon l'étape."""
    x = np.arange(len(view["steps"]))
    for s in view["series"]:
        col = _family_color(s["family"])
        ax_r.errorbar(x, s["R"], yerr=np.nan_to_num(s["R_sd"]), fmt="o-", color=col, ms=4, capsize=3, label=s["name"])
        lo = s["tau"] * (1 - 10 ** -np.nan_to_num(s["tau_sd_dec"]))
        hi = s["tau"] * (10 ** np.nan_to_num(s["tau_sd_dec"]) - 1)
        ax_t.errorbar(x, s["tau"], yerr=[lo, hi], fmt="o-", color=col, ms=4, capsize=3)
    for ax, lab in ((ax_r, "R (Ω)"), (ax_t, "τ0 (s)")):
        ax.set_yscale("log")
        ax.set_xticks(x, view["steps"], rotation=25, ha="right", fontsize=6)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3, which="both")
    ax_r.set_title("Résistance de chaque famille", fontsize=8)
    ax_t.set_title("Constante de temps τ0", fontsize=8)
    if view["series"]:
        ax_r.legend(fontsize=5.5)
