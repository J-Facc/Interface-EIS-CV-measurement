"""Figures Plotly des sous-onglets DRT (v4) : DRT et bande 95 %, aires des pics, PFRT, ensemble,
dual fit, ajustements, réplicats.

Aucun import Streamlit, AUCUN calcul : chaque fonction reçoit une vue de ``core/drt_views.py``.
Le graphique des résidus Kramers-Kronig est ``plotting.eis_plots.kk_residuals_figure``.
"""

from __future__ import annotations

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from plotting.theme import apply_theme_to_figure, get_theme

#: Couleurs fixes par pic / processus (ordre du script de référence).
PEAK_COLORS = ["#ff3333", "#ff9919", "#3366ff", "#8c4026", "#b34de6", "#33cc33", "#1acccc", "#4d4db3"]


def _rgba(color: str, alpha: float) -> str:
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _outside_window(fig, tau, window, row=None, col=None) -> None:
    """Grise les τ hors de la fenêtre mesurée [1/(2π f_max) ; 1/(2π f_min)] : γ y est extrapolée."""
    if window is None or tau is None or len(tau) == 0:
        return
    lo, hi = window
    kw = {} if row is None else dict(row=row, col=col)
    for x0, x1 in ((float(np.min(tau)), lo), (hi, float(np.max(tau)))):
        if x1 > x0:
            fig.add_vrect(x0=x0, x1=x1, fillcolor="gray", opacity=0.12, line_width=0, layer="below", **kw)


def _finish(fig, theme_mode: str, title: str, height: int = 460):
    fig.update_layout(title=title, hovermode="closest", height=height,
                      legend=dict(orientation="v", x=1.02, xanchor="left", y=1.0), margin=dict(r=170))
    apply_theme_to_figure(fig, theme_mode)
    return fig


def drt_ci_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """γ(τ) d'un spectre, bande de crédibilité 95 %, zones hors fenêtre mesurée grisées."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    color = th["colors"][0]
    if view.get("gamma_lo") is not None:
        t = view["tau"]
        fig.add_trace(go.Scatter(x=np.concatenate([t, t[::-1]]),
                                 y=np.concatenate([view["gamma_hi"], view["gamma_lo"][::-1]]),
                                 fill="toself", line=dict(width=0), fillcolor=_rgba(color, 0.2),
                                 name="Intervalle de crédibilité 95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["tau"], y=view["gamma"], mode="lines", name=f"γ(τ) — {view['engine']}, {view['mode']}",
                             line=dict(color=color, width=2.5),
                             hovertemplate="τ = %{x:.3e} s<br>γ = %{y:.4g} Ω<extra></extra>"))
    _outside_window(fig, view["tau"], view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)")
    return _finish(fig, theme_mode, title or f"DRT — {view['label']} (gris : hors fenêtre mesurée)")


def peaks_area_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """DRT avec l'aire d'intégration de chaque pic colorée et son τ en pointillé ; R en légende."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    tau, g = view["tau"], view["gamma"]
    for k, p in enumerate(view["peaks"]):
        c = PEAK_COLORS[k % len(PEAK_COLORS)]
        sl = slice(p["i0"], p["i1"] + 1)
        fig.add_trace(go.Scatter(x=tau[sl], y=np.clip(g[sl], 0, None), fill="tozeroy", mode="none",
                                 fillcolor=_rgba(c, 0.45), name=f"{p['label']} : R = {p['R']:.4g} Ω",
                                 hovertemplate=f"<b>{p['label']}</b><br>R = {p['R']:.4g} Ω<extra></extra>"))
        fig.add_vline(x=p["tau_peak"], line=dict(color=c, dash="dash", width=1.5))
    fig.add_trace(go.Scatter(x=tau, y=g, mode="lines", name="γ(τ)", line=dict(color=th["text"], width=2.5),
                             hovertemplate="τ = %{x:.3e} s<br>γ = %{y:.4g} Ω<extra></extra>"))
    _outside_window(fig, tau, view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)", rangemode="tozero")
    sub = f"R_pol = {view['R_pol']:.4g} Ω, hors pics {view['R_outside']:.3g} Ω"
    return _finish(fig, theme_mode, title or f"Pics de γ(τ) — {view['label']}<br><sup>{sub}</sup>")


def pfrt_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """DRT (axe gauche, bande 95 % si même ajustement) et PFRT (axe droit)."""
    th = get_theme(theme_mode)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    t = view["tau"]
    if view.get("gamma_lo") is not None:
        fig.add_trace(go.Scatter(x=np.concatenate([t, t[::-1]]),
                                 y=np.concatenate([view["gamma_hi"], view["gamma_lo"][::-1]]), fill="toself",
                                 line=dict(width=0), fillcolor=_rgba("#808080", 0.3), name="IC 95 % de la DRT",
                                 hoverinfo="skip"), secondary_y=False)
    fig.add_trace(go.Scatter(x=t, y=view["gamma"], mode="lines", name="DRT", line=dict(color=th["text"], width=2.5),
                             hovertemplate="τ = %{x:.3e} s<br>γ = %{y:.4g} Ω<extra></extra>"), secondary_y=False)
    name = "PFRT (relatif, max = 1)" if view["normalized"] else "PFRT (probabilité)"
    fig.add_trace(go.Scatter(x=t, y=view["curve"], mode="lines", name=name, line=dict(color="#1f77b4", width=2.5),
                             hovertemplate="τ = %{x:.3e} s<br>p = %{y:.3f}<extra></extra>"), secondary_y=True)
    _outside_window(fig, t, view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)", rangemode="tozero", secondary_y=False)
    fig.update_yaxes(title=name, range=[0, 1.05], tickmode="linear", tick0=0, dtick=0.2, tickformat=".1f",
                     secondary_y=True, showgrid=False)
    return _finish(fig, theme_mode, title or f"DRT et PFRT — {view['label']}")


def _colors(values, scale: str) -> list:
    v = np.asarray(values, dtype=float)
    span = float(np.ptp(v)) if v.size else 0.0
    u = (v - v.min()) / span if span > 0 else np.zeros_like(v)
    return pc.sample_colorscale(scale, list(np.clip(u, 0, 1)))


def pfrt_ensemble_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """DRT de chaque membre de l'ensemble PFRT, colorée par la force de régularisation."""
    fig = go.Figure()
    lf = np.log10(view["factors"])
    cols = _colors(-lf, "Viridis")          # couleur = log10 de la force (× 1/facteur) : forte = jaune
    for f, gk, c in zip(view["factors"], view["ensemble"], cols):
        fig.add_trace(go.Scatter(x=view["tau_ensemble"], y=gk, mode="lines", line=dict(color=c, width=1.5),
                                 name=f"régularisation × {1 / f:.3g}",
                                 hovertemplate=f"facteur {f:.3g}<br>τ = %{{x:.3e}} s<br>γ = %{{y:.4g}} Ω<extra></extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale="Viridis", cmin=float(-lf.max()), cmax=float(-lf.min()),
                                         color=[0], showscale=True,
                                         colorbar=dict(title="log10 force<br>relative", x=1.25))))
    _outside_window(fig, view["tau_ensemble"], view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)", rangemode="tozero")
    return _finish(fig, theme_mode, title or f"Ensemble PFRT : DRT selon la régularisation — {view['label']}")


def pfrt_sensitivity_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Mêmes DRT colorées (et opacifiées) par leur POIDS a posteriori relatif (max = 1)."""
    fig = go.Figure()
    w = np.asarray(view["weights_rel"], dtype=float)
    cols = _colors(np.concatenate([[0.0, 1.0], w]), "Plasma")[2:]
    for f, gk, wk, c in sorted(zip(view["factors"], view["ensemble"], w, cols), key=lambda z: z[2]):
        fig.add_trace(go.Scatter(x=view["tau_ensemble"], y=gk, mode="lines",
                                 line=dict(color=c, width=1 + 2.5 * wk), opacity=0.25 + 0.75 * wk,
                                 name=f"poids {wk:.2f} (facteur {f:.3g})",
                                 hovertemplate=f"poids {wk:.3f}<br>τ = %{{x:.3e}} s<br>γ = %{{y:.4g}} Ω<extra></extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale="Plasma", cmin=0, cmax=1, color=[0], showscale=True,
                                         colorbar=dict(title="poids<br>relatif", x=1.25))))
    _outside_window(fig, view["tau_ensemble"], view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)", rangemode="tozero")
    return _finish(fig, theme_mode, title or f"Sensibilité à la régularisation (poids a posteriori) — {view['label']}")


def bayes_factors_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Facteurs de Bayes normalisés vs Q pour BIC, LML, LML-BIC ; critère utilisé en gras."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    for k, (crit, b) in enumerate(view["bayes"].items()):
        used = crit == view["criterion"]
        fig.add_trace(go.Scatter(x=view["q"], y=np.clip(b, 1e-300, None), mode="lines+markers",
                                 name=crit.upper() + (" (utilisé)" if used else ""),
                                 line=dict(color=th["colors"][k], width=4 if used else 1.5,
                                           dash="solid" if used else "dot"),
                                 marker=dict(size=11 if used else 7),
                                 hovertemplate=f"{crit.upper()}<br>Q = %{{x}}<br>B = %{{y:.3g}}<extra></extra>"))
    fig.add_hline(y=0.05, line=dict(color="gray", dash="dash", width=1),
                  annotation_text="B = 0,05 : modèle nettement écarté", annotation_position="bottom right")
    fig.update_xaxes(title="Q (nombre de processus)", dtick=1)
    fig.update_yaxes(title="Facteur de Bayes normalisé B", type="log")
    return _finish(fig, theme_mode, title or f"Dual fit : plausibilité de chaque modèle — {view['label']} "
                                             f"(Q retenu = {view['best_q']})", height=420)


def dual_decomposition_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Meilleur modèle décomposé : processus colorés, total en pointillé, DRT ; axe γ plafonné."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    tau = view["tau"]
    for k, (row, g) in enumerate(zip(view["processes"], view["process_gammas"])):
        if g is None:
            continue
        c = PEAK_COLORS[k % len(PEAK_COLORS)]
        fig.add_trace(go.Scatter(x=tau, y=g, mode="lines", fill="tozeroy", fillcolor=_rgba(c, 0.35),
                                 line=dict(color=c, width=1.5),
                                 name=f"Processus {row['Process']} : τ0 = {row['tau0_s']:.3g} s, R = {row['R_Ohm']:.4g} Ω",
                                 hovertemplate="τ = %{x:.3e} s<br>γ = %{y:.4g} Ω<extra></extra>"))
    if view.get("total") is not None:
        fig.add_trace(go.Scatter(x=tau, y=view["total"], mode="lines", name="Total du dual fit",
                                 line=dict(color="gray", dash="dash", width=2)))
    if view.get("drt") is not None:
        fig.add_trace(go.Scatter(x=tau, y=view["drt"], mode="lines", name="DRT",
                                 line=dict(color=th["text"], width=2.5)))
    _outside_window(fig, tau, view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    if view.get("ylim"):
        fig.update_yaxes(range=[0, view["ylim"]])
        if view["cut"]:
            fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False, xanchor="left",
                               text=f"Pic(s) coupé(s) par l'axe (quasi RC idéal) : processus "
                                    f"{', '.join(map(str, view['cut']))} — leur aire R reste juste")
    fig.update_yaxes(title="γ(τ) (Ω)")
    return _finish(fig, theme_mode, title or f"Dual fit : meilleur modèle (Q = {view['best_q']}) — {view['label']}")


_MODEL_STYLE = {"Reconstruction DRT": ("#2ca02c", "solid"), "Circuit RC (τ aux pics)": ("#ff7f0e", "dash"),
                "Circuit ajusté": ("#d62728", "dot")}


def fits_nyquist_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Nyquist à axes ORTHONORMÉS : données, reconstruction DRT, circuit RC, circuit ajusté."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    Z, f = view["Z"], view["f"]
    fig.add_trace(go.Scatter(x=Z.real, y=-Z.imag, mode="markers", name="Données", customdata=f,
                             marker=dict(color=th["colors"][0], size=7),
                             hovertemplate="Re = %{x:.1f} Ω<br>−Im = %{y:.1f} Ω<br>f = %{customdata:.3e} Hz<extra></extra>"))
    for name, Zm in view["models"].items():
        c, dash = _MODEL_STYLE[name]
        rms = view["residuals"][name]["rms_pct"]
        fig.add_trace(go.Scatter(x=Zm.real, y=-Zm.imag, mode="lines", name=f"{name} (RMS {rms:.2f} %)",
                                 line=dict(color=c, dash=dash, width=2.5)))
    fig.update_xaxes(title="Re(Z) (Ω)")
    fig.update_yaxes(title="−Im(Z) (Ω)", scaleanchor="x", scaleratio=1)
    return _finish(fig, theme_mode, title or f"Nyquist — données et modèles — {view['label']}", height=520)


def fit_residuals_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Résidus relatifs (%) de chaque modèle : partie réelle, imaginaire, module, vs fréquence."""
    th = get_theme(theme_mode)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Partie réelle", "Partie imaginaire (−Im)", "Module"))
    order = np.argsort(view["f"])
    f = view["f"][order]
    for name, res in view["residuals"].items():
        c, dash = _MODEL_STYLE[name]
        for row, key in enumerate(("re_pct", "im_pct", "mod_pct"), start=1):
            fig.add_trace(go.Scatter(x=f, y=np.asarray(res[key])[order], mode="lines+markers", name=name,
                                     legendgroup=name, showlegend=row == 1, line=dict(color=c, dash=dash, width=1.5),
                                     marker=dict(size=4),
                                     hovertemplate=f"{name}<br>f = %{{x:.3e}} Hz<br>%{{y:.3f}} %<extra></extra>"),
                          row=row, col=1)
            fig.add_hline(y=0, line=dict(color=th["text"], width=1), row=row, col=1)
    fig.update_xaxes(type="log")
    fig.update_xaxes(title="f (Hz)", row=3, col=1)
    for row in (1, 2, 3):
        fig.update_yaxes(title="%", row=row, col=1)
    return _finish(fig, theme_mode, title or f"Résidus (Z − Ẑ)/|Z| — {view['label']}", height=640)


def replicates_drt_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """DRT de chaque réplicat (fines), moyenne des réplicats ± écart-type, DRT du spectre moyen."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    tau = view["tau"]
    if view["n_replicates"] > 1:
        lo, hi = view["avg"] - view["sd"], view["avg"] + view["sd"]
        ok = np.isfinite(lo) & np.isfinite(hi)
        fig.add_trace(go.Scatter(x=np.concatenate([tau[ok], tau[ok][::-1]]), y=np.concatenate([hi[ok], lo[ok][::-1]]),
                                 fill="toself", line=dict(width=0), fillcolor=_rgba(th["colors"][0], 0.2),
                                 name="Moyenne des réplicats ± écart-type", hoverinfo="skip"))
    for k, (lab, g) in enumerate(view["curves"]):
        fig.add_trace(go.Scatter(x=tau, y=g, mode="lines", name=f"Réplicat {lab}",
                                 line=dict(color=th["colors"][(k + 1) % len(th["colors"])], width=1.2)))
    if view["n_replicates"] > 1:
        fig.add_trace(go.Scatter(x=tau, y=view["avg"], mode="lines", name="Moyenne des DRT des réplicats",
                                 line=dict(color=th["colors"][0], width=2.5, dash="dash")))
    if view.get("mean_spectrum") is not None:
        fig.add_trace(go.Scatter(x=tau, y=view["mean_spectrum"], mode="lines", name="DRT du spectre moyen",
                                 line=dict(color=th["text"], width=2.5)))
    _outside_window(fig, tau, view["window"])
    fig.update_xaxes(title="τ (s)", type="log")
    fig.update_yaxes(title="γ(τ) (Ω)", rangemode="tozero")
    return _finish(fig, theme_mode, title or f"DRT des réplicats — {view['label']}")


def replicates_nyquist_figure(view: dict, title: str = "", theme_mode: str = "light") -> go.Figure:
    """Nyquist de chaque réplicat et du spectre moyen (axes orthonormés)."""
    th = get_theme(theme_mode)
    fig = go.Figure()
    for k, (lab, zre, zim) in enumerate(view["nyquist"]):
        mean = lab == "moyenne"
        fig.add_trace(go.Scatter(x=zre, y=zim, mode="lines" if mean else "markers",
                                 name="Spectre moyen" if mean else f"Réplicat {lab}",
                                 line=dict(color=th["text"], width=2.5) if mean else None,
                                 marker=None if mean else dict(size=6, color=th["colors"][(k + 1) % len(th["colors"])])))
    fig.update_xaxes(title="Re(Z) (Ω)")
    fig.update_yaxes(title="−Im(Z) (Ω)", scaleanchor="x", scaleratio=1)
    return _finish(fig, theme_mode, title or f"Nyquist des réplicats — {view['label']}", height=520)
