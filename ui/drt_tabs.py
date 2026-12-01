"""Sous-onglets de l'onglet DRT (v4) : Distribution γ(τ), Pics, PFRT, Dual fit, Ajustements, Validité KK, Réplicats.

Aucune physique ici : les données viennent de ``core/drt_views.py`` (et des tables de
``core/report_tables.py``), les figures de ``plotting/drt_plots.py``, les textes de
``ui/help_texts.py``. Chaque figure a son menu « ℹ️ Comment lire ce graphique » et un bouton
« Télécharger les données (CSV) ». Un calcul optionnel non lancé affiche un message et un bouton
pour le lancer (``launch``, fourni par la page), jamais un graphique vide.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st

from core.drt_optional import DUAL_FIT, OPTIONAL_LABELS, PFRT, OptionalSettings
from core.drt_views import (csv_bytes, drt_view, dual_view, fits_view, kk_view, peaks_view, pfrt_view,
                            replicates_view)
from core.report_tables import dual_fit_tables, kk_rows, peak_rows, peak_summary_rows
from plotting import drt_plots as P
from plotting.eis_plots import kk_residuals_figure
from ui import help_texts as H

SUBTABS = ("Distribution γ(τ)", "Pics", "PFRT", "Dual fit", "Ajustements", "Validité KK", "Réplicats")


def _help(key: str) -> None:
    text = H.FIGURE_HELP[key]
    with st.expander(text["title"]):
        st.markdown(H.how_to_read_markdown(text))


def _download(view: dict, name: str, key: str) -> None:
    label = str(view.get("label", "")).replace("/", "_")
    st.download_button("⬇️ Télécharger les données (CSV)", data=csv_bytes(view["columns"]),
                       file_name=f"{name}_{label}.csv", mime="text/csv", key=f"dl_{key}")


def _figure(fig, view: dict, help_key: str, name: str, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=f"fig_{key}")
    _help(help_key)
    _download(view, name, key)


def _missing(kind: str, sp, launch: Callable, busy: bool) -> None:
    st.info(f"{OPTIONAL_LABELS[kind]} non calculé pour « {sp.key} ». C'est un calcul optionnel, lancé à la "
            "demande (quelques secondes par spectre).")
    if st.button(f"Lancer : {OPTIONAL_LABELS[kind]} pour ce spectre", key=f"launch_{kind}_{sp.key}",
                 disabled=busy or sp.drt is None):
        launch([kind], [sp.key])


def render(results, config: dict, theme: str, group_keys: list, launch: Callable, busy: bool,
           group_label: Callable) -> None:
    """Sélection groupe → spectre, puis les sous-onglets."""
    eis = results.eis
    if not group_keys:
        return
    c1, c2 = st.columns(2)
    gk = c1.selectbox("Groupe (étape)", group_keys, format_func=lambda k: group_label(eis.groups[k]),
                      key="drtv_group")
    sps = eis.group_spectra(gk)
    keys = [s.key for s in sps]
    mean = eis.groups[gk].mean_key
    sk = c2.selectbox("Spectre", keys, index=keys.index(mean) if mean in keys else 0,
                      format_func=lambda k: eis.spectra[k].label, key=f"drtv_spectrum_{gk}")
    sp = eis.spectra[sk]
    opt = OptionalSettings.from_config(config)
    tabs = st.tabs(list(SUBTABS))

    with tabs[0]:
        v = drt_view(sp)
        if v is None:
            st.info(f"Pas de DRT pour ce spectre : {sp.drt_error or 'non calculée'}.")
        else:
            _figure(P.drt_ci_figure(v, theme_mode=theme), v, "drt", "DRT", f"drt_{sk}")

    with tabs[1]:
        v = peaks_view(sp)
        if v is None:
            st.info("Pas de table des pics pour ce spectre (DRT absente, ou résultats antérieurs à l'analyse "
                    "des pics : recalculer la DRT).")
        else:
            _figure(P.peaks_area_figure(v, theme_mode=theme), v, "peaks", "DRT_peaks", f"peaks_{sk}")
            st.dataframe(pd.DataFrame(peak_rows(results, [sk])), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(peak_summary_rows(results, [sk])), hide_index=True, width="stretch")
            with st.expander(H.PEAKS_HOW_TO_READ["title"] + " (table et glossaire des colonnes)"):
                st.markdown(H.how_to_read_markdown(H.PEAKS_HOW_TO_READ))
                st.dataframe(pd.DataFrame(H.glossary_rows({**H.PEAK_GLOSSARY, **H.OPTIONAL_PEAK_GLOSSARY,
                                                           **H.PEAK_TABLE_SUMMARY_GLOSSARY})),
                             hide_index=True, width="stretch")

    with tabs[2]:
        if sp.drt is None or PFRT not in sp.drt.extras:
            _missing(PFRT, sp, launch, busy)
        else:
            normalized = st.radio("Échelle du PFRT", ["probabilité absolue (0–1)", "relatif (max = 1)"],
                                  horizontal=True, key="drtv_pfrt_norm").startswith("relatif")
            v = pfrt_view(sp, normalized)
            _figure(P.pfrt_figure(v, theme_mode=theme), v, "pfrt", "DRT_PFRT", f"pfrt_{sk}")
            _figure(P.pfrt_ensemble_figure(v, theme_mode=theme), v, "pfrt_ensemble", "PFRT_ensemble",
                    f"pfrt_ens_{sk}")
            _figure(P.pfrt_sensitivity_figure(v, theme_mode=theme), v, "pfrt_sensitivity", "PFRT_sensitivity",
                    f"pfrt_sens_{sk}")

    with tabs[3]:
        if sp.drt is None or DUAL_FIT not in sp.drt.extras:
            _missing(DUAL_FIT, sp, launch, busy)
        else:
            v = dual_view(sp, opt)
            _figure(P.bayes_factors_figure(v, theme_mode=theme), v, "bayes_factors", "Dual_fit_bayes_factors",
                    f"dual_b_{sk}")
            _figure(P.dual_decomposition_figure(v, theme_mode=theme), v, "dual_decomposition", "Dual_fit_best_model",
                    f"dual_dec_{sk}")
            cand, procs = dual_fit_tables(results, sk, opt)
            st.markdown("**Processus du meilleur modèle**")
            st.dataframe(pd.DataFrame(procs), hide_index=True, width="stretch")
            st.markdown("**Modèles candidats**")
            st.dataframe(pd.DataFrame(cand), hide_index=True, width="stretch")
            with st.expander("Glossaire des tables du dual fit"):
                st.dataframe(pd.DataFrame(H.glossary_rows({**H.DUAL_CANDIDATE_GLOSSARY, **H.DUAL_PROCESS_GLOSSARY})),
                             hide_index=True, width="stretch")

    with tabs[4]:
        v = fits_view(sp)
        if not v["models"]:
            st.info("Aucun modèle à comparer pour ce spectre (ni DRT ni fit de circuit).")
        else:
            _figure(P.fits_nyquist_figure(v, theme_mode=theme), v, "fits_nyquist", "Nyquist_fits", f"fits_{sk}")
            _figure(P.fit_residuals_figure(v, theme_mode=theme), v, "fit_residuals", "Residuals_fits",
                    f"fitres_{sk}")

    with tabs[5]:
        st.dataframe(pd.DataFrame(kk_rows(results, keys)), hide_index=True, width="stretch")
        v = kk_view(sp)
        if v is None:
            st.info((sp.kk_details or {}).get("error") or "Indicateurs Lin-KK absents (résultats antérieurs : "
                                                          "relancer l'analyse).")
        else:
            fig = kk_residuals_figure(v["f"], v["res_re_pct"], v["res_im_pct"], M=v["M"], mu=v["mu"],
                                      rms_pct=v["rms_pct"], max_pct=v["max_pct"], verdict=v["verdict"],
                                      title=f"{sp.key} — résidus Kramers-Kronig", theme_mode=theme)
            _figure(fig, v, "kk", "KK_residuals", f"kk_{sk}")
            with st.expander("Glossaire des indicateurs KK"):
                st.dataframe(pd.DataFrame(H.glossary_rows(H.KK_GLOSSARY)), hide_index=True, width="stretch")

    with tabs[6]:
        tol = float(((config.get("fit") or {}).get("drt") or {}).get("peaks", {}).get("match_tol_dec", 0.30))
        v = replicates_view(results, gk, tol)
        if v is None:
            st.info("Pas de DRT dans ce groupe.")
        else:
            _figure(P.replicates_drt_figure(v, theme_mode=theme), v, "replicates_drt", "DRT_replicates",
                    f"rep_drt_{gk}")
            _figure(P.replicates_nyquist_figure(v, theme_mode=theme),
                    {"label": gk, "columns": v["nyquist_columns"]}, "replicates_nyquist", "Nyquist_replicates",
                    f"rep_nyq_{gk}")
            st.markdown("**Reproductibilité des pics entre réplicats**")
            if v["reproducibility"]:
                st.dataframe(pd.DataFrame(v["reproducibility"]), hide_index=True, width="stretch")
            else:
                st.caption("Indisponible : pas de DRT du spectre moyen, ou aucun pic.")
            with st.expander(H.REPRODUCIBILITY_HOW_TO_READ["title"]):
                st.markdown(H.how_to_read_markdown(H.REPRODUCIBILITY_HOW_TO_READ))
                st.dataframe(pd.DataFrame(H.glossary_rows(H.REPRODUCIBILITY_GLOSSARY)), hide_index=True,
                             width="stretch")

