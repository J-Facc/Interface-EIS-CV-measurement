"""Page 2 — Import & nettoyage : un DOSSIER par canal, assignation (vérifiable), nettoyage.

Chaque canal reçoit le dossier de ses mesures (``probe/``, ``calibration/``, ``bare/`` ;
noms ``probe_eis_e1_r1.txt``, ``eis_e1_1.00e-08M_r1.txt``… ; ``.mpr`` convertis) : l'assignation
est lue dans les noms (``core/folder_import.py``) et reste corrigeable dans le tableau. Des
fichiers isolés peuvent encore être déposés (pré-remplissage indicatif).

Aucune physique ici : détection, contrôles et nettoyage viennent de ``core/assignment.py``.
Nettoyage : revue graphe par graphe des spectres EIS et des courbes CV — retrait de points
(portion de courbe) au lasso, ou suppression d'un réplicat entier (colonne « Exclure »).
Produit ``state.MEASUREMENTS`` (réplicats conservés individuellement), seule entrée des pages
suivantes.
"""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from core.assignment import (
    LEVEL_ERROR,
    AssignmentRow,
    check_assignment,
    load_cv_base,
    load_eis_base,
    clean_files,
    detect_kind,
    guess_rows,
    has_errors,
    measurement_summary_rows,
    step_options,
)
from core.config import config_to_dict, load_config
from core.experiment import KIND_CV, KIND_EIS, KINDS, Channel, Experiment, format_concentration
from core.folder_import import EXTENSIONS, import_channel_folder, reassign_steps, same_concentrations
from core.mpr_converter import is_mpr, mpr_to_csv_bytes
from plotting.cv_plots import cv_points_figure
from plotting.eis_plots import nyquist_points_figure
from ui import nav
from core import app_state as S

_COLS = {"filename": "Fichier", "detected_kind": "Détecté", "kind": "Type", "channel": "Canal",
         "electrode": "Électrode", "step": "Étape", "replicate": "Réplicat", "exclude": "Exclure"}


def _config() -> dict:
    return config_to_dict(load_config())


def _ingest(uploaded) -> list:
    """Ajoute les fichiers déposés absents de l'état. Retourne les messages d'erreur."""
    raw = st.session_state[S.RAW_FILES]
    errors, new = [], []
    for uf in uploaded or []:
        data = uf.getvalue()
        fid = f"{uf.name}#{hashlib.sha256(data).hexdigest()[:8]}"
        if fid in raw:
            continue
        name = uf.name
        if is_mpr(name):
            try:
                data = mpr_to_csv_bytes(data)
            except Exception as exc:          # lecteur .mpr tiers : message, jamais de crash
                errors.append(f"« {name} » : conversion .mpr impossible — {exc}")
                continue
        raw[fid] = {"name": name, "content": data, "kind": detect_kind(data)}
        new.append((fid, name, raw[fid]["kind"]))
    if new:
        rows = [AssignmentRow.from_dict(d) for d in st.session_state[S.ASSIGNMENT]]
        rows += guess_rows(new, st.session_state[S.EXPERIMENT])
        st.session_state[S.ASSIGNMENT] = [r.to_dict() for r in rows]
        S.invalidate_measurements(st.session_state)
    return errors


FOLDER_ISSUES = "folder_issues"        # {canal: [Issue]} du dernier import de dossier
FOLDER_CONCS = "folder_concentrations"  # {canal: [mol/L]} lues dans les noms
FOLDER_IGNORED = "folder_ignored"       # {canal: [(chemin, raison)]} fichiers non importés


def _ingest_folder(channel_id: int, uploaded) -> None:
    """(Ré)importe le dossier d'un canal : remplace ses fichiers et ses lignes, garde le reste."""
    files = [(uf.name, uf.getvalue()) for uf in uploaded or []]
    digest = hashlib.sha256(repr(sorted((n, hashlib.sha256(b).hexdigest()) for n, b in files)).encode()).hexdigest()
    key = f"_imp_dir_digest_{channel_id}"
    if not files or st.session_state.get(key) == digest:
        return
    res = import_channel_folder(files, st.session_state[S.EXPERIMENT], channel_id)
    prefix = f"C{channel_id}/"
    raw = {k: v for k, v in st.session_state[S.RAW_FILES].items() if not k.startswith(prefix)}
    raw.update(res.raw_files)
    rows = [d for d in st.session_state[S.ASSIGNMENT] if not str(d["file_id"]).startswith(prefix)]
    rows += [r.to_dict() for r in res.rows]
    st.session_state[S.RAW_FILES] = raw
    st.session_state[S.ASSIGNMENT] = rows
    st.session_state.setdefault(FOLDER_ISSUES, {})[channel_id] = res.issues
    st.session_state.setdefault(FOLDER_CONCS, {})[channel_id] = res.concentrations_found
    st.session_state.setdefault(FOLDER_IGNORED, {})[channel_id] = res.ignored
    st.session_state[key] = digest
    S.invalidate_measurements(st.session_state)


def _adopt_concentrations(channel_id: int, concs: list) -> None:
    """Remplace les concentrations du canal par celles lues dans les noms, puis réaffecte conc_i."""
    exp = st.session_state[S.EXPERIMENT]
    chans = [Channel(c.id, c.biomarker, list(concs) if c.id == channel_id else list(c.concentrations))
             for c in exp.channels]
    new = Experiment(biomarkers=list(exp.biomarkers), channels=chans, name=exp.name, created_at=exp.created_at)
    S.new_experiment(st.session_state, new)
    rows = reassign_steps([AssignmentRow.from_dict(d) for d in st.session_state[S.ASSIGNMENT]], new)
    st.session_state[S.ASSIGNMENT] = [r.to_dict() for r in rows]
    issues = st.session_state.get(FOLDER_ISSUES, {}).get(channel_id, [])
    st.session_state[FOLDER_ISSUES][channel_id] = [i for i in issues if "absente de la configuration" not in i.message]


def _channel_folders(exp) -> None:
    st.caption("Un dossier par canal, tel qu'il sort du poste de mesure (sous-dossiers compris). Fichiers EC-Lab "
               "nommés `<libre>_<NN>_<CV|PEIS>_C<nn>.mpr` : la partie libre contient l'électrode (`w3`) et "
               "`bare`, `probe` ou la concentration (`10-18` = 1e-18 M), à n'importe quelle position — ex. "
               "`10-18_w3_01_CV_C01.mpr`. `.mpr` converti automatiquement ; `.txt/.csv/.mpt` aussi lus. "
               "Tout autre fichier (autres techniques, réglages, journaux…) est ignoré.")
    for ch in exp.channels:
        with st.container(border=True):
            st.markdown(f"**Canal {ch.id} — {ch.biomarker}** · concentrations configurées : "
                        + ", ".join(format_concentration(c) for c in ch.concentrations))
            gen = st.session_state.get(f"_imp_dir_gen_{ch.id}", 0)      # nouvelle clé = widget vidé
            # Pas de filtre ``type`` : Streamlit marquerait en erreur chaque fichier annexe du dossier
            # (.mps, .mpl…). Tout est reçu, le tri se fait sur les noms (core/folder_import.py).
            up = st.file_uploader(f"Dossier du canal {ch.id}", accept_multiple_files="directory",
                                  key=f"imp_dir_{ch.id}_{gen}")
            _ingest_folder(ch.id, up)
            mine = [d for d in st.session_state[S.ASSIGNMENT] if str(d["file_id"]).startswith(f"C{ch.id}/")]
            ignored = st.session_state.get(FOLDER_IGNORED, {}).get(ch.id) or []
            if ignored:
                with st.expander(f"{len(ignored)} fichier(s) ignoré(s) (noms hors conventions, doublons)"):
                    st.dataframe(pd.DataFrame(ignored, columns=["Fichier", "Raison"]), hide_index=True,
                                 width="stretch")
            if not mine:
                if ignored:
                    st.warning("Aucun fichier de mesure reconnu dans ce dossier.")
                continue
            kept = [d for d in mine if not d["exclude"]]
            st.caption(f"{len(mine)} fichier(s) : {sum(d['kind'] == 'EIS' for d in kept)} EIS, "
                       f"{sum(d['kind'] == 'CV' for d in kept)} CV retenus ; électrode(s) "
                       + ", ".join(str(e) for e in sorted({d['electrode'] for d in kept if d['electrode']})) + ".")
            found = st.session_state.get(FOLDER_CONCS, {}).get(ch.id) or []
            configured = list(ch.concentrations)
            if found and not same_concentrations(found, configured):
                st.warning("Concentrations lues dans les noms : " + ", ".join(format_concentration(c) for c in found)
                           + " — différentes de la configuration du canal.")
                if st.button(f"Adopter ces concentrations pour le canal {ch.id}", key=f"imp_adopt_{ch.id}"):
                    _adopt_concentrations(ch.id, found)
                    st.rerun()
            for i in st.session_state.get(FOLDER_ISSUES, {}).get(ch.id, []):
                (st.error if i.level == LEVEL_ERROR else st.warning)(i.message)
            if st.button(f"🗑️ Retirer le dossier du canal {ch.id}", key=f"imp_rm_{ch.id}"):
                prefix = f"C{ch.id}/"
                st.session_state[S.RAW_FILES] = {k: v for k, v in st.session_state[S.RAW_FILES].items()
                                                 if not k.startswith(prefix)}
                st.session_state[S.ASSIGNMENT] = [d for d in st.session_state[S.ASSIGNMENT]
                                                  if not str(d["file_id"]).startswith(prefix)]
                st.session_state.get(FOLDER_ISSUES, {}).pop(ch.id, None)
                st.session_state.get(FOLDER_IGNORED, {}).pop(ch.id, None)
                st.session_state.pop(f"_imp_dir_digest_{ch.id}", None)
                st.session_state[f"_imp_dir_gen_{ch.id}"] = gen + 1
                S.invalidate_measurements(st.session_state)
                st.rerun()


def _assignment_editor(exp) -> list:
    rows = [AssignmentRow.from_dict(d) for d in st.session_state[S.ASSIGNMENT]]
    df = pd.DataFrame([r.to_dict() for r in rows])
    view = df[list(_COLS)].rename(columns=_COLS)
    key = ("assign_" + hashlib.sha256("|".join(df["file_id"]).encode()).hexdigest()[:10]
           + f"_{st.session_state.get(_ASSIGN_GEN, 0)}")
    edited = st.data_editor(
        view, key=key, hide_index=True, width="stretch", num_rows="fixed",
        disabled=["Fichier", "Détecté"],
        column_config={
            "Type": st.column_config.SelectboxColumn(options=list(KINDS), required=True),
            "Canal": st.column_config.SelectboxColumn(options=exp.channel_ids(), required=True),
            "Électrode": st.column_config.SelectboxColumn(options=[1, 2], required=True),
            "Étape": st.column_config.SelectboxColumn(options=step_options(exp), required=True),
            "Réplicat": st.column_config.NumberColumn(min_value=1, step=1, required=True),
            "Exclure": st.column_config.CheckboxColumn(help="Ignorer ce fichier au nettoyage"),
        },
    )
    back = edited.rename(columns={v: k for k, v in _COLS.items()})
    new_rows = []
    for r, (_, e) in zip(rows, back.iterrows()):
        d = r.to_dict()
        d.update({k: (None if pd.isna(e[k]) else e[k]) for k in _COLS if k not in ("filename", "detected_kind")})
        new_rows.append(AssignmentRow.from_dict(d))
    if [r.to_dict() for r in new_rows] != [r.to_dict() for r in rows]:
        st.session_state[S.ASSIGNMENT] = [r.to_dict() for r in new_rows]
        S.invalidate_measurements(st.session_state)
    return new_rows


_CACHE = "_eis_base_cache"   # {(file_id, fréquences parasites): (data, warnings)} — lecture unique
_CV_CACHE = "_cv_base_cache"  # {file_id: (data, warnings)} des CV (cycle retenu) — lecture unique
_WALK = "imp_walk_idx"        # position dans la revue EIS
_WALK_CV = "imp_walk_idx_cv"  # position dans la revue CV
_WALK_KIND = "imp_walk_kind"
_ASSIGN_GEN = "_assign_gen"   # change la clé du tableau d'assignation quand la revue modifie « Exclure »


def _eis_cache(config: dict) -> tuple:
    """Cache des spectres EIS déjà lus, et clé de configuration (le cache change avec elle)."""
    cfg_key = (tuple(config["fit"]["n_freqs_parasites"]), float(config["fit"]["tol_parasites"]))
    cache = st.session_state.setdefault(_CACHE, {})
    if cache.get("__cfg__") != cfg_key:
        cache.clear()
        cache["__cfg__"] = cfg_key
    return cache, cfg_key


def _cv_cache(config: dict, rows: list) -> dict:
    """Cache des CV déjà lues. Il dépend du cycle conservé : si celui-ci change, les indices de
    points CV retirés à la main ne désignent plus les mêmes points — ils sont abandonnés."""
    cycle = str(config["cv"]["cycle"])
    cache = st.session_state.setdefault(_CV_CACHE, {})
    if cache.get("__cfg__") != cycle:
        if "__cfg__" in cache:
            cv_ids = {r.file_id for r in rows if r.kind == KIND_CV}
            for fid in cv_ids:
                st.session_state[S.EXCLUDED_POINTS].pop(fid, None)
        cache.clear()
        cache["__cfg__"] = cycle
    return cache


def _walk_rows(rows: list, kind: str = KIND_EIS) -> list:
    """Courbes à revoir (réplicats supprimés compris, pour pouvoir les rétablir)."""
    from core.experiment import step_sort_key
    sel = [r for r in rows if r.kind == kind and r.step]
    return sorted(sel, key=lambda r: (r.channel or 0, r.electrode or 0, step_sort_key(r.step), r.replicate or 0))


def _set_exclude(file_id: str, value: bool) -> None:
    """Supprime (ou rétablit) un réplicat entier : colonne « Exclure » de l'assignation."""
    for d in st.session_state[S.ASSIGNMENT]:
        if d["file_id"] == file_id:
            d["exclude"] = bool(value)
    st.session_state[_ASSIGN_GEN] = st.session_state.get(_ASSIGN_GEN, 0) + 1
    S.invalidate_measurements(st.session_state)
    st.session_state["_walk_dirty"] = True


def _load_base(r, kind: str, config: dict, rows: list):
    raw = st.session_state[S.RAW_FILES]
    cache = _eis_cache(config)[0] if kind == KIND_EIS else _cv_cache(config, rows)
    if r.file_id not in cache:
        try:
            content = raw[r.file_id]["content"]
            cache[r.file_id] = (load_eis_base(content, r.filename, config) if kind == KIND_EIS
                                else load_cv_base(content, r.filename, config["cv"]["cycle"]))
        except (ValueError, KeyError) as exc:
            cache[r.file_id] = exc if isinstance(exc, ValueError) else ValueError(f"« {r.filename} » : contenu introuvable.")
    return cache[r.file_id]


@st.fragment
def _cleaning_walkthrough(rows: list, config: dict) -> None:
    """Une courbe à la fois (EIS ou CV) : sélection au lasso → « Valider la suppression » passe à
    la suivante ; « Supprimer ce réplicat » écarte la courbe entière ; « Précédent » / « Suivant »
    pour naviguer. Fragment : seules ces actions sont recalculées."""
    kinds = [k for k in (KIND_EIS, KIND_CV) if _walk_rows(rows, k)]
    if not kinds:
        return
    if st.session_state.get(_WALK_KIND) not in kinds:
        st.session_state[_WALK_KIND] = kinds[0]
    labels = {KIND_EIS: "Spectres EIS", KIND_CV: "Courbes CV"}
    kind = st.radio("Courbes à nettoyer", kinds, key=_WALK_KIND, horizontal=True,
                    format_func=lambda k: labels[k])
    walk = _walk_rows(rows, kind)
    idx_key = _WALK if kind == KIND_EIS else _WALK_CV
    noun = "Spectre" if kind == KIND_EIS else "Courbe CV"
    n = len(walk)
    i = min(max(int(st.session_state.get(idx_key, 0)), 0), n - 1)
    r = walk[i]
    excluded = st.session_state[S.EXCLUDED_POINTS].get(r.file_id, [])
    st.progress((i + 1) / n, text=f"{noun} {i + 1} / {n} — canal {r.channel} · électrode {r.electrode} · "
                                   f"{r.step} · réplicat {r.replicate} — {r.filename}")

    def go(k):
        st.session_state[idx_key] = min(max(k, 0), n - 1)

    def validate(fid, points, k):
        if points:
            st.session_state[S.EXCLUDED_POINTS][fid] = sorted(set(st.session_state[S.EXCLUDED_POINTS]
                                                                   .get(fid, [])) | set(points))
            S.invalidate_measurements(st.session_state)
            st.session_state["_walk_dirty"] = True
        go(k)

    def restore(fid):
        st.session_state[S.EXCLUDED_POINTS].pop(fid, None)
        S.invalidate_measurements(st.session_state)
        st.session_state["_walk_dirty"] = True

    def drop_replicate(fid, k):
        _set_exclude(fid, True)
        go(k)

    base = _load_base(r, kind, config, rows)
    sel = []
    if r.exclude:
        st.warning("🗑️ Réplicat supprimé : cette courbe est ignorée au nettoyage. « Rétablir ce réplicat » "
                   "pour la réintégrer.")
    if isinstance(base, Exception):
        st.error(str(base))
    else:
        data = base[0]
        title = ("Réplicat supprimé — aperçu" if r.exclude
                 else "Sélectionnez au lasso les points à supprimer")
        if kind == KIND_EIS:
            fig = nyquist_points_figure(data["f"], data["Zre"], data["Zim"], excluded, title=title,
                                        theme_mode=st.session_state[S.THEME])
        else:
            fig = cv_points_figure(data["E"], data["I"], excluded, title=title,
                                   theme_mode=st.session_state[S.THEME])
        if r.exclude:
            st.plotly_chart(fig, key=f"imp_walk_chart_{r.file_id}", width="stretch")
        else:
            event = st.plotly_chart(fig, key=f"imp_walk_chart_{r.file_id}", on_select="rerun", width="stretch")
            if event and getattr(event, "selection", None) and event.selection.points:
                sel = sorted({p["point_index"] for p in event.selection.points if p.get("curve_number", 0) == 0})
    c1, c2, c3, c4, c5 = st.columns([1, 2, 2, 2, 1])
    c1.button("⬅️ Précédent", disabled=i == 0, key="imp_walk_prev", width="stretch", on_click=go, args=(i - 1,))
    label = (f"✅ Supprimer {len(sel)} point(s) et passer au suivant" if sel
             else "✅ Valider (aucun point supprimé) et passer au suivant")
    c2.button(label, type="primary", key="imp_walk_ok", width="stretch", on_click=validate,
              args=(r.file_id, sel, i + 1), disabled=r.exclude)
    c3.button("↩️ Restaurer les points de cette courbe", disabled=not excluded or r.exclude,
              key="imp_walk_restore", width="stretch", on_click=restore, args=(r.file_id,))
    if r.exclude:
        c4.button("♻️ Rétablir ce réplicat", key="imp_walk_keep", width="stretch",
                  on_click=_set_exclude, args=(r.file_id, False))
    else:
        c4.button("🗑️ Supprimer ce réplicat", key="imp_walk_drop", width="stretch",
                  help="Écarte la courbe entière du nettoyage (colonne « Exclure » du tableau).",
                  on_click=drop_replicate, args=(r.file_id, i + 1))
    c5.button("Suivant ➡️", disabled=i == n - 1, key="imp_walk_next", width="stretch", on_click=go, args=(i + 1,))
    n_ex = sum(1 for w in walk if not w.exclude and st.session_state[S.EXCLUDED_POINTS].get(w.file_id))
    n_drop = sum(1 for w in walk if w.exclude)
    st.caption(f"{len(excluded)} point(s) supprimé(s) sur cette courbe · {n_ex} courbe(s) modifiée(s) et "
               f"{n_drop} réplicat(s) supprimé(s) sur {n}.")
    if st.session_state.pop("_walk_dirty", False):
        st.rerun()      # suppression : le reste de la page (mesures nettoyées) doit se mettre à jour


def _render_issues(issues: list) -> None:
    for i in issues:
        (st.error if i.level == LEVEL_ERROR else st.warning)(i.message)


def render() -> None:
    st.title("📂 Import & nettoyage")
    exp = st.session_state.get(S.EXPERIMENT)
    if exp is None:
        st.warning("Validez d'abord la configuration de l'expérience.")
        nav.link("config", "→ Configuration")
        st.stop()
    config = _config()

    st.subheader("1. Dépôt — un dossier par canal")
    _channel_folders(exp)
    with st.expander("Fichiers isolés (hors arborescence, assignation à compléter à la main)"):
        uploaded = st.file_uploader("Fichiers EC-Lab (EIS et CV) : .txt, .csv, .mpt, .mpr",
                                    type=list(EXTENSIONS), accept_multiple_files=True, key="imp_uploader")
        for msg in _ingest(uploaded):
            st.error(msg)
    raw = st.session_state[S.RAW_FILES]
    if not raw:
        st.info("Déposez le dossier de chaque canal : l'assignation (électrode, étape, réplicat) est lue dans "
                "les noms de fichiers.")
        return
    c1, c2 = st.columns([3, 1])
    c1.caption(f"{len(raw)} fichier(s) déposé(s) — "
               f"{sum(1 for v in raw.values() if v['kind'] == 'EIS')} EIS, "
               f"{sum(1 for v in raw.values() if v['kind'] == 'CV')} CV.")
    if c2.button("🗑️ Retirer tous les fichiers"):
        for k in [k for k in st.session_state if str(k).startswith("_imp_dir_digest_")]:
            del st.session_state[k]
        for ch in exp.channels:
            st.session_state[f"_imp_dir_gen_{ch.id}"] = st.session_state.get(f"_imp_dir_gen_{ch.id}", 0) + 1
        st.session_state[FOLDER_ISSUES] = {}
        st.session_state[FOLDER_IGNORED] = {}
        st.session_state[S.RAW_FILES] = {}
        st.session_state[S.ASSIGNMENT] = []
        st.session_state[S.EXCLUDED_POINTS] = {}
        S.invalidate_measurements(st.session_state)
        st.rerun()

    st.subheader("2. Assignation")
    st.caption("Lue dans les noms pour les dossiers de canal, indicative pour les fichiers isolés : vérifiez et "
               "corrigez au besoin. "
               "Étapes : bare (électrode nue), probe (sonde), conc_i (i-ème concentration du canal).")
    rows = _assignment_editor(exp)
    issues = check_assignment(rows, exp)
    _render_issues(issues)

    st.subheader("3. Nettoyage")
    st.markdown("**Revue des spectres EIS et des courbes CV** — un graphe à la fois : les points "
                "sélectionnés au lasso (ou à la boîte) sont supprimés à la validation — une portion de "
                "courbe — et « Supprimer ce réplicat » écarte la courbe entière (rétablissable).")
    if not has_errors(issues):
        _cleaning_walkthrough(rows, config)
    st.caption("EIS : séparateur auto, signe de Zim (EC-Lab), suppression des fréquences parasites "
               f"{config['fit']['n_freqs_parasites']} Hz (± {config['fit']['tol_parasites']} Hz), tri HF → BF. "
               f"CV : colonnes auto, courant en A, cycle conservé : {config['cv']['cycle']}, ordre chronologique. "
               "Les réplicats sont conservés individuellement.")
    if st.button("🧹 Nettoyer toutes les données", type="primary", disabled=has_errors(issues)):
        contents = {fid: v["content"] for fid, v in raw.items()}
        cache, _ = _eis_cache(config)
        eis_cache = {k: v for k, v in cache.items() if k != "__cfg__" and not isinstance(v, Exception)}
        cvc = _cv_cache(config, rows)
        cv_cache = {k: v for k, v in cvc.items() if k != "__cfg__" and not isinstance(v, Exception)}
        ms, report = clean_files(rows, contents, exp, config, st.session_state[S.EXCLUDED_POINTS], eis_cache,
                                 cv_cache)
        cache.update(eis_cache)
        cvc.update(cv_cache)
        S.invalidate_measurements(st.session_state)
        st.session_state[S.MEASUREMENTS] = ms or None
        st.session_state[S.CLEANING_REPORT] = [i for i in report if i not in issues]
        st.rerun()

    ms = st.session_state.get(S.MEASUREMENTS)
    _render_issues(st.session_state.get(S.CLEANING_REPORT) or [])
    if ms:
        st.success(f"✅ {len(ms)} mesure(s) nettoyée(s).")
        st.dataframe(pd.DataFrame(measurement_summary_rows(ms)), hide_index=True, width="stretch")
        nav.link("viz", "→ Visualisation")
