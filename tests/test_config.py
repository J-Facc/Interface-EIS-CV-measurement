"""Tests pour core/config.py — circuit par défaut (fit.circuit) et réglages DRT."""

import math

import pytest
from pydantic import ValidationError

from core.config import AppSettings, load_config, config_to_dict
from core.pipeline import circuit_fit_from_config
from circuit import parse_circuit


def test_circuit_bounds_and_guesses_are_floats():
    """Guess et bornes chargés depuis le YAML sont des float (garde-fou anti-piège YAML
    1.1 : sans typage, « 1.0e9 » resterait une chaîne)."""
    cfg = config_to_dict(load_config())
    for name, p in cfg["fit"]["circuit"]["parameters"].items():
        for key in ("initial", "lower", "upper"):
            v = p[key]
            assert v is None or isinstance(v, float), f"{name}.{key} = {v!r} n'est pas un float"


def test_default_circuit_parameters_match_the_expression_exactly():
    """Les paramètres configurés couvrent EXACTEMENT ceux de l'expression (un nom en
    trop ou manquant ferait refuser l'analyse par compile_circuit_fit)."""
    c = config_to_dict(load_config())["fit"]["circuit"]
    _z, names = parse_circuit(c["expression"])
    assert set(c["parameters"]) == set(names)
    assert c["target_param"] in names


def test_default_circuit_compiles_into_a_circuit_fit():
    cf = circuit_fit_from_config(config_to_dict(load_config()))
    assert cf.target_param == "Rct"
    assert list(cf.param_names) == ["Re", "Re_prime", "Rct", "R_D", "tau_d", "Qdl", "alpha", "Cb"]
    assert cf.specs["alpha"].lower == 0.3 and cf.specs["alpha"].upper == 1.0


def test_yaml_and_pydantic_defaults_agree():
    """Le YAML livré et les défauts Pydantic (sans YAML) décrivent le MÊME circuit."""
    from_yaml = config_to_dict(load_config())["fit"]["circuit"]
    from_code = config_to_dict(AppSettings())["fit"]["circuit"]
    assert from_yaml == from_code


def test_a_null_bound_means_unbounded():
    cfg = config_to_dict(load_config())
    cfg["fit"]["circuit"]["parameters"]["Rct"]["upper"] = None
    cfg["fit"]["circuit"]["parameters"]["Re"]["lower"] = None
    cf = circuit_fit_from_config(cfg)
    assert cf.specs["Rct"].upper == math.inf and cf.specs["Re"].lower == -math.inf


def test_drt_defaults_and_mode_validation():
    drt = config_to_dict(load_config())["fit"]["drt"]
    assert drt["enabled"] is True and drt["mode"] == "optimize"
    with pytest.raises(ValidationError, match="optimize"):
        AppSettings.model_validate({"fit": {"drt": {"mode": "nuts"}}})


def test_obsolete_persistence_keys_are_gone():
    """La structure d'erreur n'est plus persistée (AUDIT.md ERR-2) : seule reste
    min_replicates ; l'ancienne section bounds_randles_full a disparu."""
    fit = config_to_dict(load_config())["fit"]
    assert fit["error_structure"] == {"min_replicates": 3}
    assert "bounds_randles_full" not in fit


def test_drt_engine_settings_match_the_engine_defaults():
    """Les réglages d'inversion de fit.drt (YAML ET Pydantic) valent les défauts du moteur :
    transmis au moteur, ils ne changent aucun résultat."""
    import drt.engine as eng

    expected = {"nonneg": eng.DEFAULT_NONNEG, "init_from_ridge": eng.DEFAULT_INIT_FROM_RIDGE,
                "random_seed": eng.DEFAULT_RANDOM_SEED, "chains": eng.DEFAULT_CHAINS,
                "warmup": eng.DEFAULT_WARMUP, "samples": eng.DEFAULT_SAMPLES,
                "adapt_delta": eng.DEFAULT_ADAPT_DELTA, "max_iter": eng.DEFAULT_MAX_ITER}
    for drt in (config_to_dict(load_config())["fit"]["drt"], config_to_dict(AppSettings())["fit"]["drt"]):
        assert {k: drt[k] for k in expected} == expected


def test_an_unknown_drt_key_is_rejected_but_known_ones_are_accepted():
    cfg = AppSettings.model_validate({"fit": {"drt": {"mode": "sample", "chains": 8, "samples": 500}}})
    assert cfg.fit.drt.chains == 8 and cfg.fit.drt.samples == 500
    with pytest.raises(ValidationError, match="chain"):
        AppSettings.model_validate({"fit": {"drt": {"chain": 8}}})      # faute de frappe
    with pytest.raises(ValidationError, match="tau_min"):
        AppSettings.model_validate({"fit": {"drt": {"tau_min": 1e-6}}})  # non lu par le moteur


def test_configured_drt_settings_reach_fit_drt(monkeypatch):
    """Les réglages configurés sont transmis à fit_drt ; les absents restent au défaut moteur."""
    from core.pipeline import _drt_request

    cfg = config_to_dict(AppSettings.model_validate({"fit": {"drt": {"chains": 2, "warmup": 100}}}))
    kw = _drt_request(cfg, None, None)
    assert kw["chains"] == 2 and kw["warmup"] == 100 and kw["mode"] == "optimize"
    assert _drt_request({"fit": {"drt": {"mode": "optimize"}}}, None, None) == {"engine": "bayes_drt2",
                                                                               "mode": "optimize"}


def test_the_drt_engine_is_validated_and_bayes_drt2_stays_the_default():
    import drt.engine as eng
    from core.config import DRT_ENGINES

    assert DRT_ENGINES == eng.ENGINES
    assert config_to_dict(load_config())["fit"]["drt"]["engine"] == eng.DEFAULT_ENGINE == "bayes_drt2"
    assert config_to_dict(AppSettings())["fit"]["drt"]["engine"] == "bayes_drt2"
    assert AppSettings.model_validate({"fit": {"drt": {"engine": "hybdrt"}}}).fit.drt.engine == "hybdrt"
    with pytest.raises(ValidationError, match="engine"):
        AppSettings.model_validate({"fit": {"drt": {"engine": "pyDRTtools"}}})


def test_hybdrt_settings_match_the_engine_defaults_and_reject_unknown_keys():
    import drt.engine_hybdrt as hyb

    expected = {"nonneg": hyb.DEFAULT_NONNEG, "max_iter": hyb.DEFAULT_MAX_ITER, "n_tau": hyb.DEFAULT_N_TAU,
                "extend_decades": hyb.DEFAULT_EXTEND_DECADES}
    for drt in (config_to_dict(load_config())["fit"]["drt"], config_to_dict(AppSettings())["fit"]["drt"]):
        assert drt["hybdrt"] == expected
    with pytest.raises(ValidationError, match="chains"):
        AppSettings.model_validate({"fit": {"drt": {"hybdrt": {"chains": 4}}}})   # réglage bayes_drt2


def test_hybdrt_request_carries_only_hybdrt_settings():
    """Moteur hybdrt : le mode (bayes_drt2) est ignoré, le sous-bloc hybdrt est transmis."""
    from core.pipeline import _drt_request, drt_mode_of

    cfg = config_to_dict(AppSettings.model_validate(
        {"fit": {"drt": {"engine": "hybdrt", "mode": "sample", "hybdrt": {"max_iter": 300}}}}))
    kw = _drt_request(cfg, None, "sample")
    assert kw == {"engine": "hybdrt", "nonneg": True, "max_iter": 300, "n_tau": 2000, "extend_decades": 1.0}
    assert drt_mode_of(kw) == "qphb"
    assert drt_mode_of(_drt_request(config_to_dict(AppSettings()), None, "sample")) == "sample"


def test_peak_settings_defaults_match_the_computation_and_are_validated():
    from core.drt_peaks import PeakSettings

    expected = {k: v for k, v in PeakSettings().to_dict().items()}
    for drt in (config_to_dict(load_config())["fit"]["drt"], config_to_dict(AppSettings())["fit"]["drt"]):
        assert drt["peaks"] == expected
    with pytest.raises(ValidationError, match="edge_frac"):
        AppSettings.model_validate({"fit": {"drt": {"peaks": {"edge_frac": 2.0}}}})
    with pytest.raises(ValidationError, match="prominance"):
        AppSettings.model_validate({"fit": {"drt": {"peaks": {"prominance": 0.05}}}})   # faute de frappe
    cfg = AppSettings.model_validate({"fit": {"drt": {"peaks": {"labels": [
        {"tau_min": 1e-5, "tau_max": 1e-3, "name": "Transfert de charge"}]}}}})
    assert PeakSettings.from_config(config_to_dict(cfg)).labels == ((1e-5, 1e-3, "Transfert de charge"),)

