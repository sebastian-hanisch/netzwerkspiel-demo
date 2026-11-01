"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink und Auswahlregler."""

import nws_constants as C
import nws_evaluation as ev
import nws_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for preset in C.PRESETS.values():
        assert preset["kind"] in C.KINDS
        assert C.N_MIN <= preset["n"] <= C.N_MAX and C.RHO_MIN <= preset["rho"] <= C.RHO_MAX
        assert C.BUDGET_MIN <= preset["budget"] <= C.BUDGET_MAX and 0 <= preset["seed"] <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Standardfall (Voreinstellung)"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_clamp_value_limits_numbers_and_rejects_unknown_choices():
    spec_rho, spec_kind = P.SETTING_SPECS["rho_slider"], P.SETTING_SPECS["kind_radio"]
    assert P.clamp_value(spec_rho, 5.0) == C.RHO_MAX and P.clamp_value(spec_rho, -1.0) == C.RHO_MIN
    assert P.clamp_value(spec_rho, 0.3333) == 0.33
    assert P.clamp_value(P.SETTING_SPECS["n_slider"], 1000) == C.N_MAX
    assert P.clamp_value(spec_kind, "skalenfrei") == "skalenfrei" and P.clamp_value(spec_kind, "unsinn") is None


def test_a_planner_exists_in_the_default_setting():
    assert C.DEFAULT_RHO < C.PLANNER_RHO_LIMIT


def test_the_sweep_rhos_cover_both_sides_of_the_planner_limit():
    assert min(C.RHO_SWEEP) < C.PLANNER_RHO_LIMIT <= max(C.RHO_SWEEP) and max(C.RHO_PLANNER_SWEEP) < C.PLANNER_RHO_LIMIT
