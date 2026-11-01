"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier."""

from types import SimpleNamespace

import numpy as np

import nws_algorithm as A
import nws_evaluation as ev


def test_planner_verdict_without_optimum_names_rho():
    kind, text = ev.verdict_planner(0.5, None, None)
    assert kind == "warning" and "ρ = 0,50" in text and "kein Optimum" in text


def test_planner_verdict_thresholds_are_inclusive_at_90_and_50_percent():
    assert ev.verdict_planner(0.1, 0.9, 0.99)[0] == "success"
    kind, text = ev.verdict_planner(0.1, 0.8999, 0.99)
    assert kind == "info" and "**90,0 %**" in text
    assert ev.verdict_planner(0.3, 0.5, 0.8)[0] == "info"
    kind, text = ev.verdict_planner(0.4, 0.4999, 0.7)
    assert kind == "warning" and "**50,0 %**" in text and "**70,0 %**" in text


def test_planner_verdict_names_both_ratios():
    kind, text = ev.verdict_planner(0.2, 0.775, 0.9456)
    assert kind == "info" and "**77,5 %**" in text and "**94,6 %**" in text
    kind, text = ev.verdict_planner(0.1, 0.921, 0.9912)
    assert kind == "success" and "**92,1 %**" in text and "**99,1 %**" in text


def _analysis(inter, degree):
    inter, degree = np.array(inter, float), np.array(degree, float)
    return SimpleNamespace(inter=inter, degree=degree, key_set=A.top_set(inter), degree_set=A.top_set(degree))


def test_key_player_verdict_three_branches():
    kind, text = ev.verdict_key_player(_analysis([1, 5, 2], [2, 3, 1]))          # Schlüsselspieler Knoten 2 hat den Höchstgrad
    assert kind == "success" and "Knoten 2" in text and "3 Nachbarn" in text
    kind, text = ev.verdict_key_player(_analysis([5, 4, 4], [2, 3, 1]))          # Schlüsselspieler Knoten 1, Höchstgrad Knoten 2
    assert kind == "warning" and "Knoten 1" in text and "(3 Nachbarn)" in text
    kind, text = ev.verdict_key_player(_analysis([2, 5, 1, 4], [3, 3, 2, 1]))    # zwei Knoten teilen sich den Höchstgrad, einer ist der Schlüsselspieler
    assert kind == "info" and "Knoten 2" in text and "2 Knoten teilen sich" in text


ROW_KEY = {"rho": 0.2, "deg_first": 23.5, "deg_tie": 0.0, "bon": 0.5, "tie_share": 38.5, "spread": 0.054}
ROW_KEY_HI = {"rho": 0.95, "deg_first": 32.5, "deg_tie": 10.0, "bon": 9.0, "tie_share": 38.5, "spread": 0.05}


def test_key_sweep_verdict_names_every_number():
    kind, text = ev.verdict_sweep_key_player([ROW_KEY, ROW_KEY_HI])
    assert kind == "info"
    for part in ("ρ = 0,20 in 0,0 %", "ρ = 0,95 in 10,0 %", "23,5 % bzw. 32,5 %", "0,5 % bzw. 9,0 %", "38,5 %", "um 5,4 %"):
        assert part in text, part


def test_planner_sweep_verdict():
    rows = [{"rho": 0.1, "act_med": 0.904, "act_min": 0.894, "reg_act": 0.889}, {"rho": 0.49, "act_med": 0.044, "act_min": 0.04, "reg_act": 0.039}]
    kind, text = ev.verdict_sweep_planner(rows)
    assert kind == "info" and "ρ = 0,10 erreicht das Gleichgewicht im Median 90,4 %" in text and "nur noch 4,4 %" in text and "bei 4,0 %" in text and "3,9 %" in text


def test_budget_sweep_verdict():
    rows = [{"budget": 0.01, "cos_local": 0.99996, "cos_perron": 0.98, "single": 0.394, "uniform": 0.954},
            {"budget": 1e6, "cos_local": 0.97, "cos_perron": 0.99999, "single": 0.378, "uniform": 0.871}]
    kind, text = ev.verdict_sweep_budget(rows)
    assert kind == "info"
    for part in ("Budget 0,01", "Median 1,0000", "zum Perron-Eigenvektor 0,9800", "bei 1000000", "(Kosinus 1,0000; zu M²·1 nur noch 0,9700)", "39,4 %", "37,8 %", "95,4 %", "87,1 %"):
        assert part in text, part


def test_directed_sweep_verdict_uses_the_middle_row():
    rows = [{"rho": 0.2, "out_neq_in": 1.0, "sym_miss": 2.0}, {"rho": 0.5, "out_neq_in": 95.0, "sym_miss": 73.5}, {"rho": 0.8, "out_neq_in": 3.0, "sym_miss": 4.0}]
    kind, text = ev.verdict_sweep_directed(rows)
    assert kind == "info" and "ρ = 0,50" in text and "95,0 %" in text and "73,5 %" in text
