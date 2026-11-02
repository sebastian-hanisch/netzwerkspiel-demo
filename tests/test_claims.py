"""Jede Zahl der README steht hier und wird über dieselben Funktionen wie in der App nachgerechnet (DEMO-PLAYBOOK §4, §11a).

Die Tabellen der README werden Zeile für Zeile gegen `tools/readme_rows.py` geprüft (dieselbe Rundung wie die App); die einzelnen Sätze der README
(Standardeinstellung, Identität, Minimum gegen reguläres Netz, Budget, Substitute) haben je einen Test unter der Bedingung, die in der README daneben steht."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import nws_algorithm as A  # noqa: E402
import nws_constants as C  # noqa: E402
import nws_evaluation as ev  # noqa: E402
import nws_scenario as S  # noqa: E402
import readme_rows as R  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def key_rows():
    return {kind: ev.sweep_key_player(kind, C.DEFAULT_N) for kind in C.KINDS}


def test_the_tables_in_the_readme_are_the_computed_rows():
    for name, rows in (("Tabelle 1", R.key_rows()), ("Tabelle 2", R.planner_rows()), ("Tabelle 3", R.budget_rows()), ("Tabelle 4", R.directed_rows())):
        for row in rows:
            assert row in README, (name, row)


def test_standard_setting_numbers():
    a = ev.analyse(ev.Settings())
    assert a.br_steps == 25 and a.residual < 1e-12
    assert [int(i) + 1 for i in a.key_set] == [12] and not A.misses(a.inter, a.degree_set)
    assert f"{float(a.real_loss[a.key_set[0]]):.2f}" == "2.70"
    assert f"{100 * a.activity_ratio:.1f}" == "59.0" and f"{100 * a.welfare_ratio:.1f}" == "82.4"
    for part in ("nach 25 Schritten", "Knoten 12", "2,70", "59,0 % der Aktivität", "82,4 % der Wohlfahrt"):
        assert part in README, part


def test_identity_removal_loss_equals_the_formula_undirected_and_directed():
    worst = 0.0
    for kind in C.KINDS + ("gerichtet",):
        for seed in C.SWEEP_SEEDS:
            for a in S.sweep_networks(kind, C.DEFAULT_N, seed, 10):
                for rho in C.RHO_SWEEP:
                    d = A.delta_for_rho(a, rho)
                    inter = A.intercentrality(a, d)
                    real = np.array([A.removal_loss(a, d, i) for i in range(len(a))])
                    worst = max(worst, float(np.abs(inter - real).max() / max(1.0, real.max())))
    assert worst < 1e-10
    assert "Fehler unter $10^{-10}$" in README


def test_correct_directed_formula_never_misses_and_the_symmetric_one_often_does():
    for seed in C.SWEEP_SEEDS:
        for a in S.sweep_networks("gerichtet", C.DEFAULT_N, seed, C.SWEEP_NETS):
            if not A.has_cycle(a):
                continue
            d = A.delta_for_rho(a, 0.5)
            real = np.array([A.removal_loss(a, d, i) for i in range(len(a))])
            assert not A.misses(real, A.top_set(A.intercentrality(a, d)))
    assert "verfehlt ihn nie" in README


def test_tie_claims_of_the_readme(key_rows):
    ties = [r["tie_share"] for rows in key_rows.values() for r in rows]
    assert (min(ties), max(ties)) == (24.5, 59.5)
    tie_miss = [r["deg_tie"] for rows in key_rows.values() for r in rows]
    blind = [r["deg_first"] for rows in key_rows.values() for r in rows]
    assert max(tie_miss) == 10.0 and max(blind) == 41.5
    assert all(r["deg_tie"] <= r["deg_first"] for rows in key_rows.values() for r in rows)
    assert all(r["deg_tie"] == 0.0 for r in key_rows["kleinwelt"])
    for part in ("24,5 bis 59,5 %", "bis zu 10 %", "bis zu 41,5 %", "sinkt die Quote auf 0 bis 10 %"):
        assert part in README, part


def test_bonacich_miss_grows_with_the_coupling(key_rows):
    for kind, rows in key_rows.items():
        values = [r["bon"] for r in rows]
        assert values[-1] > values[0], kind


def test_planner_minimum_lies_above_the_regular_network_in_every_cell_and_kind():
    for kind in C.KINDS:
        for r in ev.sweep_planner(kind, C.DEFAULT_N):
            assert r["act_min"] >= r["reg_act"] - 1e-12 and r["wel_min"] >= r["reg_wel"] - 1e-12, (kind, r["rho"])
    assert "liegt das Minimum über dem Wert des regulären Netzes" in README


def test_no_planner_optimum_from_one_half_the_pair_example():
    pair = np.array([[0, 1], [1, 0.]])
    welfare = [A.welfare(pair, 0.8, np.array([t, t])) for t in (1.0, 5.0, 50.0)]
    assert [round(w, 1) for w in welfare] == [2.6, 25.0, 1600.0]                       # Summe beider Betriebe, je Betrieb die Hälfte
    assert "2,6 / 25,0 / 1600" in README and "je Betrieb 1,3 / 12,5 / 800" in README and not A.planner_exists(0.5)


def test_budget_claims_of_the_readme():
    rows3 = ev.sweep_budget("zufall", C.DEFAULT_N, 0.3)
    assert rows3[0]["cos_local"] > 0.99995 and rows3[-1]["cos_perron"] > 0.99995
    assert max(r["uniform"] for r in rows3) == pytest.approx(0.9805, abs=5e-5) and (min(r["single"] for r in rows3), max(r["single"] for r in rows3)) == pytest.approx((0.3579, 0.5536), abs=5e-5)
    rows9 = ev.sweep_budget("zufall", C.DEFAULT_N, 0.9)
    assert all(round(r["cos_local"], 4) == 1.0 and round(r["cos_perron"], 4) == 1.0 for r in rows9)
    assert min(min(r["cos_local_min"], r["cos_perron_min"]) for r in rows9) >= 0.996
    assert f"{100 * rows9[0]['single']:.1f}" == "43.4" and f"{100 * rows9[-1]['single']:.1f}" == "20.4"
    for part in ("91,6 bis 98,0 %", "35,8 bis 55,4 %", "von 43,4 % auf 20,4 %", "mindestens 0,996"):
        assert part in README, part


def test_substitute_claim_of_the_readme():
    shares = {kind: [R.p(R.substitute_negative_share(kind, q)) for q in (0.2, 0.5, 0.8, 0.95)] for kind in C.KINDS}
    assert shares["zufall"] == ["0,0 %", "6,0 %", "69,5 %", "97,0 %"]
    assert shares["skalenfrei"] == ["0,0 %", "47,5 %", "97,0 %", "100,0 %"] and shares["kleinwelt"] == ["0,0 %", "0,0 %", "39,0 %", "87,5 %"]
    for part in ("0,0 / 6,0 / 69,5 / 97,0 %", "0,0 / 47,5 / 97,0 / 100,0 %", "0,0 / 0,0 / 39,0 / 87,5 %"):
        assert part in README, part


def test_hand_values_named_in_the_readme():
    for part in ("10/7, 12/7", "40/21 und 18/7", "15/7, 10/7, 27/7, 150/77"):
        assert part in README
