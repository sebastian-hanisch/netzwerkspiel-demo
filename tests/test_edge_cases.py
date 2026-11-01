"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12)."""

import numpy as np
import pytest

import nws_algorithm as A
import nws_evaluation as ev
import nws_scenario as S


def test_exactly_two_nodes():
    """n = 2: ein Paar. Das Gleichgewicht ist 1/(1 - delta); der Ausfall des einen lässt den anderen mit 1."""
    pair = np.array([[0, 1], [1, 0.]])
    assert A.removal_loss(pair, 0.5, 0) == pytest.approx(4.0 - 1.0)
    assert A.intercentrality(pair, 0.5) == pytest.approx([3.0, 3.0])


def test_single_node_and_empty_network():
    one = np.zeros((1, 1))
    assert A.equilibrium(one, 0.5).tolist() == [1.0]
    assert A.removal_loss(one, 0.5, 0) == pytest.approx(1.0)
    assert A.spectral_radius(np.zeros((0, 0))) == 0.0
    empty = np.zeros((5, 5))
    assert A.equilibrium(empty, A.delta_for_rho(empty, 0.7)).tolist() == [1.0] * 5


def test_net_without_edges_goes_through_the_whole_analysis():
    """Ein leeres Netz darf nicht an delta = rho / 0 scheitern."""
    empty = np.zeros((8, 8))
    assert A.delta_for_rho(empty, 0.5) == 0.5 and A.equilibrium(empty, 0.5).tolist() == [1.0] * 8
    a = ev.analyse(ev.Settings("zufall", 8, 0.5, 1.0, 1))
    assert np.isfinite(a.x).all() and a.residual < 1e-12


def test_bounds_are_inclusive():
    """rho und n gelten inklusive; die Kopplung 0,5 hat keinen Planer, 0,45 schon."""
    for rho in (0.05, 0.45, 0.5, 0.95):
        a = ev.analyse(ev.Settings("zufall", 14, rho, 1.0, 35))
        assert (a.activity_ratio is not None) == (rho < 0.5), rho
    ev.analyse(ev.Settings("kleinwelt", 8, 0.95, 50.0, 0))
    ev.analyse(ev.Settings("skalenfrei", 40, 0.95, 0.1, 999999))


def test_generators_reject_too_small_networks():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        S.scale_free_graph(2, rng)
    with pytest.raises(ValueError):
        S.small_world_graph(4, rng)
    with pytest.raises(ValueError):
        S.make_network("unbekannt", 10, 0)


def test_directed_acyclic_network_has_finite_inverse_for_any_rho():
    """Reine Lieferkette: lambda_1 = 0, die Neumann-Reihe bricht ab, delta = rho."""
    chain = np.triu(np.ones((6, 6)), 1)
    d = A.delta_for_rho(chain, 0.9)
    m = A.leontief_inverse(chain, d)
    assert np.isfinite(m).all() and m[0, 5] > 0 and m[5, 0] == 0.0


def test_ties_in_the_degree_follow_the_documented_rule():
    """Gleichstand im Höchstgrad: alle Gleichgradigen sind die Wahl; blind genommen wird der kleinste Index."""
    cycle = np.zeros((6, 6))
    for i in range(6):
        cycle[i, (i + 1) % 6] = cycle[(i + 1) % 6, i] = 1.0
    deg = cycle.sum(axis=1)
    assert A.top_set(deg).tolist() == [0, 1, 2, 3, 4, 5] and int(np.argmax(deg)) == 0


def test_worst_case_at_the_slider_maximum_finishes_and_stays_finite():
    """n = 40, rho = 0,95 für jede Netzart: Analyse und alle vier Sweeps laufen durch (kein Zeit-Assert, nur Netz gegen Hänger und Aufblähen)."""
    for kind in ("zufall", "skalenfrei", "kleinwelt"):
        a = ev.analyse(ev.Settings(kind, 40, 0.95, 50.0, 999999))
        assert np.isfinite(a.x).all() and a.residual < 1e-9 and a.br_steps < 100000
    assert len(ev.sweep_key_player("skalenfrei", 40)) == len(ev.C.RHO_SWEEP)
    assert len(ev.sweep_planner("kleinwelt", 40)) == len(ev.C.RHO_PLANNER_SWEEP)
    assert all(np.isfinite(r["cos_perron"]) for r in ev.sweep_budget("zufall", 40, 0.95))
    assert len(ev.sweep_directed(40)) == len(ev.C.RHO_SWEEP)
