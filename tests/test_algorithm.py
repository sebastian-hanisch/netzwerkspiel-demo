"""Kern gegen Handrechnung, exakte Brüche und Randfälle (DEMO-PLAYBOOK §1b und §12)."""

from fractions import Fraction as F

import numpy as np
import pytest

import nws_algorithm as A
from conftest import exact_solve


def test_equilibrium_of_the_path_is_the_hand_result(path3):
    x = A.equilibrium(path3, 0.25)
    assert x == pytest.approx([10 / 7, 12 / 7, 10 / 7], rel=1e-12)
    assert exact_solve(path3, F(1, 4)) == [F(10, 7), F(12, 7), F(10, 7)]


def test_removal_loss_and_intercentrality_of_the_path_are_the_hand_result(path3):
    expected = [40 / 21, 18 / 7, 40 / 21]
    assert [A.removal_loss(path3, 0.25, i) for i in range(3)] == pytest.approx(expected, rel=1e-12)
    assert A.intercentrality(path3, 0.25) == pytest.approx(expected, rel=1e-12)


def test_star_hand_values(star5):
    d = 0.2
    assert A.spectral_radius(star5) == pytest.approx(2.0, rel=1e-12)
    x = A.equilibrium(star5, d)
    assert x == pytest.approx([15 / 7] + [10 / 7] * 4, rel=1e-12)
    assert A.removal_loss(star5, d, 0) == pytest.approx(27 / 7, rel=1e-12)          # Rest: 4 Einzelne mit je 1
    assert A.removal_loss(star5, d, 1) == pytest.approx(150 / 77, rel=1e-12)
    assert A.top_set(A.intercentrality(star5, d)).tolist() == [0]


def test_delta_for_rho_scales_by_the_spectral_radius(star5):
    assert A.delta_for_rho(star5, 0.4) == pytest.approx(0.2, rel=1e-12)


def test_best_response_iteration_converges_to_the_equilibrium_and_diverges_at_rho_above_one(path3):
    totals, steps = A.best_response_iteration(path3, 0.25)
    assert totals[-1] == pytest.approx(A.equilibrium(path3, 0.25).sum(), abs=1e-9) and 5 < steps < 100
    totals_bad, _ = A.best_response_iteration(path3, 0.8, max_steps=60)            # rho = 0,8 * sqrt(2) = 1,13
    assert totals_bad[-1] > 1e3


def test_residual_detects_a_wrong_equilibrium(path3):
    x = A.equilibrium(path3, 0.25)
    assert A.residual(path3, 0.25, x) < 1e-14
    assert A.residual(path3, 0.25, x + np.array([0.0, 0.1, 0.0])) > 0.05


def test_welfare_at_the_equilibrium_is_half_the_squared_norm(path3):
    x = A.equilibrium(path3, 0.25)
    assert A.welfare(path3, 0.25, x) == pytest.approx(0.5 * float(x @ x), rel=1e-12)


def test_planner_of_the_path_by_hand(path3):
    """Planer: 1 - x_i + 2 d (A x)_i = 0. Mit d = 1/8 ist 2 d = 1/4, also dieselbe Gleichung wie das Gleichgewicht mit delta = 1/4."""
    xp = A.planner_activity(path3, 0.125)
    assert xp == pytest.approx([float(v) for v in exact_solve(path3, F(1, 4))], rel=1e-12)
    assert xp == pytest.approx([10 / 7, 12 / 7, 10 / 7], rel=1e-12)


def test_regular_network_ratios_match_the_closed_formulas():
    cycle = np.zeros((8, 8))
    for i in range(8):
        cycle[i, (i + 1) % 8] = cycle[(i + 1) % 8, i] = 1.0
    assert A.is_regular(cycle)
    for rho in (0.1, 0.25, 0.4):
        d = A.delta_for_rho(cycle, rho)
        x, xp = A.equilibrium(cycle, d), A.planner_activity(cycle, d)
        assert x.sum() / xp.sum() == pytest.approx(A.regular_activity_ratio(rho), rel=1e-12)
        assert A.welfare(cycle, d, x) / A.welfare(cycle, d, xp) == pytest.approx(A.regular_welfare_ratio(rho), rel=1e-12)


def test_planner_exists_boundary_is_exclusive():
    assert A.planner_exists(0.49) and not A.planner_exists(0.5) and not A.planner_exists(0.9)


def test_has_cycle():
    assert A.has_cycle(np.array([[0, 1], [1, 0.]]))
    assert not A.has_cycle(np.array([[0, 1], [0, 0.]]))            # nur ein Pfeil
    assert not A.has_cycle(np.zeros((4, 4)))
    assert A.spectral_radius(np.triu(np.ones((6, 6)), 1)) == 0.0   # Lieferkette ohne Rückweg: nilpotent


def test_single_edge_and_disconnected_nets():
    pair = np.array([[0, 1], [1, 0.]])
    assert A.equilibrium(pair, 0.5) == pytest.approx([2.0, 2.0])                    # x = 1/(1 - d)
    two_pairs = np.zeros((4, 4))
    two_pairs[0, 1] = two_pairs[1, 0] = two_pairs[2, 3] = two_pairs[3, 2] = 1.0
    d = A.delta_for_rho(two_pairs, 0.5)
    assert A.equilibrium(two_pairs, d) == pytest.approx([2.0] * 4)
    assert len(A.top_set(A.intercentrality(two_pairs, d))) == 4                     # vier Gleichstände


def test_misses_and_top_set_treat_ties_as_not_missed():
    values = np.array([1.0, 3.0, 3.0, 2.0])
    assert A.top_set(values).tolist() == [1, 2]
    assert not A.misses(values, np.array([1]))          # ein Knoten des Höchstwerts
    assert not A.misses(values, np.array([2]))
    assert not A.misses(values, np.array([0, 2]))       # eine Wahl, die den Besten enthält
    assert A.misses(values, np.array([0, 3]))
    assert A.misses(values, np.array([3]))
    assert not A.misses(np.array([]), np.array([], dtype=int))


def test_spread_among():
    assert A.spread_among(np.array([4.0, 2.0, 8.0]), np.array([0, 1])) == pytest.approx(0.5)
    assert A.spread_among(np.array([4.0, 2.0]), np.array([0])) == 0.0
    assert A.spread_among(np.array([0.0, 0.0]), np.array([0, 1])) == 0.0


def test_subsidy_helpers(path3):
    m = A.leontief_inverse(path3, 0.25)
    assert A.activity_gain_of_subsidy(m, 1, 0.1) == pytest.approx(0.1 * m[:, 1].sum())
    s = A.optimal_subsidy(m, 1.0)
    assert float(s @ s) == pytest.approx(1.0, rel=1e-9)
    assert A.single_node_subsidy(3, 1, 4.0).tolist() == [0.0, 2.0, 0.0]
    assert A.uniform_subsidy(4, 4.0).tolist() == [1.0] * 4
    assert A.best_single_node(m, 1.0) == 1                                            # die Mitte
    assert A.optimal_subsidy(m, 0.0).tolist() == [0.0, 0.0, 0.0]
