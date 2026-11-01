"""Eigenschaftstests (ORACLE-PLAYBOOK §5): Aussagen, die für jedes Netz gelten müssen, unabhängig von einem Vergleichswert.

Sie finden Definitionsfehler, die ein zweiter Rechenweg mitschreiben würde: Umbenennen der Knoten, Linearität, Monotonie in der Kopplung und in den Kanten,
Isolierte, Transponieren (gerichtet), Budget und Förderverfahren."""

import numpy as np
import pytest

import nws_algorithm as A
import nws_constants as C
import nws_scenario as S


def _nets(n=11, count=6, kinds=C.KINDS):
    for kind in kinds:
        for seed in range(count):
            yield kind, S.make_network(kind, n, 500 + seed).adj


def test_relabelling_the_nodes_permutes_every_result():
    rng = np.random.default_rng(1)
    for kind, a in _nets():
        perm = rng.permutation(len(a))
        b = a[np.ix_(perm, perm)]
        d = A.delta_for_rho(a, 0.6)
        assert A.delta_for_rho(b, 0.6) == pytest.approx(d, rel=1e-12)
        assert A.equilibrium(b, d) == pytest.approx(A.equilibrium(a, d)[perm], rel=1e-10)
        assert A.intercentrality(b, d) == pytest.approx(A.intercentrality(a, d)[perm], rel=1e-9)


def test_rho_to_zero_gives_the_isolated_optimum():
    for kind, a in _nets(count=3):
        assert A.equilibrium(a, A.delta_for_rho(a, 1e-9)) == pytest.approx(np.ones(len(a)), abs=1e-7)


def test_activity_rises_with_the_coupling_and_with_every_added_edge():
    for kind, a in _nets():
        lo, hi = A.delta_for_rho(a, 0.3), A.delta_for_rho(a, 0.6)
        assert (A.equilibrium(a, hi) >= A.equilibrium(a, lo) - 1e-12).all()
        i, j = next(((i, j) for i in range(len(a)) for j in range(i + 1, len(a)) if a[i, j] == 0), (None, None))
        if i is None:
            continue
        b = a.copy()
        b[i, j] = b[j, i] = 1.0
        d = 0.6 / max(A.spectral_radius(a), A.spectral_radius(b))            # gleiches delta, beide Netze mit rho < 1
        assert (A.equilibrium(b, d) >= A.equilibrium(a, d) - 1e-12).all()


def test_the_equilibrium_is_linear_in_the_marginal_benefits():
    rng = np.random.default_rng(2)
    for kind, a in _nets(count=3):
        d = A.delta_for_rho(a, 0.5)
        b1, b2 = rng.uniform(0.5, 2.0, len(a)), rng.uniform(0.5, 2.0, len(a))
        assert A.equilibrium(a, d, b1 + 3.0 * b2) == pytest.approx(A.equilibrium(a, d, b1) + 3.0 * A.equilibrium(a, d, b2), rel=1e-10)


def test_utility_at_the_equilibrium_is_half_the_squared_action_for_every_node():
    for kind, a in _nets(count=3):
        d = A.delta_for_rho(a, 0.7)
        x = A.equilibrium(a, d)
        u = x - x ** 2 / 2 + d * x * (a @ x)
        assert u == pytest.approx(x ** 2 / 2, rel=1e-12)


def test_equilibrium_never_exceeds_the_planner_below_one_half():
    for kind, a in _nets():
        for rho in (0.1, 0.3, 0.49):
            d = A.delta_for_rho(a, rho)
            assert (A.planner_activity(a, d) >= A.equilibrium(a, d) - 1e-12).all()
            assert A.welfare(a, d, A.planner_activity(a, d)) >= A.welfare(a, d, A.equilibrium(a, d)) - 1e-12


def test_ratio_to_the_planner_falls_with_the_coupling():
    for kind, a in _nets(count=3):
        ratios = [A.equilibrium(a, A.delta_for_rho(a, r)).sum() / A.planner_activity(a, A.delta_for_rho(a, r)).sum() for r in (0.1, 0.2, 0.3, 0.4, 0.49)]
        assert all(x > y for x, y in zip(ratios, ratios[1:]))


def test_an_isolated_node_changes_nothing_for_the_others():
    for kind, a in _nets(count=3):
        n = len(a)
        big = np.zeros((n + 1, n + 1))
        big[:n, :n] = a
        d = A.delta_for_rho(a, 0.5)
        assert A.equilibrium(big, d)[:n] == pytest.approx(A.equilibrium(a, d), rel=1e-12)
        assert A.equilibrium(big, d)[n] == pytest.approx(1.0)
        assert A.removal_loss(big, d, n) == pytest.approx(1.0)                       # nur seine eigene Aktion geht verloren


def test_transposing_the_network_swaps_dependence_and_influence():
    for seed in range(8):
        a = S.make_network("gerichtet", 10, seed).adj
        if not A.has_cycle(a):
            continue
        d = A.delta_for_rho(a, 0.5)
        m, mt = A.leontief_inverse(a, d), A.leontief_inverse(a.T, d)
        assert mt == pytest.approx(m.T, rel=1e-10, abs=1e-12)
        assert mt.sum(axis=1) == pytest.approx(m.sum(axis=0), rel=1e-10)


def test_removal_loss_of_a_key_player_is_at_least_his_own_action():
    """Fällt ein Betrieb aus, geht mindestens seine eigene Aktion verloren (die der anderen sinkt nur: Komplemente)."""
    for kind, a in _nets(count=4):
        d = A.delta_for_rho(a, 0.6)
        x = A.equilibrium(a, d)
        loss = A.intercentrality(a, d)
        assert (loss >= x - 1e-9).all()


def test_subsidy_gain_is_linear_and_budget_monotone():
    for kind, a in _nets(count=3):
        d = A.delta_for_rho(a, 0.5)
        m = A.leontief_inverse(a, d)
        x = A.equilibrium(a, d)
        for i in (0, len(a) - 1):
            b = np.ones(len(a))
            b[i] += 0.25
            assert A.equilibrium(a, d, b).sum() - x.sum() == pytest.approx(A.activity_gain_of_subsidy(m, i, 0.25), rel=1e-9)
        base = A.welfare_of_subsidy(m, np.zeros(len(a)))
        gains = [A.welfare_of_subsidy(m, A.optimal_subsidy(m, b)) - base for b in (0.1, 0.5, 2.0, 10.0)]
        assert all(g1 < g2 for g1, g2 in zip(gains, gains[1:]))


def test_no_simple_rule_beats_the_optimal_subsidy():
    for kind, a in _nets(count=4):
        d = A.delta_for_rho(a, 0.5)
        m = A.leontief_inverse(a, d)
        for budget in (0.2, 3.0, 40.0):
            best = A.welfare_of_subsidy(m, A.optimal_subsidy(m, budget))
            assert best >= A.welfare_of_subsidy(m, A.uniform_subsidy(len(a), budget)) - 1e-9
            assert best >= A.welfare_of_subsidy(m, A.single_node_subsidy(len(a), A.best_single_node(m, budget), budget)) - 1e-9
