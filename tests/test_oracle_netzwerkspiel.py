"""Orakel-Tests des Kerns gegen unabhängige Rechenwege (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2).

Orakel: (1) exakte Bruchrechnung (Gauss-Jordan mit `fractions`), (2) Neumann-Reihe sum_k delta^k A^k statt Matrixinverse (anderer Rechenweg für Gleichgewicht
und Entfernen), (3) networkx (Katz-Zentralität = Gleichgewicht, Generatoren), (4) scipy (SLSQP für die Förderung, BFGS für den Planer). Alle < 10 s."""

from fractions import Fraction as F

import numpy as np
import pytest

import nws_algorithm as A
import nws_constants as C
import nws_scenario as S
from conftest import exact_solve


def _neumann_total(a, delta, terms=400):
    """Gesamtaktivität als sum_k delta^k 1' A^k 1 (Summe aller Wege); kein Aufruf von solve/inv."""
    v = np.ones(len(a))
    total = 0.0
    for _ in range(terms):
        total += v.sum()
        v = delta * (a @ v)
        if v.sum() < 1e-16:
            break
    return total


def _neumann_removal_loss(a, delta, i):
    keep = [k for k in range(len(a)) if k != i]
    return _neumann_total(a, delta) - (_neumann_total(a[np.ix_(keep, keep)], delta) if keep else 0.0)


def _graphs(kinds=C.KINDS, n=10, count=12):
    for kind in kinds:
        for seed in range(count):
            yield kind, S.make_network(kind, n, 1000 + seed).adj


def test_equilibrium_matches_exact_fractions_on_random_nets():
    for kind, a in _graphs(n=7, count=8):
        delta = F(1, 9)                                     # rho <= 1 fuer alle 7er-Netze mit lambda_1 <= 9
        if A.spectral_radius(a) * float(delta) >= 0.95:
            continue
        x = A.equilibrium(a, float(delta))
        assert x == pytest.approx([float(v) for v in exact_solve(a, delta)], rel=1e-10), kind


def test_equilibrium_matches_the_neumann_series_and_the_katz_centrality():
    nx = pytest.importorskip("networkx")
    for kind, a in _graphs(n=12, count=6):
        d = A.delta_for_rho(a, 0.6)
        x = A.equilibrium(a, d)
        assert x.sum() == pytest.approx(_neumann_total(a, d), rel=1e-9), kind
        katz = nx.katz_centrality_numpy(nx.from_numpy_array(a), alpha=d, beta=1.0, normalized=False)
        assert x == pytest.approx([katz[i] for i in range(len(a))], rel=1e-8), kind


def test_intercentrality_equals_the_real_removal_by_the_neumann_series():
    for kind, a in _graphs(n=9, count=8):
        for rho in (0.3, 0.8):
            d = A.delta_for_rho(a, rho)
            inter = A.intercentrality(a, d)
            for i in range(len(a)):
                assert inter[i] == pytest.approx(_neumann_removal_loss(a, d, i), rel=1e-6, abs=1e-9), (kind, rho, i)
            assert max(abs(inter[i] - A.removal_loss(a, d, i)) for i in range(len(a))) < 1e-10


def test_directed_formula_matches_the_real_removal_and_the_symmetric_formula_fails():
    wrong = 0
    for seed in range(30):
        a = S.make_network("gerichtet", 9, 2000 + seed).adj
        if not A.has_cycle(a):
            continue
        d = A.delta_for_rho(a, 0.6)
        inter = A.intercentrality(a, d)
        real = np.array([_neumann_removal_loss(a, d, i) for i in range(len(a))])
        assert inter == pytest.approx(real, rel=1e-6, abs=1e-9)
        wrong += not np.allclose(A.intercentrality_symmetric_formula(a, d), real, rtol=1e-6)
    assert wrong >= 10, "die symmetrische Formel muss bei gerichteten Netzen sichtbar versagen (kein toter Zweig)"


def test_optimal_subsidy_matches_slsqp_and_beats_random_directions():
    sp = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(3)
    for kind, a in _graphs(n=8, count=4):
        d = A.delta_for_rho(a, 0.5)
        m = A.leontief_inverse(a, d)
        for budget in (0.5, 5.0):
            s = A.optimal_subsidy(m, budget)
            res = sp.minimize(lambda t: -A.welfare_of_subsidy(m, t), np.full(len(a), np.sqrt(budget / len(a))), method="SLSQP",
                              constraints=[{"type": "eq", "fun": lambda t: t @ t - budget}], options={"ftol": 1e-14, "maxiter": 500})
            assert A.welfare_of_subsidy(m, s) == pytest.approx(-res.fun, rel=1e-7), (kind, budget)
            for _ in range(200):
                t = rng.normal(size=len(a))
                t = np.sqrt(budget) * t / np.linalg.norm(t)
                assert A.welfare_of_subsidy(m, t) <= A.welfare_of_subsidy(m, s) + 1e-9


def test_subsidy_direction_small_budget_is_m_squared_one_and_large_budget_is_the_perron_vector():
    for kind, a in _graphs(kinds=("zufall", "kleinwelt"), n=10, count=5):
        if not np.all(a.sum(axis=1) > 0):
            continue
        d = A.delta_for_rho(a, 0.5)
        m = A.leontief_inverse(a, d)
        assert A.cosine(A.optimal_subsidy(m, 1e-8), m @ m @ np.ones(len(a))) == pytest.approx(1.0, abs=1e-7)
        vals, vecs = np.linalg.eigh(a)
        perron = np.abs(vecs[:, np.argmax(vals)])
        if vals[-1] - vals[-2] > 1e-6:                       # nicht entartet (zusammenhängend)
            assert A.cosine(A.optimal_subsidy(m, 1e10), perron) == pytest.approx(1.0, abs=1e-6)


def test_welfare_after_subsidy_equals_the_sum_of_utilities_with_the_new_marginal_benefits():
    for kind, a in _graphs(n=9, count=3):
        d = A.delta_for_rho(a, 0.4)
        m = A.leontief_inverse(a, d)
        s = np.linspace(0.0, 0.5, len(a))
        x = A.equilibrium(a, d, 1.0 + s)
        assert A.welfare(a, d, x, 1.0 + s) == pytest.approx(A.welfare_of_subsidy(m, s), rel=1e-12)


def test_planner_activity_maximises_the_sum_of_utilities_against_bfgs():
    sp = pytest.importorskip("scipy.optimize")
    for kind, a in _graphs(n=8, count=4):
        d = A.delta_for_rho(a, 0.35)
        xp = A.planner_activity(a, d)
        res = sp.minimize(lambda t: -A.welfare(a, d, t), np.ones(len(a)), method="BFGS", options={"gtol": 1e-10})
        assert xp == pytest.approx(res.x, rel=1e-5), kind
        assert A.welfare(a, d, xp) >= A.welfare(a, d, A.equilibrium(a, d)) - 1e-12


def test_generators_against_networkx_and_counting():
    nx = pytest.importorskip("networkx")
    for seed in range(10):
        for n in (8, 20):
            for kind in C.KINDS:
                a = S.make_network(kind, n, seed).adj
                assert np.array_equal(a, a.T) and (np.diag(a) == 0).all() and set(np.unique(a)) <= {0.0, 1.0}
                g = nx.from_numpy_array(a)
                assert sorted(d for _, d in g.degree()) == sorted(int(v) for v in a.sum(axis=1))
                if kind == "skalenfrei":
                    assert g.number_of_edges() == 3 + C.BA_M * (n - 3) and nx.is_connected(g)
                if kind == "kleinwelt":
                    assert g.number_of_edges() == n * C.WS_K // 2
                assert A.spectral_radius(a) == pytest.approx(max(abs(np.linalg.eigvals(a))), rel=1e-9)


def test_generators_are_deterministic_in_the_seed():
    for kind in C.KINDS + ("gerichtet",):
        assert np.array_equal(S.make_network(kind, 15, 7).adj, S.make_network(kind, 15, 7).adj)
        assert not np.array_equal(S.make_network(kind, 15, 7).adj, S.make_network(kind, 15, 8).adj)
