"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def path3():
    """Weg mit 3 Knoten (Rand, Mitte, Rand). Mit delta = 1/4: Ränder 10/7, Mitte 12/7; Rückgang beim Entfernen 40/21, 18/7, 40/21."""
    return np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.]])


@pytest.fixture
def star5():
    """Stern mit 5 Knoten (Knoten 0 in der Mitte). lambda_1 = 2. Mit delta = 0,2: Mitte 15/7, Ränder 10/7."""
    a = np.zeros((5, 5))
    a[0, 1:] = 1.0
    a[1:, 0] = 1.0
    return a


def exact_solve(a, delta: Fraction, rhs=None):
    """Gauss-Jordan in exakten Brüchen: (I - delta A) x = rhs. Orakel ohne numpy."""
    n = len(a)
    rows = [[(Fraction(1) if i == j else Fraction(0)) - delta * Fraction(int(a[i][j])) for j in range(n)] + [Fraction(1) if rhs is None else Fraction(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if rows[r][col] != 0)
        rows[col], rows[piv] = rows[piv], rows[col]
        p = rows[col][col]
        rows[col] = [v / p for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [v - f * w for v, w in zip(rows[r], rows[col])]
    return [rows[i][n] for i in range(n)]
