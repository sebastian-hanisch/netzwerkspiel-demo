"""Kern der Demo (nur numpy): linear-quadratisches Netzwerkspiel, Schlüsselspieler, Förderung, Planer.

Spiel (Ballester, Calvó-Armengol, Zenou): u_i = b_i x_i - x_i^2 / 2 + delta x_i sum_j a_ij x_j, Aktion x_i >= 0.
Gleichgewicht x = (I - delta A)^-1 b = M b, eindeutig und positiv für rho = delta * lambda_1(A) < 1.
Im Gleichgewicht ist u_i = x_i^2 / 2 (Bedingung erster Ordnung), die Wohlfahrt also |x|^2 / 2.

Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b); die Komposition steht in `nws_evaluation.py`."""

import numpy as np

import nws_constants as C


# --- Spektrum und Gleichgewicht ---------------------------------------------------------------------------------------------------------

def has_cycle(a: np.ndarray) -> bool:
    """Gibt es einen gerichteten Weg von einem Knoten zu sich selbst? (Warshall-Hülle; ein ungerichteter Kante zählt als Zyklus i -> j -> i.)"""
    reach = np.asarray(a) > 0
    for k in range(len(reach)):
        reach = reach | np.outer(reach[:, k], reach[k, :])
    return bool(np.diag(reach).any()) if len(reach) else False


def spectral_radius(a: np.ndarray) -> float:
    """Größter Betrag der Eigenwerte (bei nichtnegativem A der Perron-Eigenwert). Ein Netz ohne Zyklus (z. B. ohne Kanten oder
    eine reine Lieferkette) hat den Spektralradius genau 0; numerisch wäre er dort wegen der Jordan-Blöcke unzuverlässig."""
    if len(a) == 0 or not has_cycle(a):
        return 0.0
    if np.allclose(a, a.T):
        return float(np.abs(np.linalg.eigvalsh(a)).max())
    return float(np.abs(np.linalg.eigvals(a)).max())


def delta_for_rho(a: np.ndarray, rho: float) -> float:
    """delta = rho / lambda_1. Ohne Zyklus ist lambda_1 = 0, (I - delta A) dann für jedes delta umkehrbar: es gilt delta = rho."""
    lam = spectral_radius(a)
    return float(rho) if lam == 0.0 else rho / lam


def leontief_inverse(a: np.ndarray, delta: float) -> np.ndarray:
    """M = (I - delta A)^-1; Eintrag [i, j] = Wirkung einer Einheit bei j auf i (Summe aller Wege, gedämpft mit delta je Schritt)."""
    return np.linalg.inv(np.eye(len(a)) - delta * a)


def equilibrium(a: np.ndarray, delta: float, b: np.ndarray | None = None) -> np.ndarray:
    """Nash-Gleichgewicht x = (I - delta A)^-1 b; ohne b gilt b = 1 (Bonacich-Zentralität)."""
    n = len(a)
    rhs = np.ones(n) if b is None else np.asarray(b, dtype=float)
    return np.linalg.solve(np.eye(n) - delta * a, rhs)


def best_response_iteration(a: np.ndarray, delta: float, tol: float = C.BR_TOL, max_steps: int = C.BR_MAX_STEPS):
    """Alle Betriebe antworten gleichzeitig mit ihrer besten Antwort x_i <- 1 + delta * sum_j a_ij x_j, Start bei 0.

    Gibt (Verlauf der Gesamtaktivität je Schritt, Zahl der Schritte bis zur Änderung unter tol) zurück; konvergiert genau dann, wenn rho < 1."""
    x = np.zeros(len(a))
    totals = [0.0]
    for step in range(1, max_steps + 1):
        new = 1.0 + delta * (a @ x)
        change = float(np.abs(new - x).max()) if len(x) else 0.0
        x = new
        totals.append(float(x.sum()))
        if change < tol or not np.isfinite(change) or change > 1e12:
            return totals, step
    return totals, max_steps


def residual(a: np.ndarray, delta: float, x: np.ndarray, b: np.ndarray | None = None) -> float:
    """Unabhängiger Prüfer: größte Abweichung von x_i = b_i + delta * sum_j a_ij x_j (Bedingung erster Ordnung)."""
    rhs = np.ones(len(a)) if b is None else np.asarray(b, dtype=float)
    return float(np.abs(x - (rhs + delta * (a @ x))).max()) if len(a) else 0.0


def welfare(a: np.ndarray, delta: float, x: np.ndarray, b: np.ndarray | None = None) -> float:
    """Summe der Nutzen sum_i u_i(x) mit den Grenznutzen b (ohne b: alle 1)."""
    rhs = np.ones(len(a)) if b is None else np.asarray(b, dtype=float)
    return float(np.sum(rhs * x - x ** 2 / 2 + delta * x * (a @ x)))


# --- Wichtigkeit: Entfernen --------------------------------------------------------------------------------------------------------------

def remove_node(a: np.ndarray, i: int) -> np.ndarray:
    keep = [k for k in range(len(a)) if k != i]
    return a[np.ix_(keep, keep)]


def removal_loss(a: np.ndarray, delta: float, i: int) -> float:
    """Echtes Entfernen: Rückgang der Gesamtaktivität, wenn Knoten i samt seinen Kanten wegfällt (Gleichgewicht neu gerechnet)."""
    total = equilibrium(a, delta).sum()
    rest = remove_node(a, i)
    return float(total - (equilibrium(rest, delta).sum() if len(rest) else 0.0))


def intercentrality(a: np.ndarray, delta: float) -> np.ndarray:
    """Zwischenzentralität x_i * c_i / m_ii mit c_i = Spaltensumme von M. Bei symmetrischem A ist c_i = x_i, also x_i^2 / m_ii.
    Gleich dem Rückgang der Gesamtaktivität beim Entfernen von i (Identität, im Orakeltest gegen `removal_loss`)."""
    m = leontief_inverse(a, delta)
    return m.sum(axis=1) * m.sum(axis=0) / np.diag(m)


def intercentrality_symmetric_formula(a: np.ndarray, delta: float) -> np.ndarray:
    """x_i^2 / m_ii: nur bei symmetrischem A richtig. Steht hier, um zu zeigen, wo die Formel bei gerichteten Netzen versagt."""
    m = leontief_inverse(a, delta)
    return m.sum(axis=1) ** 2 / np.diag(m)


def top_set(values: np.ndarray, tol: float = C.TIE_TOL) -> np.ndarray:
    """Indizes aller Knoten mit dem größten Wert, Gleichstände innerhalb der relativen Toleranz eingeschlossen."""
    if len(values) == 0:
        return np.array([], dtype=int)
    top = values.max()
    return np.flatnonzero(values >= top - tol * max(1.0, abs(top)))


def misses(values: np.ndarray, chosen: np.ndarray, tol: float = C.TIE_TOL) -> bool:
    """Verfehlt die Wahl den Besten? Nur dann, wenn KEIN gewählter Knoten den Bestwert erreicht (Gleichstände zählen nicht als Verfehlung)."""
    if len(values) == 0 or len(chosen) == 0:
        return False
    top = values.max()
    return bool(values[chosen].max() < top - tol * max(1.0, abs(top)))


def spread_among(values: np.ndarray, group: np.ndarray) -> float:
    """1 - min/max der Werte innerhalb einer Gruppe (Streuung ihres Werts); 0 bei einem Knoten oder lauter Nullen."""
    if len(group) < 2:
        return 0.0
    v = values[group]
    return 0.0 if v.max() <= 0 else float(1.0 - v.min() / v.max())


# --- Wichtigkeit: Fördern ----------------------------------------------------------------------------------------------------------------

def activity_gain_of_subsidy(m: np.ndarray, i: int, s: float) -> float:
    """Erhöht man den Grenznutzen b_i um s, steigt die Gesamtaktivität um s * (Spaltensumme von M an i): exakt linear in s."""
    return float(s * m[:, i].sum())


def welfare_of_subsidy(m: np.ndarray, s: np.ndarray) -> float:
    """Wohlfahrt nach der Förderung: |M (1 + s)|^2 / 2 (exakt, weil u_i = x_i^2 / 2 auch mit den neuen Grenznutzen gilt)."""
    return float(0.5 * np.sum((m @ (1.0 + np.asarray(s, dtype=float))) ** 2))


def optimal_subsidy(m: np.ndarray, budget: float) -> np.ndarray:
    """Beste Verteilung s eines Budgets |s|^2 = budget: s = (mu I - M^2)^-1 M^2 1 mit mu > lambda_max(M^2) so, dass |s|^2 = budget.

    Kleines Budget: s ~ M^2 1 (lokal). Großes Budget: s ~ Perron-Eigenvektor (global). Nur für symmetrisches A (dann ist M symmetrisch)."""
    n = len(m)
    if n == 0 or budget <= 0:
        return np.zeros(n)
    m2 = m @ m
    vals, vecs = np.linalg.eigh((m2 + m2.T) / 2)
    h = vecs.T @ np.ones(n)
    g = vals * h                                   # Komponenten von M^2 1 in der Eigenbasis (M^2 symmetrisch)
    top = vals.max()

    def norm2(mu: float) -> float:
        return float(np.sum((g / (mu - vals)) ** 2))

    lo, hi = top, top + np.sqrt(np.sum(g ** 2) / budget) + 1e-12
    for _ in range(300):
        mid = (lo + hi) / 2
        if mid <= lo or mid >= hi:
            break
        if norm2(mid) > budget:
            lo = mid
        else:
            hi = mid
    mu = hi
    return vecs @ (g / (mu - vals))


def single_node_subsidy(n: int, i: int, budget: float) -> np.ndarray:
    """Das ganze Budget auf einen Knoten: s = sqrt(budget) * e_i."""
    s = np.zeros(n)
    s[i] = np.sqrt(max(budget, 0.0))
    return s


def uniform_subsidy(n: int, budget: float) -> np.ndarray:
    """Das Budget gleich auf alle verteilt: s_i = sqrt(budget / n)."""
    return np.full(n, np.sqrt(max(budget, 0.0) / max(n, 1)))


def best_single_node(m: np.ndarray, budget: float) -> int:
    """Knoten, dessen alleinige Förderung (Gesamtbudget auf ihn) die Wohlfahrt am meisten erhöht."""
    return int(np.argmax([welfare_of_subsidy(m, single_node_subsidy(len(m), i, budget)) for i in range(len(m))]))


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return 0.0 if nu == 0 or nv == 0 else float(u @ v / (nu * nv))


def perron_vector(a: np.ndarray) -> np.ndarray:
    """Nichtnegativer Eigenvektor zum größten Eigenwert des symmetrischen A (Länge 1)."""
    vals, vecs = np.linalg.eigh((a + a.T) / 2)
    v = vecs[:, int(np.argmax(vals))]
    return -v if v.sum() < 0 else v


# --- Gleichgewicht gegen Planer ----------------------------------------------------------------------------------------------------------

def planner_exists(rho: float) -> bool:
    """Die Summe der Nutzen hat ein Maximum genau dann, wenn 2 * rho < 1 (sonst ist die Wohlfahrt nach oben unbeschränkt)."""
    return 2.0 * rho < 1.0


def planner_activity(a: np.ndarray, delta: float) -> np.ndarray:
    """Planer maximiert sum_i u_i: Bedingung erster Ordnung 1 - x_i + 2 delta sum_j a_ij x_j = 0, also x* = (I - 2 delta A)^-1 1."""
    return equilibrium(a, 2.0 * delta)


def regular_activity_ratio(rho: float) -> float:
    """Nash/Planer in der Gesamtaktivität für ein reguläres Netz: (1 - 2 rho) / (1 - rho)."""
    return (1.0 - 2.0 * rho) / (1.0 - rho)


def regular_welfare_ratio(rho: float) -> float:
    """Nash/Planer in der Wohlfahrt für ein reguläres Netz: (1 - 2 rho) / (1 - rho)^2."""
    return (1.0 - 2.0 * rho) / (1.0 - rho) ** 2


def is_regular(a: np.ndarray) -> bool:
    deg = a.sum(axis=1)
    return bool(len(deg) > 0 and np.allclose(deg, deg[0]))
