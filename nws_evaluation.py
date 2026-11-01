"""Kennzahlen, Verdikt-Logik und Sweeps (Komposition der Regeln aus `nws_algorithm.py`; Verdikte sind reine Funktionen)."""

from dataclasses import dataclass
from statistics import median

import numpy as np

import nws_algorithm as A
import nws_constants as C
from nws_scenario import Network, make_network, sweep_networks


@dataclass(frozen=True)
class Settings:
    kind: str = C.DEFAULT_KIND
    n: int = C.DEFAULT_N
    rho: float = C.DEFAULT_RHO
    budget: float = C.DEFAULT_BUDGET
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True, eq=False)
class Analysis:
    net: Network
    delta: float
    x: np.ndarray                # Gleichgewicht = Bonacich-Zentralität
    m: np.ndarray                # (I - delta A)^-1
    degree: np.ndarray
    inter: np.ndarray            # Zwischenzentralität (Formel)
    real_loss: np.ndarray        # echtes Entfernen jedes Knotens (n Neuberechnungen)
    residual: float              # Abweichung von der Bedingung erster Ordnung
    br_steps: int                # Schritte der Best-Response-Iteration bis zur Änderung unter BR_TOL
    key_set: np.ndarray          # Schlüsselspieler (Gleichstände eingeschlossen)
    degree_set: np.ndarray       # Knoten mit dem Höchstgrad
    bonacich_set: np.ndarray     # Förderknoten für die Gesamtaktivität
    nash_total: float
    planner_total: float | None  # None, wenn rho >= 1/2 (kein Optimum)
    activity_ratio: float | None
    welfare_ratio: float | None


def analyse(settings: Settings) -> Analysis:
    net = make_network(settings.kind, settings.n, settings.seed)
    a = net.adj
    delta = A.delta_for_rho(a, settings.rho)
    x = A.equilibrium(a, delta)
    m = A.leontief_inverse(a, delta)
    inter = A.intercentrality(a, delta)
    real = np.array([A.removal_loss(a, delta, i) for i in range(net.n)])
    degree = a.sum(axis=1)
    _, steps = A.best_response_iteration(a, delta)
    planner_total = activity_ratio = welfare_ratio = None
    if A.planner_exists(settings.rho):
        xp = A.planner_activity(a, delta)
        planner_total = float(xp.sum())
        activity_ratio = float(x.sum() / xp.sum())
        welfare_ratio = float(A.welfare(a, delta, x) / A.welfare(a, delta, xp))
    return Analysis(net, delta, x, m, degree, inter, real, A.residual(a, delta, x), steps, A.top_set(inter), A.top_set(degree),
                    A.top_set(x), float(x.sum()), planner_total, activity_ratio, welfare_ratio)


@dataclass(frozen=True, eq=False)
class DirectedAnalysis:
    net: Network
    delta: float
    dependence: np.ndarray       # Zeilensumme von M: wie stark hängt der Betrieb vom Netz ab (= seine Gleichgewichtsaktion)
    influence: np.ndarray        # Spaltensumme von M: wie stark wirkt der Betrieb auf das Netz
    loss: np.ndarray             # Rückgang der Gesamtaktivität beim Ausfall (Formel x_i c_i / m_ii)
    real_loss: np.ndarray        # echtes Entfernen
    key_set: np.ndarray
    influence_set: np.ndarray    # Betriebe mit der größten Wirkung auf das Netz
    sym_key_set: np.ndarray      # Schlüsselspieler nach der falschen symmetrischen Formel x_i^2 / m_ii


def analyse_directed(settings: Settings) -> DirectedAnalysis:
    net = make_network("gerichtet", settings.n, settings.seed)
    a = net.adj
    delta = A.delta_for_rho(a, settings.rho)
    m = A.leontief_inverse(a, delta)
    loss = A.intercentrality(a, delta)
    real = np.array([A.removal_loss(a, delta, i) for i in range(net.n)])
    return DirectedAnalysis(net, delta, m.sum(axis=1), m.sum(axis=0), loss, real, A.top_set(loss), A.top_set(m.sum(axis=0)),
                            A.top_set(A.intercentrality_symmetric_formula(a, delta)))


# --- Verdikte als reine Funktionen -------------------------------------------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def _num(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def verdict_planner(rho: float, activity_ratio: float | None, welfare_ratio: float | None) -> tuple[str, str]:
    """Kernfrage: Wie viel der gemeinsamen Möglichkeiten verschenkt das Gleichgewicht gegenüber dem Planer?"""
    if activity_ratio is None or welfare_ratio is None:
        return "warning", (f"Bei ρ = {_num(rho)} gibt es **kein Optimum für das Ganze**: Die Summe der Nutzen wächst mit der Aktion ohne Grenze "
                           "(Annahme: keine Obergrenze). Das Gleichgewicht existiert trotzdem, solange ρ < 1.")
    if activity_ratio >= 0.9:
        return "success", (f"Das Gleichgewicht erreicht **{_pct(100 * activity_ratio)} %** der Aktivität und **{_pct(100 * welfare_ratio)} %** der Wohlfahrt, "
                           "die ein Planer erreichen würde: Bei dieser schwachen Kopplung geht kaum etwas verloren.")
    if activity_ratio >= 0.5:
        return "info", (f"Das Gleichgewicht erreicht nur **{_pct(100 * activity_ratio)} %** der Aktivität und **{_pct(100 * welfare_ratio)} %** der Wohlfahrt "
                        "des Planers: Jeder rechnet den Nutzen für seine Nachbarn nicht mit ein.")
    return "warning", (f"Das Gleichgewicht erreicht nur **{_pct(100 * activity_ratio)} %** der Aktivität und **{_pct(100 * welfare_ratio)} %** der Wohlfahrt "
                       "des Planers: Bei starker Kopplung bleibt mehr als die Hälfte der gemeinsamen Möglichkeiten liegen.")


def verdict_key_player(a: Analysis) -> tuple[str, str]:
    """Schlüsselspieler (Entfernen) gegen Förderknoten (Bonacich) und gegen den Grad auf dem aktuellen Netz."""
    key = int(a.key_set[0])
    key_txt = f"Knoten {key + 1}" if len(a.key_set) == 1 else "die Knoten " + ", ".join(str(int(i) + 1) for i in a.key_set)
    ties = len(a.degree_set)
    if A.misses(a.inter, a.degree_set):
        return "warning", (f"Der Schlüsselspieler ist {key_txt}; kein Knoten mit dem Höchstgrad ({int(a.degree[a.degree_set[0]])} Nachbarn) ist es. "
                           "Der Grad führt hier in die Irre.")
    if ties > 1:
        return "info", (f"Der Schlüsselspieler ist {key_txt}. {ties} Knoten teilen sich den Höchstgrad ({int(a.degree[a.degree_set[0]])} Nachbarn); "
                        "der Grad allein sagt nicht, welcher der wichtige ist.")
    return "success", f"Der Schlüsselspieler ist {key_txt}, und er hat auch den höchsten Grad ({int(a.degree[a.degree_set[0]])} Nachbarn)."


# --- Sweeps über feste Netze ------------------------------------------------------------------------------------------------------------

def _band(per_seed: list[float]) -> tuple[float, float, float]:
    return float(np.mean(per_seed)), float(min(per_seed)), float(max(per_seed))


def sweep_key_player(kind: str, n: int, rhos=C.RHO_SWEEP, seeds=C.SWEEP_SEEDS, nets: int = C.SWEEP_NETS) -> list[dict]:
    """Je ρ: Anteil der Netze (in %), in denen Bonacich / Grad den Schlüsselspieler verfehlt; Mittel über die Seeds mit Band.

    `deg_first` nimmt blind den ersten Höchstgrad-Knoten (so entsteht ein scheinbar hoher Wert), `deg_tie` zählt gleichstandsfest.
    `spread` ist die Streuung des Werts unter den Gleichgradigen (Median über alle Netze mit Gleichstand im Höchstgrad)."""
    rows = []
    for rho in rhos:
        bon, dfirst, dtie, tie_share, spreads = [], [], [], [], []
        for seed in seeds:
            graphs = sweep_networks(kind, n, seed, nets)
            c_bon = c_first = c_tie = c_ties = 0
            for a in graphs:
                delta = A.delta_for_rho(a, rho)
                inter = A.intercentrality(a, delta)
                x = A.equilibrium(a, delta)
                deg = a.sum(axis=1)
                deg_set = A.top_set(deg)
                c_bon += A.misses(inter, A.top_set(x))
                c_first += A.misses(inter, np.array([int(np.argmax(deg))]))
                c_tie += A.misses(inter, deg_set)
                if len(deg_set) > 1:
                    c_ties += 1
                    spreads.append(A.spread_among(inter, deg_set))
            bon.append(100 * c_bon / nets); dfirst.append(100 * c_first / nets); dtie.append(100 * c_tie / nets); tie_share.append(100 * c_ties / nets)
        row = {"rho": rho, "spread": float(np.median(spreads)) if spreads else 0.0, "spread_p90": float(np.quantile(spreads, 0.9)) if spreads else 0.0}
        for name, vals in (("bon", bon), ("deg_first", dfirst), ("deg_tie", dtie), ("tie_share", tie_share)):
            row[name], row[name + "_low"], row[name + "_high"] = _band(vals)
        rows.append(row)
    return rows


def sweep_planner(kind: str, n: int, rhos=C.RHO_PLANNER_SWEEP, seeds=C.SWEEP_SEEDS, nets: int = C.SWEEP_NETS) -> list[dict]:
    """Je ρ < 1/2: Verhältnis Nash/Planer in Aktivität und Wohlfahrt (Median, Minimum, Maximum über alle Netze) und der Wert regulärer Netze."""
    rows = []
    for rho in rhos:
        act, wel = [], []
        for seed in seeds:
            for a in sweep_networks(kind, n, seed, nets):
                delta = A.delta_for_rho(a, rho)
                x, xp = A.equilibrium(a, delta), A.planner_activity(a, delta)
                act.append(float(x.sum() / xp.sum()))
                wel.append(float(A.welfare(a, delta, x) / A.welfare(a, delta, xp)))
        rows.append({"rho": rho, "act_med": float(np.median(act)), "act_min": min(act), "act_max": max(act),
                     "wel_med": float(np.median(wel)), "wel_min": min(wel), "wel_max": max(wel),
                     "reg_act": A.regular_activity_ratio(rho), "reg_wel": A.regular_welfare_ratio(rho)})
    return rows


def sweep_budget(kind: str, n: int, rho: float, budgets=C.BUDGET_SWEEP, seeds=C.SWEEP_SEEDS, nets: int = C.SWEEP_NETS) -> list[dict]:
    """Je Budget: Richtung der besten Verteilung (Kosinus zu M²·1 und zum Perron-Eigenvektor) und Wohlfahrtsgewinn von „alles auf einen Knoten“
    (bester Einzelknoten) und „gleich verteilt“ im Verhältnis zum optimalen Gewinn; Median über alle Netze."""
    cos_local = {b: [] for b in budgets}
    cos_perron = {b: [] for b in budgets}
    single = {b: [] for b in budgets}
    uniform = {b: [] for b in budgets}
    for seed in seeds:
        for a in sweep_networks(kind, n, seed, nets):
            delta = A.delta_for_rho(a, rho)
            m = A.leontief_inverse(a, delta)
            ones = np.ones(n)
            local, perron = m @ m @ ones, A.perron_vector(a)
            base = A.welfare_of_subsidy(m, np.zeros(n))
            for b in budgets:
                s = A.optimal_subsidy(m, b)
                gain = A.welfare_of_subsidy(m, s) - base
                cos_local[b].append(A.cosine(s, local)); cos_perron[b].append(A.cosine(s, perron))
                single[b].append((A.welfare_of_subsidy(m, A.single_node_subsidy(n, A.best_single_node(m, b), b)) - base) / gain)
                uniform[b].append((A.welfare_of_subsidy(m, A.uniform_subsidy(n, b)) - base) / gain)
    return [{"budget": b, "cos_local": float(np.median(cos_local[b])), "cos_perron": float(np.median(cos_perron[b])),
             "cos_local_min": min(cos_local[b]), "cos_perron_min": min(cos_perron[b]),
             "single": float(np.median(single[b])), "uniform": float(np.median(uniform[b]))} for b in budgets]


def sweep_directed(n: int, rhos=C.RHO_SWEEP, seeds=C.SWEEP_SEEDS, nets: int = C.SWEEP_NETS) -> list[dict]:
    """Je ρ im gerichteten Produktionsnetz: Anteil der Netze (in %), in denen (a) der Lieferant mit der größten Wirkung auf das Netz (Spaltensumme)
    nicht der Betrieb mit der größten Abhängigkeit vom Netz (Zeilensumme) ist, (b) die falsche, symmetrische Formel x²/m den Schlüsselspieler verfehlt."""
    rows = []
    for rho in rhos:
        out_in, sym_miss = [], []
        for seed in seeds:
            c_oi = c_sm = used = 0
            for a in sweep_networks("gerichtet", n, seed, nets):
                if A.spectral_radius(a) <= 1e-12:
                    continue
                used += 1
                delta = A.delta_for_rho(a, rho)
                m = A.leontief_inverse(a, delta)
                inter = A.intercentrality(a, delta)
                c_oi += set(A.top_set(m.sum(axis=0)).tolist()).isdisjoint(A.top_set(m.sum(axis=1)).tolist())
                c_sm += A.misses(inter, A.top_set(A.intercentrality_symmetric_formula(a, delta)))
            out_in.append(100 * c_oi / max(used, 1)); sym_miss.append(100 * c_sm / max(used, 1))
        row = {"rho": rho}
        for name, vals in (("out_neq_in", out_in), ("sym_miss", sym_miss)):
            row[name], row[name + "_low"], row[name + "_high"] = _band(vals)
        rows.append(row)
    return rows


# --- Verdikte der Experimente (reine Funktionen auf Sweep-Zeilen) ---------------------------------------------------------------------

def verdict_sweep_key_player(rows: list[dict]) -> tuple[str, str]:
    """Grad gegen Bonacich über die ρ-Werte: nennt die Quote bei der kleinsten und der größten Kopplung und die Gleichstandsquote."""
    lo, hi = rows[0], rows[-1]
    return "info", (f"Gleichstandsfest verfehlt der Grad den Schlüsselspieler bei ρ = {_num(lo['rho'])} in {_pct(lo['deg_tie'])} % der Netze, bei ρ = {_num(hi['rho'])} in {_pct(hi['deg_tie'])} %. "
                    f"Blind den ersten Knoten mit Höchstgrad zu nehmen, ergäbe {_pct(lo['deg_first'])} % bzw. {_pct(hi['deg_first'])} %: Das ist der Gleichstand, nicht der Grad. "
                    f"Bonacich (der beste Förderknoten) verfehlt ihn in {_pct(lo['bon'])} % bzw. {_pct(hi['bon'])} %. "
                    f"In {_pct(lo['tie_share'])} % der Netze teilen sich mehrere Knoten den Höchstgrad; deren Wert streut im Median um {_pct(100 * lo['spread'])} %.")


def verdict_sweep_planner(rows: list[dict]) -> tuple[str, str]:
    """Nash/Planer über ρ: Werte der kleinsten und größten Kopplung, Vergleich mit dem regulären Netz."""
    lo, hi = rows[0], rows[-1]
    return "info", (f"Bei ρ = {_num(lo['rho'])} erreicht das Gleichgewicht im Median {_pct(100 * lo['act_med'])} % der Aktivität des Planers, bei ρ = {_num(hi['rho'])} nur noch {_pct(100 * hi['act_med'])} %. "
                    f"Das Minimum über alle Netze liegt bei {_pct(100 * hi['act_min'])} %; ein reguläres Netz hat {_pct(100 * hi['reg_act'])} % (Formel (1 − 2ρ)/(1 − ρ)).")


def verdict_sweep_budget(rows: list[dict]) -> tuple[str, str]:
    """Förderung mit Budget: Richtung bei kleinstem und größtem Budget, Anteil von „alles auf einen“ und „gleich verteilt“ am optimalen Gewinn."""
    lo, hi = rows[0], rows[-1]
    return "info", (f"Bei Budget {_num(lo['budget'], 2)} zeigt die beste Verteilung in Richtung M²·1 (Kosinus im Median {_num(lo['cos_local'], 4)}; zum Perron-Eigenvektor {_num(lo['cos_perron'], 4)}), "
                    f"bei {_num(hi['budget'], 0)} in Richtung des Perron-Eigenvektors (Kosinus {_num(hi['cos_perron'], 4)}; zu M²·1 nur noch {_num(hi['cos_local'], 4)}). "
                    f"„Alles auf den besten Einzelknoten“ erreicht bei kleinem Budget {_pct(100 * lo['single'])} % des optimalen Gewinns, bei großem {_pct(100 * hi['single'])} %; "
                    f"„gleich verteilt“ {_pct(100 * lo['uniform'])} % bzw. {_pct(100 * hi['uniform'])} %.")


def verdict_sweep_directed(rows: list[dict]) -> tuple[str, str]:
    """Gerichtetes Netz: Wirkung auf das Netz gegen Abhängigkeit vom Netz, und die Quote der falschen symmetrischen Formel."""
    mid = rows[len(rows) // 2]
    return "info", (f"Bei ρ = {_num(mid['rho'])} ist der Lieferant mit der größten Wirkung auf das Netz in {_pct(mid['out_neq_in'])} % der gerichteten Netze nicht der Betrieb, der am stärksten vom Netz abhängt. "
                    f"Die für ungerichtete Netze richtige Formel x²/m verfehlt den Schlüsselspieler dort in {_pct(mid['sym_miss'])} % der Netze; die Formel mit Spaltensumme nie.")
