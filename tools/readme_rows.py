"""Zeilen der README-Tabellen, gerechnet über dieselben Funktionen wie in der App (nws_evaluation) und in der Rundung der App.

`tests/test_claims.py` prüft jede dieser Zeilen gegen die README; `python tools/readme_rows.py` druckt sie zum Einfügen.
Alle Zahlen sind deterministisch (feste Seeds SWEEP_SEEDS, je SWEEP_NETS Netze); die Streuung über die Seeds steht in den Bändern der Sweeps, nicht hier."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nws_constants as C  # noqa: E402
import nws_evaluation as ev  # noqa: E402

N_REF = C.DEFAULT_N   # alle README-Tabellen gelten für n = 14 (Regler-Standard), außer die zweite Zeile der gerichteten Tabelle (n = 40)


def c(v: float, d: int = 2) -> str:
    return f"{round(v, d) + 0.0:.{d}f}".replace(".", ",")


def p(v: float, d: int = 1) -> str:
    return c(v, d) + " %"


def key_rows() -> list[str]:
    rows = []
    for kind in C.KINDS:
        for r in ev.sweep_key_player(kind, N_REF):
            rows.append(f"| {C.KIND_LABEL[kind]} | {c(r['rho'])} | {p(r['bon'])} | {p(r['deg_first'])} | {p(r['deg_tie'])} | {p(r['tie_share'])} | {p(100 * r['spread'])} |")
    return rows


def planner_rows() -> list[str]:
    return [f"| {c(r['rho'])} | {p(100 * r['act_med'])} | {p(100 * r['act_min'])} bis {p(100 * r['act_max'])} | {p(100 * r['reg_act'])} | {p(100 * r['wel_med'])} | {p(100 * r['reg_wel'])} |"
            for r in ev.sweep_planner("zufall", N_REF)]


def budget_rows(rho: float = C.DEFAULT_RHO) -> list[str]:
    return [f"| {c(r['budget'], 2)} | {c(r['cos_local'], 4)} | {c(r['cos_perron'], 4)} | {p(100 * r['single'])} | {p(100 * r['uniform'])} |" for r in ev.sweep_budget("zufall", N_REF, rho)]


def directed_rows() -> list[str]:
    rows = []
    for n in (N_REF, C.N_MAX):
        for r in ev.sweep_directed(n):
            rows.append(f"| {n} | {c(r['rho'])} | {p(r['out_neq_in'])} | {p(r['sym_miss'])} |")
    return rows


def substitute_negative_share(kind: str, q: float, n: int = N_REF) -> float:
    """Anteil der Netze (in %), in denen die lineare Lösung (I - delta A)^-1 1 bei NEGATIVER Kopplung delta = -q / |lambda_min| eine negative Aktion hat
    (dann ist x >= 0 verletzt und eine Randlösung nötig). Über SWEEP_SEEDS * SWEEP_NETS Netze."""
    import numpy as np
    from nws_scenario import sweep_networks
    hits = total = 0
    for seed in C.SWEEP_SEEDS:
        for a in sweep_networks(kind, n, seed, C.SWEEP_NETS):
            lam_min = np.linalg.eigvalsh(a).min()
            x = np.linalg.solve(np.eye(len(a)) + (q / abs(lam_min)) * a, np.ones(len(a)))
            hits += bool((x < -1e-12).any())
            total += 1
    return 100.0 * hits / total


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for title, rows in (("KEY", key_rows()), ("PLANNER", planner_rows()), ("BUDGET rho=0.3", budget_rows()), ("BUDGET rho=0.9", budget_rows(0.9)), ("DIRECTED", directed_rows())):
        print(f"--- {title}")
        print("\n".join(rows))
    print("--- SUBSTITUTE (negative Aktion, %)")
    for kind in C.KINDS:
        print(kind, [p(substitute_negative_share(kind, q)) for q in (0.2, 0.5, 0.8, 0.95)])
