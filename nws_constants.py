"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

KINDS = ("zufall", "skalenfrei", "kleinwelt")
KIND_LABEL = {"zufall": "Zufallsnetz", "skalenfrei": "Skalenfreies Netz (Hubs)", "kleinwelt": "Kleinwelt-Netz"}

# Regler. Komplexität am Maximum: Gleichgewicht, Inverse und Eigenzerlegung je O(n^3) bei n = 40 (Millisekunden);
# ein Sweep rechnet SWEEP_NETS * len(SWEEP_SEEDS) = 200 Netze je Zelle, also einige Hundert Inversen von 40 x 40.
N_MIN, N_MAX, DEFAULT_N = 8, 40, 14
RHO_MIN, RHO_MAX, DEFAULT_RHO, RHO_STEP = 0.05, 0.95, 0.3, 0.05
BUDGET_MIN, BUDGET_MAX, DEFAULT_BUDGET, BUDGET_STEP = 0.1, 50.0, 1.0, 0.1
SEED_MAX, DEFAULT_SEED = 999999, 35
DEFAULT_KIND = "zufall"

# Netzgeneratoren (feste Parameter, damit Befunde über Netze vergleichbar bleiben)
P_RANDOM = 0.25          # Kantenwahrscheinlichkeit des Zufallsnetzes
BA_M = 2                 # Kanten je neuem Knoten im skalenfreien Netz (Start: vollständiges Netz mit BA_M + 1 Knoten)
WS_K, WS_BETA = 4, 0.2   # Kleinwelt: Ringgitter mit je 2 Nachbarn je Seite, jede Kante mit Wahrscheinlichkeit 0,2 umgehängt
P_DIRECTED = 0.2         # Pfeilwahrscheinlichkeit des gerichteten Produktionsnetzes

# Sweeps: feste Instanzen, nie ein einzelner Seed (DEMO-PLAYBOOK §4)
SWEEP_SEEDS = tuple(range(100000, 100005))
SWEEP_NETS = 40
RHO_SWEEP = (0.2, 0.5, 0.8, 0.95)
RHO_PLANNER_SWEEP = (0.1, 0.2, 0.3, 0.4, 0.45, 0.49)
BUDGET_SWEEP = (0.01, 0.1, 1.0, 10.0, 100.0, 1e4, 1e6)
PLANNER_RHO_LIMIT = 0.5   # ab dieser Kopplung (2 * rho >= 1) hat die Summe der Nutzen kein Maximum
TIE_TOL = 1e-9            # relative Toleranz für Gleichstände in Rangfolgen
BR_TOL, BR_MAX_STEPS = 1e-12, 100000   # Best-Response-Iteration: Abbruch bei Änderung unter BR_TOL
SUBSIDY_PROBE = 0.1       # kleine Förderung eines Knotens für den Vergleich Fördern gegen Entfernen

COLOR_KEY = "#c0392b"
COLOR_NODE = "#2F6B65"
COLOR_EDGE = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"
COLOR_LINE2 = "#e08a2c"
COLOR_LINE3 = "#7a6aa8"

PRESETS = {
    "Standardfall (Voreinstellung)": {"kind": "zufall", "n": DEFAULT_N, "rho": DEFAULT_RHO, "budget": DEFAULT_BUDGET, "seed": DEFAULT_SEED},
    "Schwache Kopplung (ρ = 0,2)": {"kind": "zufall", "n": DEFAULT_N, "rho": 0.2, "budget": DEFAULT_BUDGET, "seed": DEFAULT_SEED},
    "Starke Kopplung (ρ = 0,9)": {"kind": "zufall", "n": DEFAULT_N, "rho": 0.9, "budget": DEFAULT_BUDGET, "seed": DEFAULT_SEED},
    "Skalenfreies Netz mit Hubs": {"kind": "skalenfrei", "n": 20, "rho": DEFAULT_RHO, "budget": DEFAULT_BUDGET, "seed": DEFAULT_SEED},
    "Kleinwelt, viele Gleichgradige": {"kind": "kleinwelt", "n": 20, "rho": 0.8, "budget": DEFAULT_BUDGET, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Standardfall (Voreinstellung)": "Zufallsnetz mit 14 Betrieben und mittlerer Kopplung (ρ = 0,3): Das Gleichgewicht lässt sich noch mit dem Optimum für das Ganze vergleichen.",
    "Schwache Kopplung (ρ = 0,2)": "Die Betriebe beeinflussen sich wenig: Das Gleichgewicht erreicht im Median 94,5 % der Wohlfahrt (77,7 % der Aktivität) des Planers, Grad und Wichtigkeit stimmen oft überein.",
    "Starke Kopplung (ρ = 0,9)": "Sehr starke Verflechtung: Das Gleichgewicht existiert noch, ein Optimum für das Ganze aber nicht mehr (Aktion ohne Obergrenze).",
    "Skalenfreies Netz mit Hubs": "Wenige Betriebe mit sehr vielen Verbindungen: Hier ist der Grad ein guter Hinweis, aber nicht immer der entscheidende.",
    "Kleinwelt, viele Gleichgradige": "Etwa die Hälfte der Betriebe hat denselben Grad; in 59,5 % der Netze teilen sich mehrere Knoten den Höchstgrad, der Grad unterscheidet sie dann nicht.",
}
