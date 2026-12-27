"""Netzwerkspiel: wen fördern, wer fehlt? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Erstes Stück der Reihe „Spiele auf Netzen“: Betriebe in einem Netz profitieren davon, wenn ihre Nachbarn mehr tun (strategische Komplemente).
Linear-quadratisches Spiel nach Ballester, Calvó-Armengol und Zenou: Gleichgewicht, Schlüsselspieler, Förderung mit Budget, Vergleich mit dem Planer.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import nws_algorithm as A
import nws_constants as C
from nws_evaluation import (
    Settings,
    analyse,
    analyse_directed,
    sweep_budget,
    sweep_directed,
    sweep_key_player,
    sweep_planner,
    verdict_key_player,
    verdict_planner,
    verdict_sweep_budget,
    verdict_sweep_directed,
    verdict_sweep_key_player,
    verdict_sweep_planner,
)
from nws_layout import dunkles_design, kopf_css
from nws_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from nws_visualization import (
    build_best_response,
    build_budget_share,
    build_budget_sweep,
    build_directed,
    build_key_sweep,
    build_network,
    build_planner_sweep,
    build_ranking,
    build_subsidy,
)

st.set_page_config(page_title="Netzwerkspiel – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return analyse(settings)


@st.cache_data(show_spinner=False)
def _directed(settings):
    return analyse_directed(settings)


@st.cache_data(show_spinner=False)
def _sweep_key(kind, n):
    return sweep_key_player(kind, n)


@st.cache_data(show_spinner=False)
def _sweep_planner(kind, n):
    return sweep_planner(kind, n)


@st.cache_data(show_spinner=False)
def _sweep_budget(kind, n, rho):
    return sweep_budget(kind, n, rho)


@st.cache_data(show_spinner=False)
def _sweep_directed(n):
    return sweep_directed(n)


def _de(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in nws_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🕸️ Netzwerkspiel: wen fördern, wer fehlt?")
st.markdown(
    """
Betriebe in einem Netz profitieren davon, wenn ihre **Nachbarn mehr tun** (strategische Komplemente): Jeder wählt seinen Aufwand, das **Gleichgewicht** ergibt sich aus einer linearen Gleichung. Daraus folgen drei Fragen:
**Wen fördert man** (Fördern und Entfernen sind verschiedene Fragen; meist führen sie auf denselben Betrieb, in 0,5 bis 12 % der Netze nicht), **wen darf man nicht verlieren** (Schlüsselspieler) und **wie viel verschenkt das Gleichgewicht**
gegenüber einem Planer, der die Wirkung auf alle Nachbarn mitrechnet? Erstes Stück der Reihe **Spiele auf Netzen**; die Netze sind synthetisch, es gibt keine Daten echter Betriebe.

Weiter unten: vier Abschnitte **🔬 Experiment**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert ein Netzwerkspiel", expanded=True):
    st.markdown(
        """
1. **Das Spiel.** Jeder Betrieb *i* wählt einen Aufwand $x_i \\ge 0$ (etwa für Termintreue). Sein Nutzen wächst mit dem Aufwand der Nachbarn: $u_i = x_i - x_i^2/2 + \\delta\\, x_i \\sum_j a_{ij} x_j$.
2. **Das Gleichgewicht.** Setzt jeder seine beste Antwort ein, gilt $x = (I - \\delta A)^{-1}\\mathbf 1$ (die **Bonacich-Zentralität**). Es existiert und ist eindeutig, solange die **Kopplung** $\\rho = \\delta\\,\\lambda_1(A) < 1$ ist.
3. **Zwei Eingriffe.** *Entfernen* (ein Betrieb fällt aus) und *Fördern* (sein Grenznutzen steigt) haben verschiedene Antworten: Der Rückgang beim Entfernen ist $x_i^2 / m_{ii}$, die Wirkung einer kleinen Förderung ist $x_i$.
4. **Der Planer.** Wer die Wirkung auf alle Nachbarn mitrechnet, wählt $x^* = (I - 2\\delta A)^{-1}\\mathbf 1$; das gibt es nur für $\\rho < 1/2$. Die Lücke zum Gleichgewicht ist die **Unterversorgung**.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Netz**")
    kind = st.radio("Netzart", C.KINDS, key="kind_radio", format_func=lambda k: C.KIND_LABEL[k], help="Wie die Verbindungen zwischen den Betrieben entstehen.")
    n = st.slider("Betriebe n", *bounds("n_slider"), key="n_slider", help="Wie viele Betriebe im Netz sind.")
    seed = st.number_input("Zufalls-Seed des Netzes", *bounds("seed_input"), key="seed_input", step=1)
    st.markdown("**Spiel**")
    rho = st.slider("Kopplung ρ = δ·λ₁", *bounds("rho_slider"), key="rho_slider", step=C.RHO_STEP,
                    help="Wie stark Nachbarn den Nutzen beeinflussen. Gleichgewicht für ρ < 1, Optimum für das Ganze nur für ρ < 0,5.")
    budget = st.slider("Förderbudget |s|²", *bounds("budget_slider"), key="budget_slider", step=C.BUDGET_STEP,
                       help="Wie viel Förderung insgesamt verteilt werden kann (Summe der Quadrate der Erhöhungen des Grenznutzens).")
    st.button("🎲 Neues Netz generieren", width="stretch", on_click=randomize_seed)

sync_query_params({"kind_radio": kind, "n_slider": int(n), "rho_slider": round(float(rho), 2), "budget_slider": round(float(budget), 2), "seed_input": int(seed)})

settings = Settings(kind, int(n), round(float(rho), 2), round(float(budget), 2), int(seed))
a = _analysis(settings)
adj = a.net.adj
nid = int(a.key_set[0]) + 1

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gesamtaktivität im Gleichgewicht", _de(a.nash_total), delta=f"{_de(a.nash_total / settings.n)} je Betrieb", delta_color="off")
m2.metric("Schlüsselspieler", f"Knoten {nid}" + (f" (+{len(a.key_set) - 1} weitere)" if len(a.key_set) > 1 else ""),
          delta=f"Ausfall kostet {_de(float(a.real_loss[a.key_set[0]]))}", delta_color="off")
if a.activity_ratio is not None:
    m3.metric("Planer-Verhältnis (Aktivität)", f"{_de(100 * a.activity_ratio, 1)} %", delta="Referenz: Planer = 100 %", delta_color="off")
else:
    m3.metric("Planer-Verhältnis", "kein Optimum", delta="ρ ≥ 0,5", delta_color="off")
m4.metric("Best-Response-Schritte", f"{a.br_steps}", delta=f"Abweichung {a.residual:.1e}", delta_color="off")
st.plotly_chart(build_network(adj, a.x, a.inter, a.key_set), width="stretch", key="main_chart")
st.caption("Knotengröße: Aktion im Gleichgewicht. Farbe: Rückgang der Gesamtaktivität beim Entfernen (Zwischenzentralität). Roter Rand: Schlüsselspieler. Die Anordnung auf dem Kreis folgt nur der Nummerierung.")

with st.expander("Wie das Gleichgewicht entsteht (Best-Response-Iteration)"):
    totals, _steps = A.best_response_iteration(adj, a.delta)
    st.plotly_chart(build_best_response(totals, a.nash_total), width="stretch", key="br_chart")
    st.caption(f"Alle Betriebe antworten gleichzeitig mit ihrer besten Antwort, Start bei null. Nach {a.br_steps} Schritten ändert sich nichts mehr (unter 10⁻¹²); "
               f"der Gleichungslöser liefert dasselbe Gleichgewicht (Abweichung von der Gleichgewichtsbedingung {a.residual:.1e}). Für ρ ≥ 1 würde die Iteration auseinanderlaufen.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viel verschenkt das Gleichgewicht?")
kind_v, text_v = verdict_planner(settings.rho, a.activity_ratio, a.welfare_ratio)
getattr(st, kind_v)(text_v)

st.markdown("---")

# --- Experiment 1: wer ist wichtig -----------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wer ist wichtig – Entfernen, Fördern oder der Grad?")
st.caption(f"Balken: Rückgang der Gesamtaktivität, wenn der Knoten tatsächlich wegfällt (Gleichgewicht neu gerechnet); Rauten: Grad. Die Formel der Zwischenzentralität weicht davon höchstens um "
           f"{float(np.abs(a.inter - a.real_loss).max()):.1e} ab.")
st.plotly_chart(build_ranking(a.real_loss, a.degree, a.key_set), width="stretch", key="ranking_chart")
kind_k, text_k = verdict_key_player(a)
getattr(st, kind_k)(text_k)
bon_node = ", ".join(str(int(i) + 1) for i in a.bonacich_set)
st.markdown(f"**Bester Förderknoten** (größte Gesamtwirkung einer kleinen Förderung = größte Aktion im Gleichgewicht): Knoten {bon_node}. "
            + ("Er ist auch der Schlüsselspieler." if not A.misses(a.inter, a.bonacich_set) else "Er ist **nicht** der Schlüsselspieler: Fördern und Entfernen sind verschiedene Fragen."))
st.caption(f"Über {len(C.SWEEP_SEEDS)} feste Seeds mit je {C.SWEEP_NETS} Netzen der gewählten Art (n = {settings.n}) und vier Kopplungen:")
rows_k = _sweep_key(settings.kind, settings.n)
st.plotly_chart(build_key_sweep(rows_k), width="stretch", key="key_sweep_chart")
kind_s, text_s = verdict_sweep_key_player(rows_k)
getattr(st, kind_s)(text_s)

st.markdown("---")

# --- Experiment 2: Gleichgewicht gegen Planer -----------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Gleichgewicht gegen Planer")
st.caption("Der Planer maximiert die Summe der Nutzen und rechnet die Wirkung jeder Aktion auf alle Nachbarn mit ein. Das geht nur für ρ < 0,5; darüber wächst die Wohlfahrt ohne Grenze.")
rows_p = _sweep_planner(settings.kind, settings.n)
st.plotly_chart(build_planner_sweep(rows_p), width="stretch", key="planner_sweep_chart")
kind_p, text_p = verdict_sweep_planner(rows_p)
getattr(st, kind_p)(text_p)

st.markdown("---")

# --- Experiment 3: Förderung mit Budget --------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Förderung mit Budget – wen, wenn das Budget wächst?")
m = a.m
s_opt = A.optimal_subsidy(m, settings.budget)
single = A.best_single_node(m, settings.budget)
s_single = A.single_node_subsidy(settings.n, single, settings.budget)
s_uniform = A.uniform_subsidy(settings.n, settings.budget)
base = A.welfare_of_subsidy(m, np.zeros(settings.n))
g_opt = A.welfare_of_subsidy(m, s_opt) - base
g_single = A.welfare_of_subsidy(m, s_single) - base
g_uniform = A.welfare_of_subsidy(m, s_uniform) - base
b1, b2, b3 = st.columns(3)
b1.metric("Wohlfahrtsgewinn, optimale Verteilung", _de(g_opt), delta="Referenz", delta_color="off")
b2.metric("alles auf Knoten " + str(single + 1), _de(g_single), delta=f"{_de(100 * g_single / g_opt, 1)} % des Optimums", delta_color="off")
b3.metric("gleich auf alle verteilt", _de(g_uniform), delta=f"{_de(100 * g_uniform / g_opt, 1)} % des Optimums", delta_color="off")
st.plotly_chart(build_subsidy(s_opt, s_single, s_uniform, single), width="stretch", key="subsidy_chart")
st.caption("Kosten der Förderung sind das Quadrat der Erhöhungen (|s|² = Budget): Verteilen ist billiger als Konzentrieren. Die Wohlfahrt nach der Förderung ist exakt |M(1 + s)|²/2.")
rows_b = _sweep_budget(settings.kind, settings.n, settings.rho)
st.caption(f"Wie hängt die beste Verteilung vom Budget ab? Median über {len(C.SWEEP_SEEDS) * C.SWEEP_NETS} Netze der gewählten Art bei ρ = {_de(settings.rho)}; oben die Richtung, unten der Anteil am optimalen Gewinn.")
st.plotly_chart(build_budget_sweep(rows_b), width="stretch", key="budget_sweep_chart")
st.plotly_chart(build_budget_share(rows_b), width="stretch", key="budget_share_chart")
kind_b, text_b = verdict_sweep_budget(rows_b)
getattr(st, kind_b)(text_b)

st.markdown("---")

# --- Experiment 4: Produktionsnetz --------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Produktionsnetz – dieselbe Gleichung, gerichtet")
st.caption("Im Liefernetz ist die Beziehung nicht gegenseitig: Betrieb *i* nimmt von *j*. Dieselbe Matrix (I − δA)⁻¹ ist dann die Leontief-Inverse; Zeilen- und Spaltensumme unterscheiden sich.")
d = _directed(settings)
st.plotly_chart(build_directed(d.dependence, d.influence, d.loss), width="stretch", key="directed_chart")
d_key = int(d.key_set[0]) + 1
d_inf = int(d.influence_set[0]) + 1
st.markdown(f"Größter Ausfallverlust: **Betrieb {d_key}** ({_de(float(d.real_loss[d.key_set[0]]))}); größte Wirkung auf das Netz: **Betrieb {d_inf}**. "
            f"Die richtige Formel $x_i c_i / m_{{ii}}$ weicht vom echten Ausfall höchstens um {float(np.abs(d.loss - d.real_loss).max()):.1e} ab; "
            f"die symmetrische Formel $x_i^2/m_{{ii}}$ nennt " + ("denselben Betrieb." if not A.misses(d.loss, d.sym_key_set) else f"**Betrieb {int(d.sym_key_set[0]) + 1}**: falsch."))
rows_d = _sweep_directed(settings.n)
kind_d, text_d = verdict_sweep_directed(rows_d)
getattr(st, kind_d)(text_d)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Nur Komplemente** (Nachbarn erhöhen den Grenznutzen) | Bei Substituten (Nachbarn senken ihn) gilt die Bedingung am **kleinsten** Eigenwert, und die lineare Lösung wird oft negativ (Aktion ≥ 0 verletzt): dort braucht man Randlösungen. | Stück 2 (öffentliche Güter, Ersatzgut) |
| **Keine Obergrenze der Aktion** | Ab ρ ≥ 0,5 hat der Planer kein Optimum; das Gleichgewicht existiert bis ρ < 1. Mit Obergrenze wäre auch der Planer wohldefiniert. | – |
| **Nutzen linear-quadratisch, alle gleich** | Andere Nutzenformen und verschieden starke Betriebe ändern die Rangfolge; die Formeln gelten nur für dieses Spiel. | – |
| **Bekanntes Netz, vollständige Information** | Wer das Netz nicht kennt, spielt ein Spiel mit unvollständiger Information. | – |
| **Verbindungen fest** | Wer sich neu verbindet, ändert das Spiel: Das Netz entsteht hier nicht. | Stück 4 (Netzbildung) |
| **Synthetische Netze, keine Daten** | Die Quoten gelten für diese Netzarten bei n und ρ der Regler, nicht für echte Betriebe. Nachbarschaftswirkungen aus Daten zu schätzen ist ein eigenes Problem (Reflection-Problem). | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Spiel.** Spieler $i=1,\dots,n$ wählen $x_i \ge 0$; Nutzen $u_i(x) = b_i x_i - \tfrac12 x_i^2 + \delta\, x_i \sum_j a_{ij} x_j$ mit Netz $A$ (0/1, Diagonale 0) und Grenznutzen $b_i$ (Standard $b = \mathbf 1$).

**Gleichgewicht.** Bedingung erster Ordnung $x_i = b_i + \delta \sum_j a_{ij} x_j$, also $x = M b$ mit $M = (I - \delta A)^{-1} = \sum_{k\ge 0} \delta^k A^k$. Für $\rho = \delta\lambda_1(A) < 1$ existiert $M$ und ist nichtnegativ;
die Best-Response-Iteration $x \leftarrow b + \delta A x$ konvergiert genau dann. Im Gleichgewicht ist $u_i = x_i^2/2$, die Wohlfahrt $W = \tfrac12 |x|^2$ (auch mit gefördertem $b$).

**Entfernen.** Fällt Knoten $i$ aus, sinkt die Gesamtaktivität um $x_i c_i / m_{ii}$ mit $c_i = \sum_j m_{ji}$ (Schur-Ergänzung); für symmetrisches $A$ ist $c_i = x_i$, also $x_i^2/m_{ii}$ (Ballester, Calvó-Armengol, Zenou 2006: „Zwischenzentralität“).

**Fördern.** Erhöht man $b_i$ um $s$, steigt die Gesamtaktivität um $s\, c_i$: der beste Förderknoten für die Aktivität ist der mit der größten Bonacich-Zentralität.

**Förderung mit Budget.** Maximiere $\tfrac12 |M(\mathbf 1 + s)|^2$ unter $|s|^2 = B$. Lagrange: $s = (\mu I - M^2)^{-1} M^2 \mathbf 1$ mit $\mu > \lambda_{\max}(M^2)$ so, dass $|s|^2 = B$.
Für kleines $B$ gilt $s \propto M^2\mathbf 1$, für großes $B$ zeigt $s$ in Richtung des Perron-Eigenvektors (eigene Herleitung; Einordnung: Galeotti, Golub, Goyal 2020).

**Planer.** Maximiere $\sum_i u_i$: $1 - x_i + 2\delta \sum_j a_{ij} x_j = 0$, also $x^* = (I - 2\delta A)^{-1}\mathbf 1$, nur für $2\rho < 1$. Für ein reguläres Netz ist das Verhältnis Nash/Planer
$(1-2\rho)/(1-\rho)$ in der Aktivität und $(1-2\rho)/(1-\rho)^2$ in der Wohlfahrt.

**Literatur** (nur Titel und Abstract geprüft, keine Volltexte). Ballester, Calvó-Armengol, Zenou: *Who's Who in Networks. Wanted: The Key Player.* Econometrica 74(5), 2006, S. 1403–1417.
Galeotti, Golub, Goyal: *Targeting Interventions in Networks.* Econometrica 88(6), 2020, S. 2445–2471.
Bramoullé, Kranton, D'Amours: *Strategic Interaction and Networks.* American Economic Review 104(3), 2014, S. 898–930.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Spiele auf Netzen: vom Netzspiel zur Netzbildung](https://sebastianhanisch.net/konzepte-spiele-auf-netzen.html)."
)
