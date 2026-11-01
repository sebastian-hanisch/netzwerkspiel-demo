"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import nws_constants as C
from nws_scenario import circle_layout


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_network(adj, x, inter, key_set):
    """Das Netz auf einem Kreis: Knotengröße = Gleichgewichtsaktion, Farbe = Zwischenzentralität, roter Rand = Schlüsselspieler."""
    n = len(adj)
    pos = circle_layout(n)
    ex, ey = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] > 0:
                ex += [pos[i, 0], pos[j, 0], None]
                ey += [pos[i, 1], pos[j, 1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=C.COLOR_EDGE, width=1), hoverinfo="skip", showlegend=False))
    scale = 36.0 / max(float(x.max()), 1e-9) if n else 1.0
    is_key = np.isin(np.arange(n), key_set)
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=[str(i + 1) for i in range(n)], textposition="middle center",
        marker=dict(size=[max(12.0, float(v) * scale) for v in x], color=list(inter), colorscale="Teal", showscale=True,
                    colorbar=dict(title=dict(text="Wert beim Entfernen", side="top"), orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top", len=0.6, nticks=4, thickness=10),
                    line=dict(color=[C.COLOR_KEY if k else "rgba(0,0,0,0.25)" for k in is_key], width=[3 if k else 1 for k in is_key])),
        customdata=np.column_stack([x, inter]), showlegend=False,
        hovertemplate="Knoten %{text}<br>Aktion %{customdata[0]:.3f}<br>Rückgang beim Entfernen %{customdata[1]:.3f}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[-1.2, 1.2])
    fig.update_yaxes(visible=False, range=[-1.15, 1.15], scaleanchor="x", scaleratio=1)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=70), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_ranking(real_loss, degree, key_set):
    """Rückgang der Gesamtaktivität beim echten Entfernen jedes Knotens (Balken, absteigend); darüber der Grad als Punkte (rechte Achse)."""
    order = np.argsort(-real_loss, kind="stable")
    labels = [f"{int(i) + 1}" for i in order]
    key = set(int(i) for i in key_set)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[float(real_loss[i]) for i in order], name="Rückgang beim Entfernen",
                         marker_color=[C.COLOR_KEY if int(i) in key else C.COLOR_NODE for i in order],
                         hovertemplate="Knoten %{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=labels, y=[float(degree[i]) for i in order], mode="markers", name="Grad (rechte Achse)", yaxis="y2",
                             marker=dict(color=C.COLOR_LINE2, size=8, symbol="diamond"), hovertemplate="Knoten %{x}: Grad %{y:.0f}<extra></extra>"))
    fig.update_xaxes(title_text="Knoten (nach Wert beim Entfernen geordnet)", type="category")
    fig.update_yaxes(title_text="Rückgang der Gesamtaktivität")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Grad", showgrid=False, fixedrange=True, rangemode="tozero", dtick=1, tickformat="d"))
    return _base(fig)


def build_best_response(totals, target):
    """Gesamtaktivität der gleichzeitigen besten Antworten je Schritt; gestrichelt das Gleichgewicht (höchstens die ersten 40 Schritte)."""
    shown = totals[:41]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(len(shown))), y=shown, mode="lines+markers", line=dict(color=C.COLOR_LINE, width=2), name="Best-Response-Iteration"))
    fig.add_hline(y=target, line=dict(color=C.COLOR_KEY, dash="dash"), annotation_text="Gleichgewicht (Gleichungslöser)", annotation_position="bottom right")
    fig.update_xaxes(title_text="Schritt")
    fig.update_yaxes(title_text="Gesamtaktivität")
    return _base(fig, 280)


def _band(fig, xs, low, high, color):
    fig.add_trace(go.Scatter(x=list(xs) + list(xs)[::-1], y=list(high) + list(low)[::-1], mode="lines", fill="toself", fillcolor=color, line=dict(width=0),
                             hoverinfo="skip", showlegend=False))


def build_key_sweep(rows):
    """Anteil der Netze, in denen Grad (blind / gleichstandsfest) und Bonacich den Schlüsselspieler verfehlen, über die Kopplung ρ."""
    xs = [r["rho"] for r in rows]
    fig = go.Figure()
    _band(fig, xs, [r["deg_first_low"] for r in rows], [r["deg_first_high"] for r in rows], "rgba(224,138,44,0.15)")
    fig.add_trace(go.Scatter(x=xs, y=[r["deg_first"] for r in rows], mode="lines+markers", name="Grad, blind der erste Höchstgrad", line=dict(color=C.COLOR_LINE2, dash="dot")))
    fig.add_trace(go.Scatter(x=xs, y=[r["deg_tie"] for r in rows], mode="lines+markers", name="Grad, gleichstandsfest", line=dict(color=C.COLOR_LINE2, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["bon"] for r in rows], mode="lines+markers", name="Bonacich (bester Förderknoten)", line=dict(color=C.COLOR_LINE, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["tie_share"] for r in rows], mode="lines+markers", name="Netze mit Gleichstand im Höchstgrad", line=dict(color="rgba(120,120,120,0.8)", dash="dash")))
    fig.update_xaxes(title_text="Kopplung ρ", tickvals=xs)
    fig.update_yaxes(title_text="Anteil der Netze (%)", rangemode="tozero")
    return _base(fig)


def build_planner_sweep(rows):
    """Verhältnis Nash/Planer (Aktivität und Wohlfahrt) über ρ: Median mit Band (Minimum bis Maximum), gestrichelt das reguläre Netz."""
    xs = [r["rho"] for r in rows]
    fig = go.Figure()
    _band(fig, xs, [r["act_min"] for r in rows], [r["act_max"] for r in rows], "rgba(76,120,168,0.18)")
    fig.add_trace(go.Scatter(x=xs, y=[r["act_med"] for r in rows], mode="lines+markers", name="Aktivität, Median", line=dict(color=C.COLOR_LINE, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["reg_act"] for r in rows], mode="lines", name="Aktivität, reguläres Netz (Formel)", line=dict(color=C.COLOR_LINE, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=[r["wel_med"] for r in rows], mode="lines+markers", name="Wohlfahrt, Median", line=dict(color=C.COLOR_LINE2, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["reg_wel"] for r in rows], mode="lines", name="Wohlfahrt, reguläres Netz (Formel)", line=dict(color=C.COLOR_LINE2, dash="dash")))
    fig.update_xaxes(title_text="Kopplung ρ (Optimum für das Ganze nur bis ρ < 0,5)", tickvals=xs)
    fig.update_yaxes(title_text="Gleichgewicht / Planer", range=[0, 1.02])
    return _base(fig)


def build_subsidy(s_opt, s_single, s_uniform, single_node):
    """Beste Verteilung des Budgets auf die Knoten (Balken), dazu „alles auf den besten Einzelknoten“ und „gleich verteilt“."""
    labels = [str(i + 1) for i in range(len(s_opt))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[float(v) for v in s_opt], name="optimale Verteilung", marker_color=C.COLOR_NODE, hovertemplate="Knoten %{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[str(single_node + 1)], y=[float(s_single[single_node])], mode="markers", name="alles auf den besten Einzelknoten",
                             marker=dict(color=C.COLOR_KEY, size=11, symbol="diamond")))
    fig.add_trace(go.Scatter(x=labels, y=[float(v) for v in s_uniform], mode="lines", name="gleich verteilt", line=dict(color=C.COLOR_LINE2, dash="dash")))
    fig.update_xaxes(title_text="Knoten", type="category")
    fig.update_yaxes(title_text="Förderung s (Erhöhung des Grenznutzens)", rangemode="tozero")
    return _base(fig)


def build_budget_sweep(rows):
    """Richtung der besten Verteilung (Kosinus zu M²·1 und zum Perron-Eigenvektor) über das Budget; Median über die festen Netze."""
    xs = [r["budget"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["cos_local"] for r in rows], mode="lines+markers", name="Kosinus zu M²·1 (lokal)", line=dict(color=C.COLOR_LINE, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["cos_perron"] for r in rows], mode="lines+markers", name="Kosinus zum Perron-Eigenvektor (global)", line=dict(color=C.COLOR_LINE2, width=3)))
    fig.update_xaxes(title_text="Budget |s|²", type="log")
    fig.update_yaxes(title_text="Kosinus (1 = gleiche Richtung)", range=[0.8, 1.005])
    return _base(fig)


def build_budget_share(rows):
    """Wohlfahrtsgewinn von „alles auf einen Knoten“ und „gleich verteilt“ im Verhältnis zum optimalen Gewinn (Median)."""
    xs = [r["budget"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["single"] for r in rows], mode="lines+markers", name="alles auf den besten Einzelknoten", line=dict(color=C.COLOR_KEY, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=[r["uniform"] for r in rows], mode="lines+markers", name="gleich verteilt", line=dict(color=C.COLOR_LINE2, width=3)))
    fig.update_xaxes(title_text="Budget |s|²", type="log")
    fig.update_yaxes(title_text="Anteil am optimalen Gewinn", range=[0, 1.02])
    return _base(fig)


def build_directed(dependence, influence, loss):
    """Gerichtetes Produktionsnetz: Abhängigkeit vom Netz (Zeilensumme) gegen Wirkung auf das Netz (Spaltensumme); Größe = Ausfallverlust."""
    n = len(dependence)
    size = 8 + 28 * np.asarray(loss) / max(float(np.max(loss)), 1e-9)
    fig = go.Figure(go.Scatter(
        x=list(dependence), y=list(influence), mode="markers+text", text=[str(i + 1) for i in range(n)], textposition="top center",
        marker=dict(size=list(size), color=list(loss), colorscale="Teal", showscale=True, colorbar=dict(title=dict(text="Ausfallverlust", side="top"), nticks=4, thickness=10)),
        hovertemplate="Betrieb %{text}<br>Abhängigkeit %{x:.3f}<br>Wirkung %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Abhängigkeit vom Netz (Zeilensumme von M)")
    fig.update_yaxes(title_text="Wirkung auf das Netz (Spaltensumme von M)")
    return _base(fig, 420)
