# Netzwerkspiel: wen fördern, wer fehlt? – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-netzwerkspiel-demo.streamlit.app/)** -->

Erstes Stück der Reihe **Spiele auf Netzen** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (geplante Folge: öffentliche Güter, Zahlungsketten, Netzbildung). Anders als die Fall-Demos zeigt sie **ein** Verfahren an einem wachsenden Beispiel: das **linear-quadratische Netzwerkspiel** nach Ballester, Calvó-Armengol und Zenou. Vehikel: ein synthetisches Netz von Betrieben (Subunternehmer, Spediteure), die einen Aufwand (etwa für Termintreue) wählen und davon profitieren, wenn ihre Nachbarn mehr tun. Es gibt keine Daten echter Betriebe.

## Warum dieses Problem

In den bisherigen Spiel- und Marktstücken des Portfolios spielt es keine Rolle, **wer mit wem verbunden ist**. Hier schon: Aus einer linearen Gleichung folgt das Gleichgewicht, und mit derselben Gleichung lassen sich drei Fragen beantworten, die man gern verwechselt. **Wen darf man nicht verlieren** (Schlüsselspieler), **wen fördert man** (der beste Förderknoten) und **wie viel verschenkt das Gleichgewicht** gegenüber einem Planer, der die Wirkung auf alle Nachbarn mitrechnet?

## Befunde und Korrekturen gegenüber dem Plan

- **Der geplante Hook „der Grad verfehlt den Schlüsselspieler in 26 % der Netze“ trägt nicht.** Die Vormessung nahm bei Gleichstand im Höchstgrad blind den ersten Knoten. Zählt man gleichstandsfest (verfehlt nur, wenn **kein** Knoten mit Höchstgrad der Schlüsselspieler ist), sinkt die Quote auf 0 bis 10 % (Tabelle 1). Was vom Grad bleibt: In 24,5 bis 59,5 % der Netze teilen sich mehrere Knoten den Höchstgrad, und deren Wert beim Entfernen streut im Median um einige Prozent.
- **Der Hook dieses Stücks ist der Vergleich mit dem Planer** (Tabelle 2) und die Trennung von Fördern und Entfernen.
- **Der Regler ρ = 0,8 der Vormessung lag im Bereich ohne Optimum:** ein Planer existiert erst für ρ < 0,5. Der Planer-Vergleich ist deshalb auf ρ < 0,5 begrenzt; das Gleichgewicht selbst gilt bis ρ < 1.

## Modell

Aktion $x_i \ge 0$, Nutzen $u_i = b_i x_i - x_i^2/2 + \delta\, x_i \sum_j a_{ij} x_j$ (Grenznutzen $b_i = 1$, Netz $A$, Diagonale 0). Gleichgewicht $x = (I - \delta A)^{-1} b$; Kopplung $\rho = \delta\,\lambda_1(A)$, Gleichgewicht für $\rho < 1$. Im Gleichgewicht ist $u_i = x_i^2/2$. Alle Formeln stehen im 📐-Expander der App. Das Netz gibt es in drei Arten (Zufall mit p = 0,25, skalenfrei mit m = 2, Kleinwelt mit k = 4 und β = 0,2) und gerichtet für das Produktionsnetz.

## Methodik

Vier Experimente in der App, alle mit festen Seeds (`SWEEP_SEEDS`, je 40 Netze) und mit Bändern über die Seeds:

1. **Wer ist wichtig?** Schlüsselspieler (echtes Entfernen und Formel $x_i c_i / m_{ii}$), bester Förderknoten (Bonacich), Grad mit und ohne Gleichstand.
2. **Gleichgewicht gegen Planer** für ρ < 0,5, Vergleich mit der Formel für reguläre Netze.
3. **Förderung mit Budget:** Welche Verteilung eines Budgets $|s|^2$ erhöht die Wohlfahrt am meisten? Die Wohlfahrt nach der Förderung ist exakt $|M(\mathbf 1 + s)|^2/2$; die beste Verteilung ist $s = (\mu I - M^2)^{-1} M^2 \mathbf 1$ (eigene Herleitung, Einordnung: Galeotti, Golub, Goyal 2020).
4. **Produktionsnetz:** dieselbe Gleichung gerichtet (Leontief-Inverse): Abhängigkeit vom Netz (Zeilensumme) gegen Wirkung auf das Netz (Spaltensumme).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für **n = 14 Betriebe**, über 5 feste Seeds × 40 Netze je Zelle (Netz 2 und 3 über die Zufallsnetze, Netz 4 gerichtete Zufallsnetze) und sind in `tests/test_claims.py` nachgerechnet; die Tabellen werden dort Zeile für Zeile gegen diese Datei geprüft (`tools/readme_rows.py` erzeugt sie).

**Standardeinstellung** (Zufallsnetz, ρ = 0,3, Seed 35): Das Gleichgewicht erreicht nach 25 Schritten der Best-Response-Iteration die Lösung des Gleichungssystems (Abweichung unter $10^{-12}$). Schlüsselspieler ist Knoten 12 (Rückgang der Gesamtaktivität beim Ausfall 2,70); er hat auch den höchsten Grad. Das Gleichgewicht erreicht 59,0 % der Aktivität und 82,4 % der Wohlfahrt des Planers.

**Identität.** Die Zwischenzentralität $x_i c_i / m_{ii}$ ist gleich dem tatsächlichen Rückgang der Gesamtaktivität beim Entfernen (Fehler unter $10^{-10}$; gemessen höchstens $3\cdot 10^{-12}$), ungerichtet wie gerichtet. Bei gerichteten Netzen versagt die für ungerichtete Netze richtige Formel $x_i^2/m_{ii}$ (Tabelle 4).

**Tabelle 1: Verfehlt der Schlüsselspieler?** Anteil der Netze in %, Mittel über die Seeds. *Bonacich*: der größte Wert im Gleichgewicht (auch der beste Förderknoten) ist nicht der Schlüsselspieler. *Grad blind*: der erste Knoten mit Höchstgrad. *Grad gleichstandsfest*: kein Knoten mit Höchstgrad ist der Schlüsselspieler. *Gleichstand*: Anteil der Netze mit mehreren Knoten im Höchstgrad. *Streuung*: Median von 1 − min/max des Werts beim Entfernen unter den Gleichgradigen.

| Netzart | ρ | Bonacich | Grad blind | Grad gleichstandsfest | Gleichstand | Streuung |
|---|---|---|---|---|---|---|
| Zufallsnetz | 0,20 | 0,5 % | 23,5 % | 0,0 % | 38,5 % | 1,1 % |
| Zufallsnetz | 0,50 | 1,5 % | 24,5 % | 1,0 % | 38,5 % | 5,4 % |
| Zufallsnetz | 0,80 | 4,5 % | 29,0 % | 5,5 % | 38,5 % | 8,9 % |
| Zufallsnetz | 0,95 | 9,0 % | 32,5 % | 10,0 % | 38,5 % | 5,1 % |
| Skalenfreies Netz (Hubs) | 0,20 | 0,5 % | 9,5 % | 0,0 % | 24,5 % | 1,0 % |
| Skalenfreies Netz (Hubs) | 0,50 | 1,0 % | 9,5 % | 0,0 % | 24,5 % | 4,1 % |
| Skalenfreies Netz (Hubs) | 0,80 | 1,5 % | 11,5 % | 2,5 % | 24,5 % | 5,6 % |
| Skalenfreies Netz (Hubs) | 0,95 | 1,5 % | 12,5 % | 3,5 % | 24,5 % | 2,9 % |
| Kleinwelt-Netz | 0,20 | 5,5 % | 40,5 % | 0,0 % | 59,5 % | 0,9 % |
| Kleinwelt-Netz | 0,50 | 5,5 % | 40,5 % | 0,0 % | 59,5 % | 4,8 % |
| Kleinwelt-Netz | 0,80 | 8,0 % | 41,5 % | 0,0 % | 59,5 % | 9,9 % |
| Kleinwelt-Netz | 0,95 | 12,0 % | 41,5 % | 0,0 % | 59,5 % | 7,8 % |

Die Verfehlung steigt mit der Kopplung weitgehend, aber nicht durchgehend (im Kleinwelt-Netz bleibt sie gleichstandsfest bei 0,0 %); vermutlich dominiert bei ρ → 1 der Eigenvektor statt der Summe (nicht gemessen). Im Kleinwelt-Netz ist „gleichstandsfest 0,0 %“ nur die großzügige Lesart: In 59,5 % der Netze teilen sich mehrere Knoten den Höchstgrad, und der Grad sagt nicht, welcher von ihnen der wichtige ist.

**Tabelle 2: Gleichgewicht gegen Planer** (Zufallsnetz, ρ < 0,5). Verhältnis Nash/Planer in der Gesamtaktivität (Median und Bereich über alle 200 Netze) und in der Wohlfahrt; daneben die Werte eines regulären Netzes, $(1-2\rho)/(1-\rho)$ und $(1-2\rho)/(1-\rho)^2$.

| ρ | Aktivität, Median | Aktivität, Bereich | Aktivität, reguläres Netz | Wohlfahrt, Median | Wohlfahrt, reguläres Netz |
|---|---|---|---|---|---|
| 0,10 | 90,4 % | 89,4 % bis 92,0 % | 88,9 % | 98,9 % | 98,8 % |
| 0,20 | 77,7 % | 75,8 % bis 80,9 % | 75,0 % | 94,5 % | 93,7 % |
| 0,30 | 60,5 % | 58,0 % bis 64,9 % | 57,1 % | 83,2 % | 81,6 % |
| 0,40 | 36,2 % | 34,0 % bis 42,0 % | 33,3 % | 57,7 % | 55,6 % |
| 0,45 | 20,1 % | 18,6 % bis 25,0 % | 18,2 % | 34,8 % | 33,1 % |
| 0,49 | 4,4 % | 4,0 % bis 6,0 % | 3,9 % | 8,2 % | 7,7 % |

In allen Zellen und allen drei Netzarten liegt das Minimum über dem Wert des regulären Netzes (Messbefund, kein Satz). Ab ρ ≥ 0,5 gibt es kein Optimum (Beispiel: ein Paar mit δ = 0,8 und gleicher Aktion t bei beiden hat für t = 1, 5, 50 die Wohlfahrt 2,6 / 25,0 / 1600, also je Betrieb 1,3 / 12,5 / 800; sie wächst mit t ohne Grenze).

**Tabelle 3: Förderung mit Budget** (Zufallsnetz, ρ = 0,3). Median über die Netze: Kosinus der besten Verteilung zur Richtung $M^2\mathbf 1$ (lokal) und zum Perron-Eigenvektor von $A$ (global); Wohlfahrtsgewinn von „alles auf den besten Einzelknoten“ und „gleich verteilt“ im Verhältnis zum optimalen Gewinn.

| Budget | Kosinus zu M²·1 | Kosinus zu Perron | Einzelknoten | gleich verteilt |
|---|---|---|---|---|
| 0,01 | 1,0000 | 0,9674 | 35,8 % | 98,0 % |
| 0,10 | 1,0000 | 0,9688 | 36,4 % | 97,9 % |
| 1,00 | 0,9996 | 0,9731 | 38,1 % | 97,6 % |
| 10,00 | 0,9975 | 0,9822 | 42,0 % | 96,7 % |
| 100,00 | 0,9904 | 0,9930 | 47,6 % | 94,9 % |
| 10000,00 | 0,9714 | 0,9998 | 54,3 % | 92,1 % |
| 1000000,00 | 0,9673 | 1,0000 | 55,4 % | 91,6 % |

Bei kleinem Budget gilt $s \propto M^2\mathbf 1$ (Kosinus 1,0000), bei großem zeigt $s$ in Richtung des Perron-Eigenvektors: die Förderung wandert von lokalen Nachbarschaften zur globalen Struktur. **Das ist ein Effekt schwacher bis mittlerer Kopplung:** bei ρ = 0,9 sind beide Richtungen bei jedem Budget gleich (Kosinus 1,0000 im Median, Minimum über alle Netze mindestens 0,996), weil $M^2\mathbf 1$ dann schon fast der Perron-Eigenvektor ist. Und weil die Kosten quadratisch sind, ist bei diesem Kostenmaß (eine Setzung) **Verteilen billiger als Konzentrieren**: „gleich verteilt“ erreicht bei ρ = 0,3 im Median 91,6 bis 98,0 % des optimalen Gewinns, „alles auf einen Knoten“ im Median 35,8 bis 55,4 %. Bei ρ = 0,9 fällt der Anteil der Einzelknoten-Förderung von 43,4 % auf 20,4 %.

**Tabelle 4: Produktionsnetz (gerichtet).** *Wirkung ≠ Abhängigkeit*: der Lieferant mit der größten Wirkung auf das Netz (Spaltensumme) ist nicht der Betrieb, der am stärksten vom Netz abhängt (Zeilensumme). *Falsche Formel*: die symmetrische Formel $x_i^2/m_{ii}$ verfehlt den Schlüsselspieler; die Formel mit der Spaltensumme verfehlt ihn nie.

| n | ρ | Wirkung ≠ Abhängigkeit | falsche Formel verfehlt |
|---|---|---|---|
| 14 | 0,20 | 95,0 % | 66,5 % |
| 14 | 0,50 | 95,0 % | 73,5 % |
| 14 | 0,80 | 94,5 % | 85,5 % |
| 14 | 0,95 | 94,0 % | 96,5 % |
| 40 | 0,20 | 99,5 % | 70,0 % |
| 40 | 0,50 | 99,0 % | 72,5 % |
| 40 | 0,80 | 98,5 % | 77,5 % |
| 40 | 0,95 | 98,0 % | 89,5 % |

## Ehrliche Grenzen

- **Nur Komplemente.** Bei Substituten (Nachbarn senken den Grenznutzen) gilt die Bedingung am kleinsten Eigenwert (Bramoullé, Kranton, D'Amours 2014), und die lineare Lösung wird oft negativ, sodass Randlösungen nötig sind: Anteil der Zufallsnetze mit mindestens einer negativen Aktion bei |δ·λ_min| = 0,2 / 0,5 / 0,8 / 0,95 sind 0,0 / 6,0 / 69,5 / 97,0 % (skalenfrei 0,0 / 47,5 / 97,0 / 100,0 %, Kleinwelt 0,0 / 0,0 / 39,0 / 87,5 %); das gehört in Stück 4.
- **Keine Obergrenze der Aktion:** Deshalb hat der Planer ab ρ ≥ 0,5 kein Optimum. Mit Obergrenze wäre er wohldefiniert, die Formeln dieses Stücks gälten dann nicht.
- **Alle Betriebe gleich, Nutzen linear-quadratisch, Netz bekannt und fest.** Andere Nutzenformen ändern die Rangfolge; wer sich neu verbindet, ändert das Spiel (Stück 5).
- **Synthetische Netze mit festen Parametern.** Die Quoten gelten für diese Netzarten bei n = 14 (Gerichtetes auch n = 40) und diesen ρ, nicht für echte Betriebe. Die Höhe der Quoten hängt am Generator.
- **Messbefunde, keine Sätze:** das Minimum des Verhältnisses Nash/Planer liegt über dem regulären Netz; die Richtung der besten Förderung ist eine Eigenherleitung, die zur Aussage von Galeotti, Golub und Goyal (2020) passt, aber nicht gegen deren Beweise geprüft ist. Alle Literaturangaben beruhen auf Titel und Abstract, nicht auf Volltexten.
- **Der Grad ist kein schlechter Hinweis,** nur ein unvollständiger: gleichstandsfest verfehlt er bis zu 10 % der Netze, blind genommen bis zu 41,5 %; welche der beiden Zahlen „die“ Quote ist, hängt davon ab, wie man mit Gleichständen umgeht.

## Verifikation

- **Kern:** Gleichgewicht, Entfernen, Förderung und Planer gegen Handrechnung (Weg mit 3 Knoten: 10/7, 12/7; Rückgang 40/21 und 18/7; Stern mit 5 Knoten: 15/7, 10/7, 27/7, 150/77) und exakte Bruchrechnung.
- **Orakel (anderer Rechenweg):** Gauss-Jordan mit Brüchen; Neumann-Reihe $\sum_k \delta^k A^k$ statt Matrixinverse für Gleichgewicht und Entfernen (ungerichtet und gerichtet); networkx-Katz-Zentralität; SLSQP und 200 Zufallsrichtungen für die Förderung; BFGS für den Planer; networkx für die Generatoren (Kantenzahlen, Grade).
- **Eigenschaftstests:** Umbenennen der Knoten, Linearität in den Grenznutzen, Monotonie in der Kopplung und in den Kanten, isolierte Knoten, Transponieren, Nash ≤ Planer, Förderung linear im Zuschuss und monoton im Budget, keine einfache Regel schlägt die optimale Verteilung.
- **Randfälle:** n = 1, n = 2, leeres Netz, nicht umkehrbare Fälle (Lieferkette ohne Zyklus), Gleichstände, Grenzen inklusive (ρ = 0,5).
- **Verdikte** als reine Funktionen an handgesetzten Werten (`tests/test_verdicts.py`); **Presets, Layout, AppTest-Rauchtest** (jeder Button, jeder Regler an Minimum und Maximum), **Footer**, **Laufzeit-Importe**.
- **Behauptungen:** `tests/test_claims.py` rechnet jede Zahl dieser Datei nach.
- **Umfang:** 91 Tests, Laufzeit in der letzten Messung 2 Minuten 49 Sekunden bei ausgelastetem Rechner, abhängig von der Last (AppTest und Orakel mit scipy/networkx); `tools/readme_rows.py` ist kein Test, sondern erzeugt die Tabellen, die `test_claims.py` prüft.
- **Nicht gelaufen:** Mutationstests (seit 2026-10-28 nicht mehr Teil des Ablaufs); die Aussagenprüfung durch unabhängige Prüfer steht noch aus.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Ergebnis, Kernfrage, vier Experimente, Grenzen, Formeln |
| `nws_algorithm.py` | Kern: Gleichgewicht, Best-Response, Zwischenzentralität, Förderung mit Budget, Planer |
| `nws_constants.py` | Regler-Grenzen, Netzparameter, Sweep-Seeds, Presets |
| `nws_evaluation.py` | Analyse, Sweeps über feste Netze, Verdikte (reine Funktionen) |
| `nws_layout.py` | Fester Kopf (Stylesheet) |
| `nws_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button, Auswahlregler |
| `nws_scenario.py` | Netzgeneratoren (Zufall, skalenfrei, Kleinwelt, gerichtet), Kreis-Layout |
| `nws_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tools/readme_rows.py` | erzeugt die README-Tabellen über dieselben Funktionen wie die App |
| `requirements-dev.txt` | Laufzeit plus pytest, scipy und networkx (nur für Gegenproben) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Mini-Instanzen, Orakel, Eigenschaften, Randfälle, Claims, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

- **Substitute und Randlösungen** (Stück 4: öffentliche Güter), **Netzbildung** (Stück 5), **Zahlungsketten** (Stück 6).
- **Preise statt Zuschuss** (Candogan, Bimpikis, Ozdaglar 2012: Preisabschlag proportional zur Bonacich-Zentralität): ein möglicher eigener Baustein.
- **Schätzen von Nachbarschaftswirkungen aus Daten** (Reflection-Problem), Spiele mit unvollständiger Information, Dynamik und Lernen in Netzspielen.
- **PDF-Export** der Ergebnisse.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die CI läuft mit Python 3.12; für die Streamlit Community Cloud ist die Python-Version im Dashboard einzustellen (3.12 empfohlen).

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
