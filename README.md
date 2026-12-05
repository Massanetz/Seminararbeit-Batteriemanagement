# Seminararbeit Batteriesicherheit & Management – Teilaufgabe I(c)

Ermittlung charakteristischer Kenngrößen (SoC, SoH) aus den Messdaten der Ladevorgänge eines
Renault Zoe und deren Bewertung (HfSW-Seminar, WS 2026/27, Prof. Dr. R. Wörner).

## Inhalt

| Pfad | Inhalt |
|------|--------|
| `src/charging_analysis/` | Auswerteprogramm (Python) |
| `tests/` | Unit-, Integrations- und End-to-End-Tests mit synthetischen Daten |
| `report/` | Schriftliche Ausarbeitung (LaTeX); `figures/` und `tables/` werden erzeugt |
| `results/` | Ergebnistabellen als CSV (Semikolon, Dezimalkomma) |
| `presentation/` | Abschlusspräsentation (folgt) |

Die Rohdaten liegen **nicht** im Repository. Das Programm liest sie standardmäßig aus dem
übergeordneten Seminarordner (`..`), der folgende Ordner enthalten muss:

```
ChargingMode/   Zoe_244E_ladesequenz_*.csv      (Ladevorgänge)
DrivingCycle/   Zoe_244E_timeseries_cycle_*.csv (Fahrten)
Messdaten/      LG78_Z01_Checkup_4.txt          (Zell-Check-up, OCV-Referenz)
```

Ein anderer Ort wird mit `--data-root <Pfad>` angegeben.

## Benutzung (PowerShell)

```powershell
.\tasks.ps1 setup     # .venv anlegen, gepinnte Abhängigkeiten installieren
.\tasks.ps1 analyze   # Trennungsprüfung, Ladevorgang 011, Vergleich aller Ladevorgänge -> Abbildungen, Tabellen, CSV
.\tasks.ps1 report    # report/main.pdf bauen (MiKTeX/latexmk)
.\tasks.ps1 check     # Lint, Typprüfung, Tests, End-to-End-Tests, Schwachstellen-Scan
```

Einzelne Befehle:

```powershell
.venv\Scripts\python -m charging_analysis separation     # Prüfung ChargingMode vs. DrivingCycle
.venv\Scripts\python -m charging_analysis session 000    # einen Ladevorgang auswerten
.venv\Scripts\python -m charging_analysis --nominal-capacity 156 session 011
.venv\Scripts\python -m charging_analysis comparison --reference-session 011  # alle Ladevorgänge vergleichen
```

Jeder Lauf schreibt genau ein JSON-Ereignis (Befehl, Ergebnis, Dauer, Fehler) nach stderr.

## Aufbau des Programms

`cli` (liest Argumente, verdrahtet die Komponenten) → `analysis_service` (Ablauf) →
`measurement_repository` (liest Rohdaten) / `result_repository` (schreibt Ergebnisse).
Die Berechnungen sind reine Funktionen in `metrics` (ein Ladevorgang), `session_comparison`
(Vergleich aller Ladevorgänge: Kennlinienmethode, Trends, Arrhenius), `separation` und `reference_cell`;
`figures` und `tables` erzeugen Abbildungen und LaTeX-Tabellen.

## Annahmen und offene Punkte

- Bezugskapazität für den SoH: 156 Ah (96s2p, LG E78). Die Messdaten (~144 Ah je 100 % SoC)
  passen nicht zur in den Seminarunterlagen genannten 41-kWh-Batterie (126 Ah). Mit dem Betreuer
  abzustimmen.
- Python 3.10 erhält keine Sicherheitsupdates mehr. Die bekannten Schwachstellen in Pillow und
  filelock sind erst in Versionen für Python ≥ 3.11 behoben und stehen in `audit-ignore.txt`.
  Ziel: Umstieg auf Python ≥ 3.12, danach `audit-ignore.txt` löschen.
