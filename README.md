# Urban Green Digital Twin

„Urban Green Digital Twin – Agentenbasierte Optimierung von Baumstandorten zur Reduktion urbaner Hitzebelastung“ ist ein universitäres Abschlussprojekt. Es ist eine ausschließlich synthetische, wissenschaftliche Demonstrationssimulation und keine reale stadtklimatische oder bauliche Planungssoftware.

## Aktueller Stand

Implementiert sind das technische Fundament, Simulation, Visualisierung,
deterministische Optimierung und ein kontrollierter Agentenworkflow:

- Python-3.12-/uv-Projekt und reproduzierbarer Dependency-Lock;
- typisierte, geheimnissichere Pydantic-Konfiguration;
- einheitliches Eventmodell mit Terminal- und JSONL-Senke;
- Diagnosebefehl für Python, Plattform, Dependencies, JAX, ADK und lokalen MCP-STDIO-Roundtrip;
- isolierte Unit- und Integrationstests.
- strikte Pydantic-Domänenmodelle und zentrale Material-/Baumartenkataloge;
- das ausschließlich synthetische 48×48-Szenario `Demo City Square`;
- deterministisches Wetter, Gebäude-/Baumschatten und Temperaturdynamik;
- primäres JAX-CPU-`float32`-Backend mit `jit`/`lax.scan` sowie ein separat
  implementiertes, nur explizit wählbares NumPy-Referenzbackend;
- Kennzahlen, portable Run-Artefakte mit SHA-256-Manifest und die lokale CLI
  `urban-green-simulate`.
- eine lokale Streamlit-Ein-Seiten-Anwendung mit Plotly-Karten, 25-Zeitpunkt-
  Animation, Layern, Kennzahlen, Tagesverläufen, Vergleich und Export;
- reale, validierte `simulation_engine`-Ereignisse in UI, Terminal und den
  jeweiligen Run-Artefakten;
- der Startbefehl `urban-green-ui` und portable PowerShell-/POSIX-Wrapper.
- harte räumliche und Budget-Constraints mit vollständigen Verstoßberichten;
- transparente Kandidatenvorscores und eine gewichtete Vier-Ziele-Funktion;
- Greedy-Aufbau, lokale Ein-Baum-Tausche und Layout-Hash-Cache;
- `urban-green-optimize`, checksummierte Optimierungsartefakte und portable
  Optimierungsskripte;
- zehn fachliche Werkzeuge über den lokalen STDIO-Server
  `urban-green-mcp-server`;
- ein klar gekennzeichneter Streamlit-Bereich „Deterministischer Optimierer“.
- vier getrennte Google-ADK-Rollen, ein technischer `BaseAgent`-Workflow,
  minimale MCP-Toolsets und Pydantic-validierte Ausgaben;
- `scripted_demo` ohne Gemini sowie `live_gemini` ohne stillen Fallback;
- der reproduzierbare Audit-Aha-Fall, ein separater Worker, Heartbeat,
  checksummierte Agentenartefakte und das Streamlit-Agenten-Cockpit.

Die numerische Simulation und der Referenzoptimierer bleiben vollständig
regel- und simulationsbasiert und sind keine KI-Agenten. A2A ist nicht
Bestandteil des aktuellen Systems.

## Technologien und Werkzeuge

Die folgende Übersicht nennt die direkt eingesetzten Laufzeit-, Entwicklungs-
und Protokollwerkzeuge. Transitive Python-Abhängigkeiten sind vollständig in
`uv.lock` gesperrt.

| Technologie/Werkzeug | Verwendung im Projekt |
|---|---|
| Python 3.12 | Anwendung, Agentenworkflow, Simulation, MCP-Server und Skripte |
| uv | Projekt-, Python- und Dependency-Management sowie projektlokale `.venv` |
| JAX | Primäres numerisches Backend; CPU-`float32`, `jit` und `lax.scan` |
| NumPy | Nur explizit gewähltes Referenzbackend, kein automatischer Fallback |
| Google Agent Development Kit (`google-adk`) | Lokale Agenten, Runner, Sessions, Toolsets und strukturierte Ausgaben |
| Gemini | Sprachmodell im ausdrücklich gewählten Live-Modus |
| Model Context Protocol (`mcp`) | Lokale, rollenbeschränkte Simulations- und Kartenwerkzeuge über STDIO |
| Streamlit | Lokale Weboberfläche und Agenten-Cockpit |
| Plotly | Interaktive Rasterkarten, Heatmaps, Schatten, Zeitverläufe und Vergleiche |
| Pydantic | Domänenmodelle, Toolverträge und validierte Agentenausgaben |
| pydantic-settings | Typisierte Konfiguration aus Umgebung und lokaler `.env` |
| pytest und pytest-asyncio | Unit-, Integrations-, Vertrags- und Offline-E2E-Tests |
| Ruff | Linting und Formatierung |
| Hatchling | Build-Backend für das Python-Paket |
| PowerShell und POSIX-Shell | Portable lokale Start-, Diagnose- und Demoskripte |
| Git/GitHub | Versionsverwaltung und vorgesehene Abgabe des Quellcodes |
| JSON, JSON Lines und NPZ | Szenarien, strukturierte Ereignisse und kompakte numerische Run-Artefakte |

Der implementierte Agentenverbund verwendet MCP. A2A wird nicht eingesetzt,
weil alle Agenten lokal innerhalb desselben kontrollierten ADK-Workflows
ausgeführt werden.

## Voraussetzungen

- Windows 11 x86-64 als Referenzplattform;
- [`uv`](https://docs.astral.sh/uv/) zur Verwaltung von Python 3.12, `.venv` und Dependencies;
- Netzwerkzugriff nur für die erstmalige Installation. Der Diagnosemodus führt keine Gemini-Anfrage aus.

## Installation

```powershell
uv lock
uv sync --locked
```

`uv` verwendet die in `.python-version` festgelegte Python-Version 3.12 und legt die Umgebung projektlokal unter `.venv` an.
`pyproject.toml` und `uv.lock` sind die verbindlichen Dependency-Dateien. Die
zusätzliche `requirements.txt` bildet die direkten Laufzeitabhängigkeiten für
Abgabe- und Prüfwerkzeuge ab; installiert wird weiterhin reproduzierbar mit
`uv sync --locked`.

## Konfiguration

```powershell
Copy-Item .env.example .env
```

Der Standardmodus ist `demo` und benötigt keinen API-Key. Für `APP_MODE=live`
ist `GOOGLE_API_KEY` verpflichtend. Live verwendet das über `GEMINI_MODEL`
konfigurierte Gemini-Modell; Fehler wechseln niemals automatisch zu Demo.
Alle Variablen und sicheren Grenzwerte stehen in `.env.example`.

## Agentenworkflow

Die vier versionierten Agentenanweisungen liegen als Markdown-Dateien unter
`src/urban_green_digital_twin/agents/prompts/`:

- `coordinator.md` – Workflowsteuerung und Abschlussentscheidung;
- `planner.md` – Auswahl und Revision von Baumstandorten;
- `auditor.md` – unabhängige Constraint- und Reproduzierbarkeitsprüfung;
- `climate_analyst.md` – kennzahlenbasierter Szenarienvergleich.

Die ausführbaren ADK-Adapter liegen unter `adk_apps/urban_green_live/`; die
strukturierten Agentenverträge und der gemeinsame Ablauf liegen im Paket
`urban_green_digital_twin.agents`.

Reproduzierbarer Offline-Aha-Fall:

```powershell
uv run urban-green-agents --mode demo --workflow guided --scenario-id demo-city-square --tree-count 6 --budget 30000 --output runs/agent-demo
```

Live mit lokaler `.env`:

```powershell
uv run --env-file .env urban-green-agents --mode live --workflow guided --scenario-id demo-city-square --tree-count 6 --budget 30000 --output runs/agent-live
```

Die UI startet Agentenläufe über `urban-green-agent-worker` außerhalb des
Streamlit-Threads. Im Demo-Modus steht sichtbar: „Fallback-Demomodus – keine
Live-LLM-Ausführung“. Der Live-Modus verwendet echte ADK-Agenten und bricht bei
Modell-, Schema- oder Toolfehlern kontrolliert ab, ohne in den Demo-Modus zu
wechseln.

## Technische Diagnose

Mit `.env`:

```powershell
uv run --env-file .env urban-green-doctor
```

Ohne `.env`:

```powershell
uv run urban-green-doctor --mode demo
```

Portable Wrapper:

```powershell
./scripts/doctor.ps1 --mode demo
```

```sh
./scripts/doctor.sh --mode demo
```

Der Doctor erzeugt nur einen kleinen JAX-JIT-Smoke-Test, konstruiert ein ADK-Agentobjekt ohne Ausführung und prüft einen separaten lokalen MCP-STDIO-Prozess. Er implementiert keine fachliche Simulation.

## Deterministische Simulation

Baseline mit JAX:

```powershell
uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --backend jax --seed 42 --output runs/baseline --overwrite --summary
```

Festes Beispiel-Layout mit Vergleich gegen die Baseline:

```powershell
uv run urban-green-simulate --scenario data/scenarios/demo_city_square.json --layout data/layouts/example_tree_layout.json --backend jax --seed 42 --output runs/layout --compare-to runs/baseline --overwrite --summary
```

NumPy wird nur durch `--backend numpy` aktiviert. Es gibt keinen automatischen
Backendwechsel. Der portable PowerShell-Demolauf ist:

```powershell
./scripts/simulate_demo.ps1
```

Jeder erfolgreiche Run enthält `manifest.json`, Konfigurations- und
Szenario-Snapshots, Kennzahlen, komprimierte Temperatur-/Schattenarrays und
`event_log.jsonl`. Die simulierte Größe heißt verbindlich **modellierte urbane
Oberflächentemperatur**. Sie ist keine Lufttemperatur, gefühlte Temperatur,
Wettervorhersage oder kalibrierte stadtklimatische Prognose. P95/P99, heiße
Fläche und Wegkennzahlen ergänzen bewusst das empfindliche Einzelmaximum.

Alle Modellparameter sind zentral konfiguriert und ausschließlich für das
synthetische Demonstrationsszenario vorgesehen.

## Interaktive Benutzeroberfläche

Start mit den sicheren lokalen Standardwerten aus der Umgebung:

```powershell
uv run urban-green-ui
```

Optional mit `.env`:

```powershell
uv run --env-file .env urban-green-ui
```

Portable Wrapper:

```powershell
./scripts/start_ui.ps1
```

```sh
./scripts/start_ui.sh
```

Der Launcher verwendet ausschließlich `WEB_HOST` und `WEB_PORT`, akzeptiert
nur Loopback-Adressen und wechselt bei einem belegten Port nicht automatisch.
Für automatisierte lokale Prüfungen verhindert `--headless` das Öffnen eines
Browsers.

In der Seitenleiste werden JAX oder das bewusst gewählte NumPy-Referenzbackend,
Baseline, das feste Sechs-Bäume-Beispiel oder der Vergleich sowie die
Hitzeschwelle gewählt. Die Karte bietet modellierte Oberflächentemperatur,
Materialtypen, Gebäude-/Baum-/Gesamtschatten, Wege, Pflanzflächen,
Leitungsschutz, Sperrflächen und unterscheidbare Baumpositionen. Die
Plotly-Zeitsteuerung navigiert ohne Neuberechnung durch 08:00 bis 20:00 Uhr.

Der Vergleich verwendet dieselbe Temperaturfarbskala für Baseline und Layout.
Die Differenz ist verbindlich `Layout - Baseline`; negative Werte bedeuten
Kühlung. JSON-, CSV- und selbstständige Plotly-HTML-Exporte enthalten den
Demonstrationshinweis. Bedien- und Präsentationshinweise sowie technische
Grenzen werden direkt in der Oberfläche beziehungsweise bei den
Ergebnisansichten ausgewiesen.

Bekannte Grenzen: keine reale Karte, keine Luft- oder Gefühlstemperatur und
keine reale Planungsempfehlung. Die externe Streamlit-Zeitnavigation
setzt den Startzeitpunkt; die in Plotly laufende Animation verändert nur die
bereits berechnete Karte und löst keine neue Simulation aus.

## Deterministische Baumstandortoptimierung

Der reproduzierbare Standardlauf ist:

```powershell
uv run urban-green-optimize --scenario data/scenarios/demo_city_square.json --backend jax --tree-count 6 --budget 30000 --seed 42 --output runs/optimized-demo
```

Alternativ stehen `scripts/optimize_demo.ps1` und
`scripts/optimize_demo.sh` bereit. Ein vorhandener Ausgabeordner wird nur mit
`--overwrite` ersetzt. Die vier Gewichte können über `--weight-mean`,
`--weight-p95`, `--weight-hot-area` und `--weight-paths` verändert werden und
müssen zusammen `1,0` ergeben. Baumarten, Kandidatenzahl und lokale Suchrunden
sind ebenfalls explizit konfigurierbar. JAX bleibt Standard; NumPy wird nur
durch `--backend numpy` bewusst aktiviert.

Der Optimierer prüft harte Regeln vor jeder Simulation, baut das Layout
greedy auf und testet anschließend deterministische Ein-Baum-Tausche. Die
finale Bewertung beruht auf Mitteltemperatur 12–18 Uhr, P95, heißer Fläche und
wichtigen Fußwegen. Das globale Einzelmaximum wird angezeigt, aber nicht als
alleiniges Ziel verwendet. Die Kosten `SMALL=2.500`, `MEDIUM=4.000` und
`LARGE=6.000` sind synthetische Demonstrationseinheiten und ausdrücklich keine
realen Preise.

## Lokale fachliche MCP-Werkzeuge

```powershell
uv run urban-green-mcp-server
```

Der Server kommuniziert ausschließlich über STDIO und öffnet keinen Port. Er
stellt `load_scenario`, `get_map_state`, `detect_heat_islands`,
`propose_candidate_cells`, `validate_tree_layout`, `simulate_temperature`,
`evaluate_tree_layout`, `compare_scenarios`, `optimize_tree_layout` und
`export_results` bereit. Szenarien, Layouts, Runs und Exporte werden nur über
allowlist-basierte IDs beziehungsweise sichere Dateinamen adressiert.

## Tests und Linting

```powershell
uv run pytest
uv run ruff format .
uv run ruff check .
```

Architekturgrenzen und Modellverträge werden durch die Paketstruktur,
Pydantic-Schemas sowie die automatisierten Unit-, Integrations- und
Release-Tests abgesichert.
